"""Training loop for the DeepStack value network.

Loads pre-generated data (inputs, targets, masks), trains using Adam
optimizer with MaskedHuberLoss, and saves checkpoints periodically.

Logs to both terminal and a CSV file for later analysis.
Model checkpoints:
  - Every `save_every` epochs → {street}_epoch_{N}.pt
  - Best validation loss → {street}_best.pt (overwritten when improved)
  - Final epoch → {street}_value_net.pt (used by ValueNn at inference)
"""

import os
import time
import csv
import torch
import torch.optim as optim

from deepstack import settings
from deepstack.nets import net_builder
from deepstack.nets.net_builder import MaskedHuberLoss


def _load_split(prefix: str, street_name: str, split: str, device: torch.device,
                ones_mask: bool = False,
          grad_clip: float = 0.0):
    """Load one split (train/valid) from batch files or legacy single-file.

    Returns (inputs, targets, masks) on device, or None if no data exists.
    """
    from deepstack.datagen.data_generation import load_all_batches

    data = load_all_batches(prefix, device, ones_mask=ones_mask)
    if data is None:
        # Backward compat: try single-file format (no batch number)
        path = prefix + '.inputs.pt'
        if os.path.exists(path):
            print(f'  Loading legacy single-file format: {street_name}_{split}.*')
            data = (
                torch.load(prefix + '.inputs.pt', weights_only=True).to(device),
                torch.load(prefix + '.targets.pt', weights_only=True).to(device),
                torch.load(prefix + '.mask.pt', weights_only=True).to(device),
            )
    return data


def load_data(data_dir: str, street_name: str, device: torch.device,
              require_valid: bool = True, ones_mask: bool = False):
    """Load training and (optionally) validation data from disk.

    Supports multiple batch files: finds all {street}_train_*.inputs.pt
    and concatenates them. Falls back to single-file format for backward
    compatibility.

    Args:
        require_valid: if True, a missing validation set is a hard error and
            the valid split is returned separately for held-out evaluation.
            If False (bootstrap mode), the valid split is FOLDED INTO the
            training set — ALL data is used for training — and valid_data is
            returned as None.

    Returns:
        (train_inputs, train_targets, train_masks),
        (valid_inputs, valid_targets, valid_masks) — all on device.
        valid_* is None when validation is disabled (require_valid=False).
    """
    train_prefix = os.path.join(data_dir, f'{street_name}_train')
    valid_prefix = os.path.join(data_dir, f'{street_name}_valid')

    train_data = _load_split(train_prefix, street_name, 'train', device, ones_mask)
    if train_data is None:
        raise FileNotFoundError(
            f'No training data found at {train_prefix}_*.inputs.pt')

    valid_data = _load_split(valid_prefix, street_name, 'valid', device, ones_mask)

    if not require_valid:
        # Bootstrap: use everything for training. Fold any valid files into
        # the training set instead of holding them out or wasting them.
        n_train = train_data[0].shape[0]
        if valid_data is not None:
            n_valid = valid_data[0].shape[0]
            train_data = tuple(
                torch.cat([t, v], dim=0)
                for t, v in zip(train_data, valid_data))
            print(f'Training samples:   {train_data[0].shape[0]} '
                  f'({n_train} train + {n_valid} valid folded in)')
        else:
            print(f'Training samples:   {n_train}')
        print('Validation samples: 0 (no held-out validation — all data used for training)')
        return train_data, None

    if valid_data is None:
        raise FileNotFoundError(
            f'No validation data found at {valid_prefix}_*.inputs.pt '
            f'(pass validate=False / --no-valid to train without it)')

    print(f'Training samples:   {train_data[0].shape[0]}')
    print(f'Validation samples: {valid_data[0].shape[0]}')

    return train_data, valid_data


def _tensor_batches(inputs, targets, masks, perm, n, batch_size, device,
                    min_batch: int = 2):
    """Mini-batches of `perm`-permuted rows from pre-materialized tensors.

    Extracted verbatim from the training loop when streaming grew its own
    file-major iterator: the tensor path must keep issuing exactly the same
    ops in the same order, because every number this project has recorded
    came out of it.
    """
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        if end - start < min_batch:
            continue
        idx = perm[start:end]
        yield (inputs[idx].to(device, non_blocking=True),
               targets[idx].to(device, non_blocking=True),
               masks[idx].to(device, non_blocking=True))


def _tensor_spans(inputs, targets, masks, n, batch_size, device):
    """Sequential validation spans from pre-materialized tensors."""
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        yield (inputs[start:end].to(device, non_blocking=True),
               targets[start:end].to(device, non_blocking=True),
               masks[start:end].to(device, non_blocking=True))


def train(street: int, data_dir: str = settings.train_data_directory,
          epoch_count: int = settings.epoch_count,
          batch_size: int = settings.train_batch_size,
          lr: float = settings.learning_rate,
          save_every: int = settings.save_epoch,
          bucket_count: int = None,
          validate: bool = True,
          init_from: str = None,
          tag: str = None,
          use_raw: bool = False,
          ones_mask: bool = False,
          grad_clip: float = 0.0,
          weight_decay: float = 0.0):
    """Train a value network for the given street.

    Args:
        street: which street (PREFLOP, FLOP, TURN).
        data_dir: directory containing generated .pt files.
        epoch_count: number of training epochs.
        batch_size: mini-batch size.
        lr: initial learning rate.
        save_every: save checkpoint every N epochs.
        bucket_count: override default bucket count (e.g. 169 for auxiliary network).
        validate: if False, train over ALL data with no held-out validation
            (bootstrap mode). "Best" checkpoint then tracks train loss.
        init_from: path to a checkpoint to warm-start weights from instead of
            random init (transfer/fine-tune from a bootstrap model).
        tag: optional suffix for ALL output files (models + CSV log), so
            parallel runs (e.g. A/B: warm-start vs random init) don't clobber
            each other. With tag='ab', outputs become turn_ab_best.pt,
            turn_ab_value_net.pt, turn_ab_epoch_N.pt, turn_ab_training_log.csv.
        use_raw: bucketize {street}_train/valid_*.raw.pt per mini-batch via
            RawBucketDataset instead of loading pre-materialized
            .inputs/.targets/.mask tensors. Required above 1000 buckets — the
            materialized form is 187.8 GiB at k=4000.
    """
    street_names = {
        settings.PREFLOP: 'preflop', settings.FLOP: 'flop',
        settings.TURN: 'turn', settings.RIVER: 'river',
    }
    street_name = street_names[street]
    # Output file stem: street name plus optional tag (keeps A/B runs separate).
    stem = f'{street_name}_{tag}' if tag else street_name
    device = settings.device
    bc = bucket_count or settings.bucket_count

    print(f'\n=== Training {street_name} value network on {device} ===')

    # Load to CPU first and place on the training device only if it fits —
    # 2M+ turn samples are ~50 GiB of tensors, beyond any GPU's VRAM. When
    # they don't fit, tensors stay in RAM and each mini-batch is moved to the
    # device per step. Streaming (use_raw) skips all of this: RawBucketDataset
    # never materializes the full dataset, so there is nothing to fit-check
    # or move — load_data must not even be called, since the bucketized
    # tensors it reads no longer exist on disk in streaming-only setups.
    if use_raw:
        train_inputs = train_targets = train_masks = None
        valid_data = None
    else:
        (train_inputs, train_targets, train_masks), valid_data = load_data(
            data_dir, street_name, torch.device('cpu'), require_valid=validate,
            ones_mask=ones_mask)

    if use_raw:
        from deepstack.datagen.data_generation import resolve_raw_split
        from deepstack.training.raw_dataset import RawBucketDataset
        train_prefix = os.path.join(data_dir, f'{street_name}_train')
        # The split is the FROZEN basename list applied to the
        # {street}_train_*.raw.pt files — generation never writes
        # {street}_valid_*.raw.pt, so globbing for them found nothing and
        # --raw with validation died on a correctly restored corpus.
        split = resolve_raw_split(data_dir, street_name)
        print(split.describe())
        if validate:
            if not split.valid:
                raise FileNotFoundError(
                    f'No validation raw samples resolved for {street_name}: '
                    f'{split.describe()}. Restore the raw corpus (or pass '
                    f'validate=False / --no-valid to train without held-out '
                    f'validation).')
            train_source = RawBucketDataset(train_prefix, bc, device,
                                            files=split.train)
            valid_source = RawBucketDataset(train_prefix, bc, device,
                                            files=split.valid)
            print(f'Streaming raw samples: {len(train_source)} train, '
                  f'{len(valid_source)} valid (bucketized per mini-batch)')
        else:
            # Bootstrap: fold the held-out raws into training instead of
            # holding them out — mirrors load_data(require_valid=False) for
            # the non-streaming path. Must NOT construct a separate
            # valid_source here: a valid split existing on disk (the normal
            # state after any earlier make_valid_split) is exactly the
            # unconditional-construction bug this branch exists to avoid —
            # it would silently turn --no-valid into held-out validation.
            train_source = RawBucketDataset(train_prefix, bc, device,
                                            files=split.train + split.valid)
            valid_source = None
            print(f'Streaming raw samples: {len(train_source)} train '
                  f'(bootstrap — any valid raws folded in, bucketized per '
                  f'mini-batch)')
            print('Validation samples: 0 (no held-out validation — all data used for training)')
    else:
        train_source = valid_source = None

    if not use_raw:
        tensors = [train_inputs, train_targets, train_masks]
        if valid_data is not None:
            tensors += list(valid_data)
        # An all-ones mask is an expanded VIEW: it owns one row, not `total`
        # rows, so counting its nominal nbytes would triple the budget and
        # wrongly push a dataset that fits into the streaming branch.
        data_bytes = sum(t.nbytes for t in tensors
                         if not (ones_mask and t.dim() == 2
                                 and t.stride(0) == 0))
        if device.type == 'cuda':
            free_bytes, _ = torch.cuda.mem_get_info()
            data_fits = data_bytes < 0.7 * free_bytes
        elif device.type == 'cpu':
            data_fits = True
        else:  # mps: unified memory, no free-memory query — stay conservative
            data_fits = data_bytes < 8 * (1 << 30)
        if data_fits:
            train_inputs, train_targets, train_masks = (
                t.to(device) for t in (train_inputs, train_targets, train_masks))
            if valid_data is not None:
                valid_data = tuple(t.to(device) for t in valid_data)
        else:
            print(f'Data ({data_bytes / 2**30:.1f} GiB) stays in RAM; '
                  f'mini-batches are moved to {device} per step.')
        if valid_data is not None:
            valid_inputs, valid_targets, valid_masks = valid_data

    # Streaming lengths take over from `.shape[0]` once the pre-materialized
    # tensors no longer exist. `has_valid` mirrors `valid_data is not None`
    # for the non-streaming path (unchanged behaviour) but also recognizes a
    # streaming valid split, which never populates valid_data.
    n_train = (len(train_source) if train_source is not None
              else train_inputs.shape[0])
    n_valid = (len(valid_source) if valid_source is not None
              else (valid_inputs.shape[0] if valid_data is not None else 0))
    has_valid = valid_data is not None or valid_source is not None

    network = net_builder.build_net(bucket_count=bc).to(device)
    if init_from:
        ckpt = torch.load(init_from, map_location=device, weights_only=True)
        state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
        network.load_state_dict(state)
        print(f'Warm-started weights from {init_from}')
    criterion = MaskedHuberLoss()
    # weight_decay: the flop net memorizes its targets' turn-NN noise
    # (train 0.025 vs valid 0.098 masked Huber) — decay is the one
    # regularizer this architecture has room for (no dropout/batchnorm by
    # paper spec). Default 0 keeps every existing recipe byte-identical.
    optimizer = optim.Adam(network.parameters(), lr=lr,
                           weight_decay=weight_decay)

    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[settings.lr_drop_epoch], gamma=settings.lr_drop_factor)

    os.makedirs(settings.model_directory, exist_ok=True)

    # --- Setup CSV log file ---
    log_path = os.path.join(settings.model_directory, f'{stem}_training_log.csv')
    log_file = open(log_path, 'w', newline='')
    log_writer = csv.writer(log_file)
    log_writer.writerow(['epoch', 'train_loss', 'valid_loss', 'best_valid_loss',
                         'lr', 'elapsed_s'])
    print(f'Logging to {log_path}')

    best_valid_loss = float('inf')

    for epoch in range(1, epoch_count + 1):
        t0 = time.time()

        # --- Training ---
        network.train()
        train_loss_sum = 0.0
        train_batches = 0

        if train_source is not None:
            # File-major: each raw file is loaded once per epoch, rows are
            # shuffled inside a window of files. Random access over a global
            # permutation would re-read the corpus ~125x per epoch.
            train_batches_iter = train_source.iter_epoch(batch_size,
                                                         min_batch=2)
        else:
            perm_device = train_inputs.device
            perm = torch.randperm(n_train, device=perm_device)
            train_batches_iter = _tensor_batches(
                train_inputs, train_targets, train_masks, perm, n_train,
                batch_size, device, min_batch=2)

        for batch_in, batch_tgt, batch_mask in train_batches_iter:
            optimizer.zero_grad()
            output = network(batch_in)
            loss = criterion(output, batch_tgt, batch_mask)
            loss.backward()
            if grad_clip > 0:
                # rank1000 targets are raw per-hand CFVs, not averages over
                # ~14 hands, so the tail is heavy: |target| reaches 150 while
                # the bulk is O(1). One such sample per batch is enough to
                # blow the step up — measured train losses of 6163 and 1694
                # with valid stuck at 0.53. Clipping bounds the step without
                # touching the loss the network is scored on.
                torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
            optimizer.step()

            train_loss_sum += loss.item()
            train_batches += 1

        scheduler.step()

        # --- Validation (skipped entirely when validate=False) ---
        valid_loss = None
        if has_valid:
            network.eval()
            valid_loss_sum = 0.0
            valid_batches = 0

            with torch.no_grad():
                if valid_source is not None:
                    # shuffle=False reproduces the sequential spans below
                    # exactly (same rows in the same batches), so a streamed
                    # validation loss stays comparable to a materialized one.
                    valid_batches_iter = valid_source.iter_epoch(
                        batch_size, shuffle=False, min_batch=1)
                else:
                    valid_batches_iter = _tensor_spans(
                        valid_inputs, valid_targets, valid_masks, n_valid,
                        batch_size, device)

                for batch_in, batch_tgt, batch_mask in valid_batches_iter:
                    output = network(batch_in)
                    loss = criterion(output, batch_tgt, batch_mask)
                    valid_loss_sum += loss.item()
                    valid_batches += 1
            valid_loss = valid_loss_sum / max(valid_batches, 1)

        train_loss = train_loss_sum / max(train_batches, 1)
        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]['lr']

        # Without validation, track "best" on train loss instead.
        monitor_loss = valid_loss if valid_loss is not None else train_loss
        improved = monitor_loss < best_valid_loss
        if improved:
            best_valid_loss = monitor_loss
            _save_checkpoint(network, street, stem, epoch, monitor_loss,
                             suffix='best')

        marker = ' *' if improved else ''
        valid_str = f'{valid_loss:.6f}' if valid_loss is not None else '   n/a'
        print(f'Epoch {epoch:3d}/{epoch_count} | '
              f'train={train_loss:.6f} | '
              f'valid={valid_str} | '
              f'best={best_valid_loss:.6f} | '
              f'lr={current_lr:.6f} | '
              f'{elapsed:.1f}s{marker}')

        log_writer.writerow([epoch, f'{train_loss:.8f}',
                             f'{valid_loss:.8f}' if valid_loss is not None else '',
                             f'{best_valid_loss:.8f}', f'{current_lr:.8f}',
                             f'{elapsed:.2f}'])
        log_file.flush()

        if epoch % save_every == 0:
            _save_checkpoint(network, street, stem, epoch, monitor_loss)

    # Copy best validation model as the deployed model (paper: "checkpoint
    # with lowest validation loss kept").
    best_path = os.path.join(settings.model_directory, f'{stem}_best.pt')
    deploy_path = os.path.join(settings.model_directory, f'{stem}_value_net.pt')
    if os.path.exists(best_path):
        import shutil
        shutil.copy2(best_path, deploy_path)
        print(f'  Copied best → {deploy_path}')
    else:
        _save_checkpoint(network, street, stem, epoch_count, valid_loss,
                         suffix='value_net')

    log_file.close()
    metric_name = 'valid' if validate else 'train'
    print(f'\nTraining complete. Best {metric_name} loss: {best_valid_loss:.6f}')
    print(f'Log saved to {log_path}')
    print(f'Models in {settings.model_directory}:')
    print(f'  {stem}_value_net.pt   — best {metric_name} checkpoint (used by ValueNn)')
    print(f'  {stem}_best.pt        — best {metric_name} loss (epoch with *)')
    print(f'  {stem}_epoch_N.pt     — periodic checkpoints')


def _save_checkpoint(network, street, name_stem, epoch, valid_loss,
                     suffix=None):
    """Save model checkpoint. name_stem = street name plus optional tag."""
    checkpoint = {
        'model_state_dict': network.state_dict(),
        'epoch': epoch,
        'valid_loss': valid_loss,
        'street': street,
        # What the training data's bucket indices MEANT. Inference under a
        # different scheme/count produces well-formed nonsense with no error
        # anywhere, so ValueNn verifies these at load. Preflop (aux) data is
        # 169 fixed hand types — scheme-independent by construction.
        'bucket_scheme': settings.bucket_scheme,
        'bucket_count': getattr(network, 'bucket_count', None),
    }

    if suffix:
        path = os.path.join(settings.model_directory,
                            f'{name_stem}_{suffix}.pt')
    else:
        path = os.path.join(settings.model_directory,
                            f'{name_stem}_epoch_{epoch}.pt')

    torch.save(checkpoint, path)
    label = suffix or f'epoch {epoch}'
    print(f'  Saved {label} → {path}')

