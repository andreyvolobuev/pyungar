"""Per-board k-means with strength-sorted labels.

The project abandoned per-board k-means once because kmeans++ hands out labels
in arbitrary order, so index b meant unrelated strengths on different boards
and the value network (which has no board input) could not use it. Sorting the
resulting clusters by mean hand strength removes exactly that defect while
keeping what k-means is good at: grouping hands whose VALUE is similar, not
merely whose strength rank is adjacent.

Measured motivation: at comparable hands-per-bucket the global k-means floor
is 0.0537 while the rank-quantile floor is 0.0916 — the clustering, not the
bucket count, is what preserves information.
"""
import numpy as np
import torch

from deepstack import settings
from deepstack.cards import card_tools, evaluator
from deepstack.buckets import bucketer

HC = card_tools.HAND_COUNT


def perboard_kmeans_buckets(board: torch.Tensor, bucket_count: int,
                            n_bins: int = 50) -> torch.Tensor:
    """Cluster this board's hands on their own equity CDFs, label by strength.

    Returns the usual (1326,) vector: -1 for impossible hands, otherwise a
    bucket index in [0, bucket_count). Every bucket is populated whenever the
    board has at least bucket_count playable hands, so per-board coverage is
    full by construction.
    """
    out = torch.full((HC,), -1, dtype=torch.long)
    mask = card_tools.get_possible_hand_indexes(board).cpu().numpy()
    valid = np.where(mask > 0)[0]
    if len(valid) == 0:
        return out

    feats = bucketer._build_strength_cdfs(board, valid, n_bins=n_bins)
    k = min(bucket_count, len(valid))
    labels = bucketer._kmeans_emd_impl(feats, k)

    # Relabel by cluster mean strength: index 0 = weakest cluster on this
    # board, index k-1 = strongest. Without this the labels are arbitrary and
    # the same index means different things board to board.
    strength = evaluator.batch_hand_strength(board).detach().cpu().numpy()[valid]
    order = np.argsort([strength[labels == c].mean() if (labels == c).any()
                        else np.inf for c in range(k)])
    remap = np.empty(k, dtype=np.int64)
    remap[order] = np.arange(k)

    out[torch.from_numpy(valid)] = torch.from_numpy(remap[labels])
    return out
