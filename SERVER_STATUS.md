# Data Generation Status

## 📊 Flop-gen GPU speed test — MEASURED 2026-07-08 on box1 (RTX 5090)

Diagnostics run with a MOCK turn net (`data/models/turn_value_net.pt` placeholder;
real flop generation waits for the trained turn model). `batched_flop_gen.py`
solves N range-pairs per (board, pot), depth-limited at the flop→turn boundary
(turn NN every CFR iteration) — no river playout, hence ~60× the turn-gen rate.

**Bottom line: ~40,000 samples/h per 5090 box → 1M flop samples on 2 boxes ≈ 12.5 h.**

| Config | Rate (samples/h) | Notes |
|--------|-----------------|-------|
| batch 64, before fixes | 26,000 | 42s of the ~88s chunk was per-board setup |
| batch 128, after fixes | **40,000** | **recommended: best diversity at plateau rate** |
| batch 256, after fixes | 40,900 | same rate — GPU saturated, solves scale linearly |
| batch 128, warm disk caches | 39,000 | ≈ cold: with rank table the cacheable setup is already small |

Per-board setup decomposition (the fixes), measured at batch 64:
- **`data/buckets/river_rank_table.pt` was MISSING on the boxes** (gitignored
  derived artifact, existed only on the laptop). Without it terminal-equity
  fell back to the slow multi-street path (~13.5s/board) and NRV init cost
  ~14s. Building it cut per-board setup 35s→15s and is what moved 26K→40K.
- `python3.12-dev` was missing → torch Inductor crashed compiling the NN call
  (`Python.h: No such file or directory`) on first flop solve.
- Commit `65496aca`: flop all-in rollup (int16 comparison sums) + flop→turn
  boundary bucketing now persist to `data/cache/` (bit-identical roundtrip —
  `test_boundary_caches.py`; solver oracle `test_batched_flop_solver.py` 5/5).
  Helps restarts / 2nd passes / play-time warmup, not the first pass (at batch
  128 one shard pass = 878 boards × 1280 samples ≈ 1.1M — every chunk is a
  fresh board).

Why batch 128 (not 256): identical rate, but 2× the board diversity — 1M
samples = 780 distinct board-visits of 1755 canonical flops (batch 256 would
halve that). 5×spi solves per board-visit, `--spi 2` → 1280 samples/chunk ≈ 115s.

**New-box bringup for flop gen (each box, one-time):**
```bash
apt-get install -y python3.12-dev
cd /root/pyngar && venv/bin/python scripts/build_rank_table.py --workers 30   # ~80s on 32 cores
```
**Production launch** (when the real turn net exists — put it at
`data/models/turn_value_net.pt` + turn centroids in `data/buckets/`):
```bash
DEEPSTACK_DEVICE=cuda nohup venv/bin/python batched_flop_gen.py \
  --batch 128 --spi 2 --shard 0/2 --label s0 >> gen_flop.log 2>&1 &   # box2: --shard 1/2 --label s1
```

**Side effect on TURN generation (both boxes updated 2026-07-08): 657 → ~720
samples/h (+10%)** — the rank table also accelerates river terminal-equity in
the exact turn solver (fast rollup path instead of per-river treys recursion;
same values up to float LSB — the laptop per-board samples already used this
path since 84428b42, so box/laptop samples are now MORE consistent, not less).

**Turn batch stays at 32 (asked 2026-07-08: raise to 36?): NO.** Measured peak
during small-pot solves = **30.1 / 32.6 GB (92% VRAM)** — ~2.5 GB headroom vs
+3–4 GB the CUDA-graph transients would need at +12.5% batch → OOM on interval
1/5 chunks. And throughput(N) flattens by N≈16 anyway (bandwidth-bound, see
2026-05-31 notes) — the ceiling was already picked deliberately.

---

## ▶️ Run commands (turn generation)

Shard the board list so machines don't redo each other's boards (`--shard I/N`:
board idx % N == I). **Current split: box = `0/2` (even boards), laptop = `1/2`
(odd).** All write raw `data/train_samples/*.raw.pt`; bucketize later with
`python scripts/bucketize_samples.py --street turn`.

**Laptop — CPU** (native-C + AMX, ~290 samples/h — the proven workhorse):
```bash
cd /Users/andreyvolobuev/Documents/poker/DeepStack-Leduc/deepstack_nlhe
DEEPSTACK_DEVICE=cpu venv/bin/python scripts/gen_turns_queue.py \
  --shard 1/2 --workers 6 --samples-per-interval 2
```
`--workers 6` is the laptop optimum (throughput DROPS past 6 — thermal/bandwidth).

**Laptop — GPU (MPS)** (batched solver; NO CUDA graph on Mac → dispatch-bound).
**MEASURED 2026-06-01: ~148/h at batch 16 — about HALF the CPU path, do NOT use
for generation.** Bigger batch helps on MPS (unlike CUDA): no graph → batching
amortizes dispatch (88/h@batch6 → 148/h@batch16). Kept here only as reference:
```bash
cd /Users/andreyvolobuev/Documents/poker/DeepStack-Leduc/deepstack_nlhe
DEEPSTACK_DEVICE=mps venv/bin/python batched_gen.py \
  --batch 24 --spi 2 --shard 1/2
```
**Use CPU on the laptop, NOT MPS** — MPS is ~2× slower here (measured 2026-06-01).

**Box — GPU (CUDA, RTX 4090)** (batched solver + CUDA graph → ~405/h ≈ 1.4× laptop):
```bash
cd /root/pyngar
nohup env DEEPSTACK_DEVICE=cuda PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  venv/bin/python batched_gen.py --batch 16 --spi 2 --shard 0/2 > gen.log 2>&1 &
```
Monitor with `tail -f gen.log` (per-solve + per-chunk `samples/h`). **N=16, not
24** with the CUDA graph: the graph capture holds all of one iteration's
transients at once, so its peak (~16 GB at N=16; >24 GB at N=24 on the smallest
pots → OOM) caps the batch. (MPS path has no graph → can use N=24.) First-time
box setup (driver + venv): see "Server 4".

---

## 🖥️ Two-RTX-5090 fleet — operational commands (current setup 2026-06-02)

Two RTX 5090 boxes (immcloud) + laptop. Each box runs ONE `batched_gen` (N=32,
loops passes forever with fresh ranges) + ONE `autosave.sh` (60s loop:
commit+push new `*.raw.pt`). **Shards:** 5090#1 = `1/2` (prefix s1, odd boards),
5090#2 = `0/2 --label s2` (even boards), laptop = all boards (`gen_turns_queue`).

| box | IP | shard / label | gen log |
|-----|----|--------------|---------|
| 5090#1 | `158.255.4.169` | `--shard 1/2` (s1) | `gen5090.log` |
| 5090#2 | `158.255.3.206` | `--shard 0/2 --label s2` | `gen5090b.log` |

SSH in, then `cd /root/pyngar`. (5090#2 gen-log is `gen5090b.log`; everything else identical.)

**1. GPU status:**
```bash
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
```
**2. Generation alive + OOM/crash check:**
```bash
cd /root/pyngar
kill -0 $(cat gen.pid) 2>/dev/null && echo "gen ALIVE" || echo "gen DEAD"
tail -3 gen5090.log                                  # progress + samples/h
dmesg | grep -iE "Xid|NVRM|fallen" | tail -3          # GPU crash (empty = ok)
grep -iE "out of memory|cuda error" gen5090.log | tail -2
```
**3. Autosave alive:**
```bash
cd /root/pyngar
kill -0 $(cat autosave.pid) 2>/dev/null && echo "autosave ALIVE" || echo "autosave DEAD"
tail -3 autosave.log                                  # last PUSHED lines
```
**4. (Re)start generation** (after reboot or death) — **5090#1**:
```bash
cd /root/pyngar; kill -9 $(cat gen.pid) 2>/dev/null; sleep 3
DEEPSTACK_DEVICE=cuda PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup venv/bin/python batched_gen.py --batch 32 --spi 2 --shard 1/2 >> gen5090.log 2>&1 </dev/null & echo $! > gen.pid
```
**5090#2** (note `--shard 0/2 --label s2` + `gen5090b.log`):
```bash
cd /root/pyngar; kill -9 $(cat gen.pid) 2>/dev/null; sleep 3
DEEPSTACK_DEVICE=cuda PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup venv/bin/python batched_gen.py --batch 32 --spi 2 --shard 0/2 --label s2 >> gen5090b.log 2>&1 </dev/null & echo $! > gen.pid
```
**5. (Re)start autosave** (both boxes identical):
```bash
cd /root/pyngar; kill -9 $(cat autosave.pid) 2>/dev/null; sleep 1
nohup bash autosave.sh > autosave.log 2>&1 </dev/null & echo $! > autosave.pid
```

**⚠️ Rules to avoid the crash we hit (duplicate processes → 2×28GB > 32GB → GSP/OOM crash):**
1. ALWAYS `kill -9 $(cat gen.pid)` before launching — two gens on one card crashes it.
2. NEVER `pkill -f batched_gen` / `pkill -f autosave` — the pattern matches your own
   shell command (self-match) and can kill your SSH session. Kill by PID only.
3. Verify exactly one of each: `ps -eo pid,args | grep -E "batched_gen|autosave" | grep -vE "bash -c|grep"` → 1 gen line + 1 autosave line.

If `autosave.sh` is missing on a fresh box, recreate it (60s commit+push loop adding only `*.raw.pt`); see git history or the box that has it.

---

## ⚡ Decision rule — which machine to generate on (MEASURED 2026-05-30)

Turn data-gen is **matmul-bound** (the 1326×1326 showdown/range products dominate)
and loves Apple's AMX matrix coprocessor. Ranked by *real* cost/throughput:

1. **M4 Max laptop, 6 workers — the workhorse. ~288 samples/h, FREE.**
   Per-worker throughput **drops past 6 workers** (thermal + memory bandwidth + E-cores):
   `6w = 1.43–1.95` › `8w = 1.19` › `10w = 0.93` boards/h/worker (measured). Aggregate is
   flat-to-worse past 6. **Never run >6 workers on the laptop** — it's slower, not faster.
2. **Generic x86 cloud (even Zen4 EPYC 9474F) — marginal value.**
   Measured **0.57 ₽/sample** (3990 ₽ / 6950 samples), only **1.3× the free laptop**
   despite 8× the cores. One EPYC core is **~6× slower than an M4 Max core** here
   (no AMX → manual-BLAS triple-loop on AVX; and RAM caps you to 48 of 96 cores).
   Rent x86 **only** to (a) run in **parallel** with the laptop (shard the board list,
   `--shard 0/2` laptop + `--shard 1/2` cloud) to compress wall-clock, or (b) free the
   laptop. **Not** for cost efficiency.
3. **GPU (RTX 4090) — MEASURED 2026-05-30: ~1.4× the laptop after 3 software fixes.**
   Naive batched-GPU is memory-bound (48 river matrices OOM 24 GB) AND dispatch-bound
   (GPU ~50% idle waiting on per-kernel launches) → only ≈ laptop. Three fixes in
   `batched_solver.py` unlock it: (a) **int8 terminal matrices** ({-1,0,1}/{0,1} are exact
   in int8; fractional all-in equity stays fp32) → matrix memory −5×; (b) **CUDA-graph**
   capture of one CFR iteration, replayed 1000× → no per-kernel CPU dispatch (GPU
   51%→100%, 2–2.5×); (c) **incremental tree build** (one tree at a time) → N≥16 fits.
   Result at N=16: **~405 samples/h ≈ 1.4× the laptop, ~0.17 ₽/sample**, correct
   (bit-identical to the oracle on CPU, ~1e-7 on CUDA). N is capped at ~16 by the graph
   capture peak (holds a whole iteration's transients); larger N OOMs the 24 GB card. For scale, run **several 4090s in
   parallel** (cheaper + more FP32/GPU than A100); 8×A100 only buys one-box simplicity.
   Details below ("Server 4").

> ⚠️ **Grabli (rake) corrected:** the earlier estimate of *"~0.22 ₽/sample, prefer EPYC
> 9474F"* was **2.6× too optimistic.** It assumed all 96 cores (reality: RAM-capped to 48 —
> OOM at 72) and ignored ~5–6 h of per-rental setup/debug that you pay for but don't generate
> during. Judge a server by **price-per-sample on a real run**, not core count × clock.

---

## Server 4: 109.236.57.98 (CL81G) — RTX 4090 24 GB — **used 2026-05-30, GPU path (1.6× laptop)**

- **Specs**: Intel i9-14900KS (24 cores / 32 threads), 128 GB DDR5, **RTX 4090 24 GB**,
  NVMe. **1 720 ₽/day** (provider has 15× this model).
- **Setup gotcha**: the rented Ubuntu 24.04 box had **NO NVIDIA driver**. Install:
  `apt-get install -y nvidia-driver-570-server` → `modprobe nvidia` (no reboot needed if
  nouveau isn't actively in use). Then `python3 -m venv venv` (needs `apt install
  python3.12-venv`) + `pip install -r requirements.txt` (pulls the CUDA torch build). ~20 min.
- **Workload reality**: the turn CFR solve is memory-bound (48 river equity matrices) and
  was dispatch-bound (thousands of tiny kernels/iteration). The 4090's matmul is 19–35×
  the CPU, but naive batching wasted it (OOM at small pots / GPU 51% idle ≈ laptop).
- **The 3 fixes** (all in `batched_solver.py`, each validated bit-identical vs the oracle):
  1. **int8 terminal matrices** → a useful batch fits in 24 GB.
  2. **CUDA-graph** capture/replay of one CFR iteration → GPU 51%→100%, 2–2.5×.
  3. **incremental tree build** (build N trees one at a time, free each) → N≥16 fits
     (holding all N fp32 trees at once was the setup-OOM).
- **Measured (N=16, CUDA graph ON)**: **all-pot ≈ 405/h ≈ 1.4× the laptop**, ~0.17 ₽/sample.
  Peak ~16 GB at the smallest pot. **N capped at ~16 by the graph capture**, which holds a
  whole iteration's transients at once → >24 GB at N=24 on small pots (OOM). The non-graph
  path fits N=24 but is 2.4× slower, so N=16+graph wins. **Per-call cleanup is required**
  (`del graph` + clear buffers + `empty_cache`) — else each call leaks its pool and OOMs
  after a few solves. *(A future allocation-free rewrite of the iteration body would shrink
  the capture peak and allow a larger N.)*
- **Generate** (via nohup, survives disconnect):
  ```bash
  DEEPSTACK_DEVICE=cuda PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    venv/bin/python batched_gen.py --batch 24 --spi 2 --shard 0/1
  ```
- **Files**: `batched_solver.py` (the batched CFR+ solver), `batched_gen.py` (generation
  driver, raw output byte-compatible with `bucketize_samples.py`). `_gpu_bench.py` /
  `_sweep.py` measure matmul ceiling and batch-size/throughput.
- **Verdict**: worth it as a **parallel generator** (~1.6× laptop, cheaper/sample than the
  EPYC, runs alongside the laptop). The matmul headroom (19–35×) is real but capped by the
  per-iteration vector/bandwidth work; CUDA graphs already removed the dispatch ceiling.

---

## Server 3: 176.114.85.139 (AL73) — 2× EPYC 9474F — **used 2026-05-29/30, marginal**

- **Specs**: 2× AMD EPYC 9474F (96 physical cores / 192 threads, Zen4, AVX-512), 241 GB
  DDR5 RAM, Ubuntu. Repo at `/root/pyngar`.
- **Cost**: 3990 ₽ / 24 h = 166 ₽/h.
- **Config**: `gen_turns_queue.py --shard 1/2 --workers 48 --samples-per-interval 2`,
  fold-reduction native solver, all 5 pot intervals. **48 workers, not 96** — OOM at 72
  (~3–5 GB/worker × models+trees > 241 GB), so **half the cores sit idle.**
- **Setup overhead**: box up ~22 h, actually generating ~18.4 h. The ~4–6 h gap (audit +
  fixes + fold-reduction build + worker/OOM tuning) is paid-for idle time.

### Measured output (this rental)

| Metric | Value |
|---|---|
| samples generated | **6,950** (695 boards × 10 @ spi=2) |
| throughput (per generating hour) | **378 samples/h** |
| throughput (per rental hour, incl. setup) | **290 samples/h** |
| **cost / sample (realized, whole rental)** | **0.574 ₽** |
| cost / sample (marginal, steady-state) | 0.44 ₽ |
| board rate | 37.8 boards/h (0.79 /worker) |
| per-worker solve rate | 0.0022 samples/s |

### Per-core comparison vs the M4 Max laptop (apples-to-apples: 1 sample = 1 CFR solve)

| Machine | cores used | samples/h | per-core samples/s | cost |
|---|---|---|---|---|
| M4 Max laptop | 6 of 16 | 288 | **0.0133** | free |
| 2× EPYC 9474F (AL73) | 48 of 96 | 378 | **0.0022** | 166 ₽/h |

→ **M4 Max core ≈ 6.1× an EPYC 9474F core** on this workload. The whole dual-96-core
server only out-produces the 6-worker laptop by **1.3×**. Root cause: Apple Accelerate
runs the showdown matmul on the AMX unit + 400+ GB/s unified memory; the x86 box has no
AMX, a hand-rolled BLAS, and NUMA bandwidth split across 48 workers.

### Cost projection (to gauge whether to keep renting)

For 100K turn samples:
- **laptop alone** (288/h): ~14.5 days, **free**
- **cloud alone** (378/h): ~11 days, ~57,000 ₽ — only **1.3×** the free laptop
- **laptop + cloud in parallel** (666/h, shards): ~6.3 days, ~32,500 ₽ for the cloud half —
  **2.3×** the laptop's wall-clock

So renting buys real wall-clock **only when run in parallel with the laptop**, and you pay
~0.57 ₽ for every sample the cloud produces. For a hard deadline it can be worth it; for
cost efficiency it is not.

### Commit convention

Cloud commits are tagged `(cloud)` in the message; laptop commits are not. To save
in-progress cloud data before the rental ends:
```bash
ssh root@176.114.85.139 'cd /root/pyngar && git add -A data/train_samples && \
  git commit -m "generated more data (cloud)" && git push origin master'
```

---

## Server 1: 155.212.237.207

- **Specs**: 32 vCPU (AMD EPYC 7763), 256GB RAM, Ubuntu 24.04, spot instance
- **Repo**: `~/pyngar/` (venv activated in tmux)
- **Running**: `bash scripts/run_turn_batches.sh` inside tmux (tee to `generation.log`)
- **Config**: 16 workers, OMP_NUM_THREADS=1, batch_size=2000, target=100K
- **Started**: 2026-03-26 09:48 UTC
- **Progress at last check**: 32/200 validation samples (~29 min in)

### Benchmark results on this machine

| Config | sec/sample | Notes |
|--------|-----------|-------|
| 1w, default threads | 313s | 767% CPU (wasteful multi-thread BLAS) |
| 1w, OMP_THREADS=1 | 607s | True single-core baseline |
| 16w concurrent (1 thread each) | 40.9s effective | Best — matches 16 physical cores |
| 30w concurrent (1 thread each) | 37.4s effective | Only 9% better, heavy contention |

### Per-sample variance

Board complexity causes huge variance: 2min to 16min per sample.
Average steady-state ~350-400s per worker per sample.

### Estimated throughput

- 16 workers: ~66-150 samples/hour (stabilizing)
- 100K turn samples: estimated **25-30 days** on this machine
- Validation batch (200 samples) expected to complete ~11:10 UTC

### How to monitor

```bash
ssh root@155.212.237.207
tmux attach                  # see live output
# or from outside:
ssh root@155.212.237.207 "tail -20 ~/pyngar/generation.log"
ssh root@155.212.237.207 "grep -c 'samples (' ~/pyngar/generation.log"
```

### How to check saved data

```bash
ssh root@155.212.237.207 "cd ~/pyngar && python3 -c \"
import glob, torch
for prefix in ['turn_valid', 'turn_train']:
    files = sorted(glob.glob(f'data/train_samples/{prefix}_*.inputs.pt'))
    total = sum(torch.load(f, weights_only=True, map_location='cpu').shape[0] for f in files) if files else 0
    print(f'{prefix}: {total} samples ({len(files)} batches)')
\""
```

### How to copy data back to local machine

```bash
scp -r root@155.212.237.207:~/pyngar/data/train_samples/turn_* \
    deepstack_nlhe/data/train_samples/
```

---

## Server 2: 80.90.178.119 — **not used (too slow)**

- **Advertised**: 28× 3.3 GHz dedicated, 128 GB RAM, non-interruptible
- **Observed**: QEMU virtual CPU at **~2.1 GHz**, 28 cores, 1 thread/core, AVX2 present
- **Issue**: Single-thread turn solve exceeded **47 minutes** on one sample (vs ~10 min/core-class on Server 1). Throughput would be poor vs EPYC spot.
- **Action**: Workload **stopped / not started** for production. Machine confirmed **idle** (no `benchmark_datagen` / `generate_turn_data`).
- **Kill commands** (if needed later):

```bash
ssh root@80.90.178.119 'pkill -9 -f benchmark_datagen; pkill -9 -f generate_turn_data; pkill -9 -f run_turn_batches'
```
