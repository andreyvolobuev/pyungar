#!/bin/bash
# Final aux training on box2 before the lease ends (~15:30 MSK).
# Launch at ~13:20: stop aux generation, generate a fresh 20K validation set
# with the same flop net, bridge aux_*_gpu_* filenames to the preflop_*
# prefixes train.py expects (symlinks — the git-tracked aux names stay),
# train the aux net, force-add + push the released model.
#
#   nohup bash aux_finalize.sh > data/gen_aux_finalize.log 2>&1 &
cd "$(dirname "$0")" || exit 1

echo "$(date +%H:%M:%S) stopping aux generation"
pkill -f "[b]atched_aux_gen"
sleep 3

echo "$(date +%H:%M:%S) generating 20K fresh validation samples"
DEEPSTACK_DEVICE=cuda venv/bin/python batched_aux_gen.py --count 20000 \
    --label vs --out-prefix aux_valid_gpu > data/gen_aux_valid.log 2>&1 || exit 1

# pick up the other box's final chunks
git pull --rebase --autostash >/dev/null 2>&1

# bridge names: train.py loads {street}_train_* with street name "preflop"
cd data/train_samples || exit 1
for f in aux_train_gpu_*.pt; do ln -sf "$f" "preflop_train_${f#aux_train_gpu_}"; done
for f in aux_valid_gpu_*.pt; do ln -sf "$f" "preflop_valid_${f#aux_valid_gpu_}"; done
cd ../..

echo "$(date +%H:%M:%S) training aux net"
venv/bin/python scripts/train_aux_network.py --epochs 320 \
    > data/gen_train_aux.log 2>&1 || exit 1
grep "Best valid" data/gen_train_aux.log

git add -f data/models/preflop_value_net.pt data/models/preflop_best.pt
git commit -m "release preflop (aux) value net: $(grep -o 'Best valid loss: [0-9.]*' data/gen_train_aux.log)"
until git push; do git pull --rebase --autostash; sleep 15; done
echo "$(date +%H:%M:%S) aux net released"
