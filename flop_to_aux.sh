#!/bin/bash
# Post-flop pipeline for the rented GPU boxes (lease ends soon — zero idle).
#
# BOTH boxes: wait for both flop shards -> bucketize locally -> identical
# frozen valid split -> train a flop NN each (tags flop_b1/flop_b2, different
# random seeds by nature) -> push best checkpoints + result files to git.
# Role 1 then compares the two valid losses, releases the winner as
# flop_value_net.pt, and both boxes switch to aux generation for the rest of
# the lease. Aux tensors stream to git via autosave.sh (aux_*.pt staged).
#
#   box1: nohup bash flop_to_aux.sh 1 > data/gen_flop_to_aux.log 2>&1 &
#   box2: nohup bash flop_to_aux.sh 2 > data/gen_flop_to_aux.log 2>&1 &
cd "$(dirname "$0")" || exit 1
ROLE="$1"
[ "$ROLE" = 1 ] || [ "$ROLE" = 2 ] || { echo "usage: flop_to_aux.sh 1|2"; exit 1; }
OTHER=$((3 - ROLE))

push_retry() {  # commit is done by caller; push with rebase-retry (autosave races)
  until git push; do git pull --rebase --autostash; sleep 15; done
}

echo "$(date +%H:%M:%S) role $ROLE: waiting for local flop generator"
while pgrep -f "[b]atched_flop_gen.py" >/dev/null; do sleep 120; done
echo "$(date +%H:%M:%S) local flop gen finished"

# Wait for the other shard's final chunk (box1 gen label s1, box2 label s0).
[ "$ROLE" = 1 ] && OTHER_LAST=flop_train_gpu_s0_c00390.raw.pt \
                || OTHER_LAST=flop_train_gpu_s1_c00390.raw.pt
until [ -e "data/train_samples/$OTHER_LAST" ]; do
  git pull --rebase --autostash >/dev/null 2>&1
  sleep 120
done
echo "$(date +%H:%M:%S) both flop shards complete — bucketizing"
venv/bin/python scripts/bucketize_samples.py --street flop --workers 24 || exit 1

# Identical frozen valid split on both boxes: role 1 freezes the list, role 2
# waits for it to arrive via git and applies the same one.
if [ "$ROLE" = 1 ]; then
  venv/bin/python make_valid_split.py --street flop --frac 0.01 || exit 1
  git add data/turn_work/flop_valid_basenames.txt
  git commit -m "freeze flop valid list (~1% = ~10K samples)"
  push_retry
else
  until [ -f data/turn_work/flop_valid_basenames.txt ]; do
    git pull --rebase --autostash >/dev/null 2>&1
    sleep 60
  done
  venv/bin/python make_valid_split.py --street flop || exit 1
fi

echo "$(date +%H:%M:%S) training flop NN (tag flop_b${ROLE})"
venv/bin/python scripts/train_flop_network.py --epochs 350 --tag "b${ROLE}" \
    > "data/gen_train_flop_b${ROLE}.log" 2>&1 || exit 1
LOSS=$(grep -o 'Best valid loss: [0-9.]*' "data/gen_train_flop_b${ROLE}.log" | awk '{print $4}')
echo "$(date +%H:%M:%S) flop_b${ROLE} done: valid $LOSS"
echo "$LOSS" > "data/turn_work/flop_b${ROLE}_result.txt"
git add -f "data/models/flop_b${ROLE}_best.pt" "data/turn_work/flop_b${ROLE}_result.txt"
git commit -m "flop_b${ROLE} candidate: valid huber $LOSS"
push_retry

# Wait for the other box's candidate, then role 1 releases the winner.
until [ -f "data/turn_work/flop_b${OTHER}_result.txt" ]; do
  git pull --rebase --autostash >/dev/null 2>&1
  sleep 60
done
if [ "$ROLE" = 1 ]; then
  L1=$(cat data/turn_work/flop_b1_result.txt)
  L2=$(cat data/turn_work/flop_b2_result.txt)
  WIN=$(awk -v a="$L1" -v b="$L2" 'BEGIN{print (a<=b) ? 1 : 2}')
  echo "$(date +%H:%M:%S) winner: flop_b${WIN} (b1=$L1 b2=$L2)"
  cp "data/models/flop_b${WIN}_best.pt" data/models/flop_value_net.pt
  git add -f data/models/flop_value_net.pt
  git commit -m "release flop_value_net.pt = flop_b${WIN} best (b1=$L1 b2=$L2)"
  push_retry
fi
until [ -f data/models/flop_value_net.pt ]; do
  git pull --rebase --autostash >/dev/null 2>&1
  sleep 60
done

echo "$(date +%H:%M:%S) starting aux generation (label as${ROLE})"
venv/bin/python batched_aux_gen.py --count 10000000 --label "as${ROLE}" \
    > "data/gen_aux_s${ROLE}.log" 2>&1
echo "$(date +%H:%M:%S) aux generation exited"
