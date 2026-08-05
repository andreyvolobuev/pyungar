#!/bin/bash
# Sequential from-scratch turn-training loop for the GPU box.
#
# Runs scripts/train_turn_network.py with tags full2, full3, full4, ...
# back-to-back (each run = fresh random init on ALL train samples) until
# stopped. Pick the winner afterwards by "Best valid loss" across
# data/gen_train_full*.log.
#
#   nohup bash trainloop.sh > data/gen_trainloop.log 2>&1 & echo $! > trainloop.pid
#
# Stop gracefully between runs:  touch data/STOP_TRAINLOOP
# Stop immediately:              kill $(cat trainloop.pid) + the current python
#
# Skips tag numbers whose log already exists, so it is safe to restart.
#
# Optional arg = tag prefix (default "full"), so several boxes can run loops
# with distinct tags: `bash trainloop.sh full_s2_` -> full_s2_1, full_s2_2, ...
cd "$(dirname "$0")" || exit 1
PREFIX="${1:-full}"

# Let an already-running training (e.g. full1) finish first.
while pgrep -f "[s]cripts/train_turn_network.py" >/dev/null; do sleep 60; done

n=1
while :; do
  if [ -e data/STOP_TRAINLOOP ]; then
    echo "$(date +%H:%M:%S) stop flag found — exiting"
    rm -f data/STOP_TRAINLOOP
    break
  fi
  while [ -e "data/gen_train_${PREFIX}${n}.log" ]; do n=$((n+1)); done
  echo "$(date +%H:%M:%S) starting ${PREFIX}${n}"
  venv/bin/python scripts/train_turn_network.py --epochs 350 --tag "${PREFIX}${n}" \
      > "data/gen_train_${PREFIX}${n}.log" 2>&1
  echo "$(date +%H:%M:%S) ${PREFIX}${n} finished: $(grep -o 'Best valid loss: .*' "data/gen_train_${PREFIX}${n}.log" | tail -1)"
  n=$((n+1))
done
