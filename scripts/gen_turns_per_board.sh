#!/bin/bash
# Generate N samples for each turn board, one board at a time. Resumable.
#
# Usage (from deepstack_nlhe/, with venv active):
#   bash scripts/gen_turns_per_board.sh [SAMPLES] [WORKERS] [LIMIT]
#     SAMPLES  samples per board     (default 300)
#     WORKERS  parallel CPU workers  (default 6)
#     LIMIT    only do the first N boards this run (default 0 = all)
#
# Resumable: progress is tracked by line index in the board list, so you can
# Ctrl-C and re-run — it picks up where it left off. Failures are logged and
# skipped (the run keeps going).
#
# Env overrides:
#   BOARD_LIST=path   supply your own newline-separated list of turn boards
#                     (e.g. "KsJsKcAd"); otherwise all C(52,4) boards are used.
#
# After generation, bucketize:  python scripts/bucketize_samples.py --street turn

cd "$(dirname "$0")/.." || exit 1   # -> deepstack_nlhe/

SAMPLES="${1:-300}"
WORKERS="${2:-6}"
LIMIT="${3:-0}"

DATA_DIR="${DATA_DIR:-data/train_samples}"
BOARD_LIST="${BOARD_LIST:-$DATA_DIR/turn_board_list.txt}"
PROGRESS="$DATA_DIR/turn_gen_progress.txt"
FAIL_LOG="$DATA_DIR/turn_gen_failures.txt"
mkdir -p "$DATA_DIR"

# 1) Build the board list once (canonical = sorted card indices; shuffled with a
#    fixed seed so partial runs still cover the space representatively).
if [ ! -s "$BOARD_LIST" ]; then
    echo "Building turn board list -> $BOARD_LIST ..."
    python - "$BOARD_LIST" <<'PY'
import sys, itertools, random
import card_tools
out = sys.argv[1]
boards = [''.join(card_tools.card_to_string(c) for c in combo)
          for combo in itertools.combinations(range(52), 4)]
random.Random(42).shuffle(boards)
with open(out, 'w') as f:
    f.write('\n'.join(boards) + '\n')
print(f"{len(boards)} turn boards written")
PY
fi

TOTAL=$(wc -l < "$BOARD_LIST" | tr -d ' ')
START=0
[ -f "$PROGRESS" ] && START=$(cat "$PROGRESS")
echo "Boards: $TOTAL total | resuming at index $START | $SAMPLES samples/board | $WORKERS workers"

done_this_run=0
i="$START"
# tail starts at line START+1 (1-based)
tail -n +"$((START + 1))" "$BOARD_LIST" | while read -r B; do
    [ -z "$B" ] && continue
    echo ""
    echo "=== [$((i + 1))/$TOTAL] board $B ==="
    if python scripts/generate_turn_data.py --board "$B" --count "$SAMPLES" \
            --workers "$WORKERS" --use-native --save-interval 50; then
        :
    else
        echo "$B" >> "$FAIL_LOG"
        echo "WARNING: board $B failed (logged to $FAIL_LOG), continuing"
    fi
    i=$((i + 1))
    echo "$i" > "$PROGRESS"          # persist progress (survives Ctrl-C)
    done_this_run=$((done_this_run + 1))
    if [ "$LIMIT" -gt 0 ] && [ "$done_this_run" -ge "$LIMIT" ]; then
        echo "Reached LIMIT=$LIMIT boards this run; stopping."
        break
    fi
done

echo ""
echo "Done. Next: python scripts/bucketize_samples.py --street turn"
