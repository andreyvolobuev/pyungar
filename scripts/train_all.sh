#!/bin/bash
# Full DeepStack NLHE training pipeline (bottom-up).
#
# Training order (from the paper):
#   1. River — solved exactly (last street, no deeper NN)
#   2. Turn  — depth-limited, uses trained river network
#   3. Flop  — depth-limited, uses trained turn network
#
# Usage:
#   cd deepstack_nlhe
#   source venv/bin/activate
#   bash scripts/train_all.sh [--small] [--verbose] [--workers N]
#
# Options:
#   --small         Use minimal data counts for testing (10 samples each)
#   --verbose       Show detailed per-sample logging during data generation
#   --workers N     Use N parallel CPU workers for data generation

set -e

SMALL=0
VERBOSE=""
WORKERS=""

args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
    case ${args[$i]} in
        --small)  SMALL=1 ;;
        --verbose|-v) VERBOSE="--verbose" ;;
        --workers|-w)
            i=$((i+1))
            WORKERS="--workers ${args[$i]}"
            ;;
        --workers=*) WORKERS="--workers ${args[$i]#*=}" ;;
    esac
    i=$((i+1))
done

if [ $SMALL -eq 1 ]; then
    echo "=== SMALL MODE: minimal data for testing ==="
fi
if [ -n "$VERBOSE" ]; then
    echo "=== VERBOSE logging enabled ==="
fi
if [ -n "$WORKERS" ]; then
    echo "=== Parallel generation: $WORKERS ==="
fi

echo ""
echo "====================================================="
echo " Step 1: Generate river training data"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/generate_river_data.py --count 10 $VERBOSE $WORKERS
else
    python scripts/generate_river_data.py $VERBOSE $WORKERS
fi

echo ""
echo "====================================================="
echo " Step 2: Train river value network"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/train_river_network.py --epochs 5 --batch-size 5
else
    python scripts/train_river_network.py
fi

echo ""
echo "====================================================="
echo " Step 3: Generate turn training data (uses river NN)"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/generate_turn_data.py --count 10 $VERBOSE $WORKERS
else
    python scripts/generate_turn_data.py $VERBOSE $WORKERS
fi

echo ""
echo "====================================================="
echo " Step 4: Train turn value network"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/train_turn_network.py --epochs 5 --batch-size 5
else
    python scripts/train_turn_network.py
fi

echo ""
echo "====================================================="
echo " Step 5: Generate flop training data (uses turn NN)"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/generate_flop_data.py --count 10 $VERBOSE $WORKERS
else
    python scripts/generate_flop_data.py $VERBOSE $WORKERS
fi

echo ""
echo "====================================================="
echo " Step 6: Train flop value network"
echo "====================================================="
if [ $SMALL -eq 1 ]; then
    python scripts/train_flop_network.py --epochs 5 --batch-size 5
else
    python scripts/train_flop_network.py
fi

echo ""
echo "====================================================="
echo " Training complete!"
echo "====================================================="
echo "Models saved in data/models/"
echo "  - river_value_net.pt"
echo "  - turn_value_net.pt"
echo "  - flop_value_net.pt"

