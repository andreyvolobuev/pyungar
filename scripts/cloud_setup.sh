#!/usr/bin/env bash
# Cloud instance setup for DeepStack NLHE data generation.
#
# Usage (on cloud instance):
#   1. Copy this repo to the cloud instance
#   2. Run: bash deepstack_nlhe/scripts/cloud_setup.sh
#   3. Activate: source deepstack_nlhe/venv/bin/activate
#   4. Generate: cd deepstack_nlhe && python scripts/generate_turn_data.py --workers 0 --count 100000
#
# Recommended instances (turn data — CPU-bound, no GPU needed):
#   AWS:  c7i.24xlarge (96 vCPUs, ~$1.5/hr spot) or c7i.48xlarge (192 vCPUs, ~$3/hr spot)
#   GCP:  c3-highcpu-88 (88 vCPUs) or c3-highcpu-176 (176 vCPUs)
#   Azure: Standard_F96s_v2 (96 vCPUs)
#
# Estimated turn data times (100K samples):
#   96 vCPU:  ~4-5 days
#   192 vCPU: ~2-3 days
#   M4 Max (local, 8w): ~27 days
#
# The --workers 0 flag auto-detects CPU count and uses (cpu_count - 2) workers.
# On Linux, multiprocessing uses 'fork' (faster than macOS 'spawn').

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=== DeepStack NLHE Cloud Setup ==="
echo "Project dir: $PROJECT_DIR"
echo "CPU count: $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 'unknown')"
echo ""

# System dependencies
if command -v apt-get &>/dev/null; then
    echo "Installing system packages (apt)..."
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3 python3-venv python3-pip
elif command -v yum &>/dev/null; then
    echo "Installing system packages (yum)..."
    sudo yum install -y python3 python3-pip
fi

# Python venv
if [ ! -d "$PROJECT_DIR/venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$PROJECT_DIR/venv"
fi

echo "Installing Python dependencies..."
source "$PROJECT_DIR/venv/bin/activate"

# CPU-only PyTorch (smaller, faster install, no CUDA overhead)
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
pip install --quiet -r "$PROJECT_DIR/requirements.txt"

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  source $PROJECT_DIR/venv/bin/activate"
echo "  cd $PROJECT_DIR"
echo ""
echo "Generate turn data (auto workers):"
echo "  python scripts/generate_turn_data.py --workers 0 --count 100000"
echo ""
echo "Generate turn data (explicit workers):"
echo "  python scripts/generate_turn_data.py --workers $(( $(nproc 2>/dev/null || echo 8) - 2 )) --count 100000"
echo ""
echo "Monitor progress:"
echo "  watch -n 60 'ls -la data/train_samples/turn_train_*.inputs.pt 2>/dev/null | wc -l'"
echo ""
echo "When done, copy results back to local machine:"
echo "  # From your local machine:"
echo "  # scp -r user@cloud-ip:$(pwd)/data/train_samples/turn_* ./data/train_samples/"
