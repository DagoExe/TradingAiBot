#!/usr/bin/env bash
# setup-venv.sh — alternative to Docker: set up a Python venv directly on the VPS
# Run this AFTER setup-oracle.sh (or after installing Python 3.11+)
#
# Usage:
#   cd ~/regime-trader
#   chmod +x deploy/setup-venv.sh
#   ./deploy/setup-venv.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_DIR/.venv"

echo "=== [1/3] Install Python 3.11 build deps ==="
sudo apt-get update -y
sudo apt-get install -y python3.11 python3.11-venv python3-pip \
    gcc g++ gfortran libopenblas-dev liblapack-dev

echo "=== [2/3] Create virtual environment ==="
python3.11 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip wheel
"$VENV/bin/pip" install -r "$REPO_DIR/requirements.txt"
echo "venv ready at $VENV"

echo "=== [3/3] Install systemd service ==="
sudo cp "$REPO_DIR/deploy/regime-trader.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable regime-trader
echo "Service installed. Start with: sudo systemctl start regime-trader"

echo ""
echo "======================================================"
echo "  venv setup complete!"
echo "======================================================"
echo ""
echo "Commands:"
echo "  sudo systemctl start regime-trader   # start"
echo "  sudo systemctl stop regime-trader    # stop"
echo "  journalctl -u regime-trader -f       # live logs"
echo "======================================================"
