#!/usr/bin/env bash
# setup-oracle.sh — run ONCE on a fresh Oracle Cloud Free Tier instance
# Tested on: Ubuntu 22.04 LTS (AMD Micro and ARM A1 Ampere)
#
# Usage:
#   chmod +x setup-oracle.sh
#   ./setup-oracle.sh

set -euo pipefail

REPO_DIR="$HOME/regime-trader"
COMPOSE_VERSION="v2.27.0"

echo "=== [1/6] System update ==="
sudo apt-get update -y
sudo apt-get upgrade -y
sudo apt-get install -y git curl ca-certificates gnupg lsb-release

echo "=== [2/6] Install Docker ==="
if ! command -v docker &>/dev/null; then
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker "$USER"
    echo "Docker installed. NOTE: log out and back in for group changes to take effect,"
    echo "or run: newgrp docker"
else
    echo "Docker already installed: $(docker --version)"
fi

echo "=== [3/6] Install Docker Compose plugin ==="
if ! docker compose version &>/dev/null 2>&1; then
    ARCH=$(uname -m)
    case "$ARCH" in
        x86_64)  COMPOSE_ARCH="x86_64" ;;
        aarch64) COMPOSE_ARCH="aarch64" ;;
        *)        echo "Unknown arch: $ARCH"; exit 1 ;;
    esac
    sudo mkdir -p /usr/local/lib/docker/cli-plugins
    sudo curl -SL \
        "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-${COMPOSE_ARCH}" \
        -o /usr/local/lib/docker/cli-plugins/docker-compose
    sudo chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
    echo "Docker Compose installed: $(docker compose version)"
else
    echo "Docker Compose already installed: $(docker compose version)"
fi

echo "=== [4/6] Configure firewall (iptables / ufw) ==="
# Oracle Cloud uses iptables by default; the VPS only needs outbound internet.
# No inbound ports needed for a trading bot.
if command -v ufw &>/dev/null; then
    sudo ufw allow OpenSSH
    sudo ufw --force enable
    echo "ufw enabled (SSH allowed)"
fi

echo "=== [5/6] Set up project directory ==="
if [ ! -d "$REPO_DIR" ]; then
    echo "Creating $REPO_DIR — upload your code with:"
    echo "  scp -r ./regime-trader ubuntu@<YOUR_IP>:~/"
    echo "  OR: git clone <your-repo-url> $REPO_DIR"
    mkdir -p "$REPO_DIR"
else
    echo "Directory $REPO_DIR already exists."
fi

# Create .env if missing
if [ ! -f "$REPO_DIR/.env" ]; then
    cat > "$REPO_DIR/.env" <<'EOF'
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
ALPACA_PAPER=true
EOF
    echo ""
    echo ">>> Created $REPO_DIR/.env — edit it with your Alpaca credentials:"
    echo "    nano $REPO_DIR/.env"
fi

# Create empty state_snapshot.json so Docker bind-mount doesn't fail
touch "$REPO_DIR/state_snapshot.json"
mkdir -p "$REPO_DIR/models" "$REPO_DIR/logs"

echo "=== [6/6] Install systemd auto-start for Docker ==="
sudo systemctl enable docker
sudo systemctl start docker

echo ""
echo "======================================================"
echo "  Setup complete!"
echo "======================================================"
echo ""
echo "Next steps:"
echo "  1. Upload your code (if not done yet):"
echo "     scp -r ./regime-trader ubuntu@<YOUR_IP>:~/"
echo ""
echo "  2. Edit your credentials:"
echo "     nano $REPO_DIR/.env"
echo ""
echo "  3. Build and start (dry-run / paper trading):"
echo "     cd $REPO_DIR"
echo "     newgrp docker   # only needed once after install"
echo "     docker compose up -d --build"
echo ""
echo "  4. Check logs:"
echo "     docker compose logs -f"
echo ""
echo "  5. Stop the bot:"
echo "     docker compose down"
echo "======================================================"
