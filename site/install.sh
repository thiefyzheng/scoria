#!/usr/bin/env bash
# scoria one-liner installer (Linux + ROCm, zero sudo)
# Audit before running: https://github.com/thiefyzheng/scoria/blob/main/site/install.sh
set -euo pipefail

REPO_URL="${SCORIA_REPO:-https://github.com/thiefyzheng/scoria.git}"
INSTALL_DIR="${SCORIA_DIR:-$PWD/scoria}"

need() {
    command -v "$1" >/dev/null 2>&1
}

distro_hint() {
    local id=""
    [ -r /etc/os-release ] && id=$(. /etc/os-release && printf '%s' "${ID:-}")
    case "$id" in
        ubuntu|debian|pop|linuxmint)
            echo "  sudo apt update && sudo apt install -y git cmake g++ python3 python3-venv rocm-hip-sdk" ;;
        fedora|rhel|centos)
            echo "  sudo dnf install -y git cmake gcc-c++ python3 rocm-hip-devel hipcc" ;;
        arch|cachyos|endeavouros|manjaro)
            echo "  sudo pacman -S --needed git cmake gcc python rocm-hip-sdk" ;;
        *)
            echo "  Install git, cmake (>= 3.21), a C++ compiler with its standard library (g++), python3, and ROCm HIP (hipcc) via your distro package manager." ;;
    esac
}

missing=()
# g++: HIP compiles against the system C++ standard library (libstdc++ headers come with it)
for bin in git cmake g++ hipcc python3; do
    need "$bin" || missing+=("$bin")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "scoria: missing required tool(s): ${missing[*]}" >&2
    echo "Install them first (this script never runs sudo):" >&2
    distro_hint >&2
    exit 1
fi

if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    echo "WARNING: /dev/kfd is not readable/writable by $USER." >&2
    echo "  Fix with: sudo usermod -aG render,video $USER  (then log out and back in)" >&2
fi

if [ -d "$INSTALL_DIR/.git" ]; then
    echo "==> Updating existing checkout in $INSTALL_DIR"
    git -C "$INSTALL_DIR" pull --ff-only
else
    echo "==> Cloning scoria into $INSTALL_DIR"
    git clone "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"

echo "==> Building scoria (pure ROCm/HIP, gfx1100)"
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build -j

if [ ! -x .venv/bin/python ]; then
    echo "==> Creating Python virtualenv (.venv)"
    python3 -m venv .venv
fi
echo "==> Installing Python dependencies"
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt huggingface_hub

BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
mkdir -p "$BIN_DIR"
ln -sf "$INSTALL_DIR/bin/scoria" "$BIN_DIR/scoria"
echo "==> Installed CLI: $BIN_DIR/scoria"
case ":${PATH:-}:" in
    *":$BIN_DIR:"*) ;;
    *) echo "NOTE: add $BIN_DIR to your PATH to run 'scoria' from anywhere." ;;
esac

echo ""
echo "==> Running scoria hardware setup wizard"
if (exec </dev/tty) 2>/dev/null; then
    PATH="$PWD/.venv/bin:$PATH" .venv/bin/python tools/serve.py --setup "$@" < /dev/tty
else
    PATH="$PWD/.venv/bin:$PATH" .venv/bin/python tools/serve.py --setup --dry-run
fi
