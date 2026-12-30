# Agent-Assisted Setup Guide (`scoria`)

Want your coding agent (**Claude Code, Pi, Codex, Cursor, Aider, Antigravity**) to install, build, download weights, and smoke-test `scoria` for you? Paste this prompt into your agent inside the cloned `scoria` directory:

> Read `docs/AGENT-SETUP.md` and follow every step to set up `scoria` on this Linux machine. Ask me before running any `sudo` command or downloading large weight files (`.scoria` packs are ~48 GB / 44.7 GiB).

---

## Runbook for AI Agents

Follow these steps in order. Do **not** run `sudo` or download large weight files / the ~48 GB (44.7 GiB) `.scoria` pack without asking the user to confirm first. Scoria is **GGUF-first**: if the user already has a Qwen4-35B-A3B or Muse Glimmer 1.5 30B GGUF, use **Option A** in Step 4 with zero conversion and zero extra disk space; otherwise use **Option B** for the optional tuned Qwen4 `.scoria` pack.

### Step 1: Hardware & Linux Preflight
Run the built-in hardware scanner in dry-run mode:

```bash
python3 tools/serve.py --setup --dry-run
```

Verify the following before proceeding:
1. **GPU:** Confirm an AMD RX 7900 XTX (`gfx1100`, 24 GiB VRAM) is present (`rocm-smi` or `/sys/class/drm/card*/device/mem_info_vram_total`).
2. **KFD permissions:** Check `test -r /dev/kfd && test -w /dev/kfd`.
   - If not accessible, ask the user to run `sudo usermod -aG render,video $USER` and log out/in (or run under `sg render`).
3. **ROCm / HIP toolchain & CMake:** Check `which hipcc cmake`.
   - If missing, detect the distro from `/etc/os-release` and present the appropriate command for the user to approve:
     - **Ubuntu/Debian:** `sudo apt update && sudo apt install -y cmake g++ rocm-hip-sdk`
     - **Fedora:** `sudo dnf install -y cmake gcc-c++ rocm-hip-devel hipcc`
     - **Arch / CachyOS:** `sudo pacman -S --needed cmake gcc rocm-hip-sdk`
4. **Disk space:** Confirm at least **50 GiB** free at the download destination (`df -h .`).

### Step 2: Build `scoria` (Pure ROCm/HIP — No CUDA Required)
Build the C++/HIP binaries:

```bash
cmake -S . -B build -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build -j
```

*(Only add `-DSCORIA_CUDA=ON` if the user explicitly asks for opt-in secondary NVIDIA GPU offload.)*

Quick CLI sanity check:
```bash
./build/scoria-serve --help
./build/scoria-run --help
```

### Step 3: Install Python Dependencies
Prefer a virtual environment if system Python is externally managed (`PEP 668`):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install huggingface_hub
```

### Step 4: Model Weights (GGUF-first, or optional `.scoria` pack)

#### Option A: Existing GGUF (zero conversion, zero extra disk space)
Point `tools/serve.py` directly at any single- or multi-shard `qwen4exp` or `muse-glimmer` GGUF:

```bash
# Muse Glimmer 1.5 30B + DFlash-2 (1M context with INT8 global KV, tokenizer embedded in GGUF)
python3 tools/serve.py /path/to/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    --dflash /path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
    --ctx 1048576 --kv 8 --port 8090

# Qwen4-35B-A3B GGUF (pass the first shard if multi-shard)
python3 tools/serve.py /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --model-dir /path/to/tokenizer-dir --profile iq5 --port 8090
```

#### Option B: Download the Optional Tuned Qwen4 `.scoria` Pack + Tokenizer Files
Use the pack and `--profile` recommended by `python3 tools/serve.py --setup --dry-run`:

| Detected Host | Pack | Preset | Notes |
|---|---|---|---|
| ≥ 48 GiB RAM, dedicated XTX (≥ 22.8 GiB free VRAM) | `qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria` (47.95 GB / 44.7 GiB) | `--profile iq5` | 5.31 bpw IQ5_KS/IQ5_K, 262K INT8 KV streaming |
| ≥ 48 GiB RAM, single XTX driving desktop (< 22.8 GiB free VRAM) | `qwen4-35b-a3b-g4u5d5-i8g64.scoria` (46.8 GB / 43.6 GiB) | `--profile desktop` | ~21.5 GiB total VRAM, keeps full FP16 KV |
| 32 GiB RAM | `qwen4-35b-a3b-g4u5d5-i8g64.scoria` (46.8 GB / 43.6 GiB) | `--profile ram32` | Disables PLE `mlock`, 65K VRAM-only KV |

Confirm the download size (table above; GB = 10^9 bytes, GiB = 2^30) with the user, then run:
```bash
python3 tools/serve.py --setup --yes --dir ./Qwen4-35B-A3B-scoria
```

### Step 5: Start the Server & Smoke-Test
Start the OpenAI-compatible server on port `8090` (CPU vision by default):

```bash
python3 tools/serve.py ./Qwen4-35B-A3B-scoria/<PACK>.scoria \
    --model-dir ./Qwen4-35B-A3B-scoria \
    --profile <PRESET> \
    --port 8090 \
    --cache-dir ./kvcache --cache-mb 32768 --cache-ttl 86400
```

Wait for `GET http://127.0.0.1:8090/health` to return `"loaded": true`, then run a minimal smoke test:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"scoria-qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16}'
```

### Step 6: Optional Dashboard & Browser Chat UI
```bash
python3 tools/dashboard.py --port 8095 --backend http://127.0.0.1:8090
python3 tools/chat_ui.py --port 8096 --backend http://127.0.0.1:8090
```

### Updating Later
```bash
git pull && cmake --build build -j
```
Existing `.scoria` packs remain compatible across updates.
