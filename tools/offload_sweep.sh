#!/usr/bin/env bash
# Sweep --n-cpu-moe (experts of the first N layers kept in system RAM, computed on CPU).
# usage: offload_sweep.sh MODEL CTX "N1 N2 ..." [extra server args...]
set -u
WS=${SCORIA_WORKSPACE:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${BIN:-$WS/llama.cpp/build-vk/bin}
DEV=${DEV:-Vulkan1}
M=$1; CTX=$2; NS=$3; shift 3
OUT=${OUT:-/tmp/scoria-offload-sweep}
mkdir -p "$OUT"
PORT=8092
for n in $NS; do
  log=$OUT/offload-ctx$CTX-n$n.log
  "$BIN/llama-server" -m "$M" -dev $DEV -ngl 99 -fa on -c $CTX -ctk q8_0 -ctv q8_0 \
     --n-cpu-moe $n -t 6 --port $PORT --no-webui "$@" > "$log" 2>&1 &
  pid=$!
  ok=0; for i in $(seq 240); do curl -s localhost:$PORT/health | grep -q ok && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
  vram=$(grep -E 'memory_breakdown_print: \|   - Vulkan1|Vulkan1 model buffer' "$log" | tail -1)
  if [ $ok = 1 ]; then
    used=$(rocm-smi --showmeminfo vram --json 2>/dev/null | python3 -I -c 'import json,sys;d=json.load(sys.stdin);c=list(d.values())[0];print(int(c["VRAM Total Used Memory (B)"])//2**20)' 2>/dev/null)
    echo "== ctx=$CTX n_cpu_moe=$n vram_used=${used}MiB"
    python3 -I "$WS/tools/specbench.py" --url http://127.0.0.1:$PORT --n 256 --reps 1
  else
    echo "== ctx=$CTX n_cpu_moe=$n FAILED"; grep -iE 'error|fail' "$log" | tail -3
  fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
done
