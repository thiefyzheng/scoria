#!/usr/bin/env bash
# Round 2 of the expert-format study: budget-fitting mixes, per-layer-band sensitivity, dense and PLE formats.
# Same reference logits, imatrix and eval as kld_study.sh. llama-quantize --tensor-type: first matching pattern wins.
# Quantizes variant i+1 on the CPU while variant i is scored on the GPU.
set -uo pipefail
Q=${Q:-${SCORIA_WORKSPACE:-$(cd "$(dirname "$0")/../.." && pwd)}}
BIN=${BIN:-$Q/llama.cpp/build-vk/bin}
G=$Q/gguf; R=$G/kld
BF16=$G/Qwen4-35B-A3B-BF16.gguf
IMAT=$G/imatrix-calv3.gguf
CTX=1024

E='ffn_(gate|up|down)_exps'
declare -A ARGS NCMOE BASE
add() { ARGS[$1]="$2"; NCMOE[$1]=$3; BASE[$1]=${4:-q8_0}; ORDER+=("$1"); }
ORDER=()
# budget mixes (expert bpw in the name's comment)
add iq4xs_gu-q5k_d "ffn_down_exps=q5_K ffn_(gate|up)_exps=iq4_xs"                0   # 4.67
add q4k_gu-q5k_d   "ffn_down_exps=q5_K ffn_(gate|up)_exps=q4_K"                  2   # 4.83
add q4k_g-q5k_ud   "ffn_(up|down)_exps=q5_K ffn_gate_exps=q4_K"                  4   # 5.17
add q4k_gu-q6k_d   "ffn_down_exps=q6_K ffn_(gate|up)_exps=q4_K"                  4   # 5.19
# layer-band sensitivity: one band of 10 layers at q5_K, the rest q4_K
add band0-q5k "blk\.[0-9]\.$E=q5_K $E=q4_K"                                       2
add band1-q5k "blk\.1[0-9]\.$E=q5_K $E=q4_K"                                      2
add band2-q5k "blk\.2[0-9]\.$E=q5_K $E=q4_K"                                      2
add band3-q5k "blk\.3[0-9]\.$E=q5_K $E=q4_K"                                      2
# dense at q6_K (experts q5_K, compare with round 1 q5_K) and PLE IQ4_NL (experts q5_K)
add dense6-exp-q5k "$E=q5_K"                                                      6 q6_K
add ple-iq4nl-exp-q5k "$E=q5_K per_layer_token_embd=iq4_nl"                       6

quantize() {
  local v=$1 out=$G/Qwen4-35B-A3B-r2-$1.gguf tt=()
  [ -f "$out" ] && return 0
  for a in ${ARGS[$v]}; do tt+=(--tensor-type "$a"); done
  case " ${ARGS[$v]} " in *per_layer_token_embd*) ;; *) tt+=(--tensor-type "per_layer_token_embd=q8_0");; esac
  "$BIN/llama-quantize" --imatrix "$IMAT" --include-weights _exps "${tt[@]}" \
      --token-embedding-type q8_0 --output-tensor-type q8_0 "$BF16" "$out.tmp" "${BASE[$v]}" 16 \
      > "$R/r2-$v.quant.log" 2>&1 && mv "$out.tmp" "$out"
}
GPU_NOT_BEFORE=${GPU_NOT_BEFORE:-0}   # epoch seconds: hold all GPU work until then
gpu_hold() { while [ "$(date +%s)" -lt "$GPU_NOT_BEFORE" ]; do sleep 30; done; }
evaluate() {
  gpu_hold
  local v=$1 m=$G/Qwen4-35B-A3B-r2-$1.gguf
  [ -f "$m" ] || { echo "skip $v: no model"; return; }
  for set in wiki code; do
    local log=$R/r2-$v-$set.log
    grep -q 'Mean    KLD' "$log" 2>/dev/null && continue
    "$BIN/llama-perplexity" -m "$m" -dev Vulkan1 -fa on -ngl 99 --n-cpu-moe "${NCMOE[$v]}" -t 6 \
        -c $CTX --kl-divergence-base "$R/base-$set.kld" --kl-divergence > "$log" 2>&1
  done
}
row() {
  local name=$1 log=$2; [ -f "$log" ] || return
  printf "%-22s %10s %10s %9s %9s\n" "$name" "$(awk '/^Mean    KLD/{print $3}' "$log")" \
    "$(awk '$1=="99.0%" && $2=="KLD:"{print $3}' "$log")" "$(awk '/^Same top p:/{print $4}' "$log")" \
    "$(awk '/Mean PPL\(Q\)\/PPL\(base\)/{print $4}' "$log")"
}
summary() {
  for set in wiki code; do
    echo "== $set"; printf "%-22s %10s %10s %9s %9s\n" variant "KLD mean" "KLD p99" "top-1 %" "PPL ratio"
    for v in q4_K q5_K q6_K; do row "r1:$v" "$R/$v-$set.log"; done
    for v in "${ORDER[@]}"; do row "$v" "$R/r2-$v-$set.log"; done
    row "noise:q8_0-ncmoe28" "$R/noise-q8_0-ncmoe28-$set.log"
  done
}

[ "${1:-}" = summary ] && { summary; exit 0; }
if [ "${1:-}" = quantize-only ]; then
  for v in "${ORDER[@]}"; do echo "### quantize $v $(date +%T)"; quantize "$v" || echo "quantize $v FAILED"; done
  exit 0
fi
prev=""
for v in "${ORDER[@]}"; do
  echo "### quantize $v $(date +%T)"
  quantize "$v" &
  qpid=$!
  [ -n "$prev" ] && { echo "### eval $prev $(date +%T)"; evaluate "$prev"; }
  wait $qpid || echo "quantize $v FAILED (see $R/r2-$v.quant.log)"
  prev=$v
done
echo "### eval $prev $(date +%T)"; evaluate "$prev"
echo "### noise floor $(date +%T)"
for set in wiki code; do
  log=$R/noise-q8_0-ncmoe28-$set.log
  grep -q 'Mean    KLD' "$log" 2>/dev/null || "$BIN/llama-perplexity" -m "$G/Qwen4-35B-A3B-Q8_0.gguf" -dev Vulkan1 -fa on \
      -ngl 99 --n-cpu-moe 28 -t 6 -c $CTX --kl-divergence-base "$R/base-$set.kld" --kl-divergence > "$log" 2>&1
done
summary
