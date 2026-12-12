#!/usr/bin/env bash
# Expert-format quality study for Qwen4-35B-A3B: only the routed experts' format varies.
# Fixed: dense/attention/hc/head/embeddings Q8_0, PLE table Q8_0, same imatrix (calibration != eval text).
# Reference: Q8_0 everywhere (KLD vs BF16 ~1e-3, well below the gaps measured here).
# usage: kld_study.sh [step...]   steps: ref imatrix base variants eval   (default: all)
set -euo pipefail
Q=${Q:-${SCORIA_WORKSPACE:-$(cd "$(dirname "$0")/../.." && pwd)}}
BIN=${BIN:-$Q/llama.cpp/build-vk/bin}
G=$Q/gguf; D=$Q/data; R=$G/kld; mkdir -p "$R"
BF16=$G/Qwen4-35B-A3B-BF16.gguf
REF=$G/Qwen4-35B-A3B-Q8_0.gguf
IMAT=$G/imatrix-calv3.gguf
DEV="-dev Vulkan1 -fa on"
CHUNKS=${CHUNKS:-20}; CTX=${CTX:-1024}
VARIANTS=${VARIANTS:-"q4_0 iq4_nl q4_K q5_K q6_K"}

# experts of the first N layers to system RAM so a variant fits the 24 GB card (quality runs only)
ncmoe_for() { case $1 in q8_0) echo 20;; q6_K) echo 12;; q5_K) echo 6;; *) echo 0;; esac; }

step_ref() {
  [ -f "$REF" ] || "$BIN/llama-quantize" --pure "$BF16" "$REF" q8_0 16
}
step_imatrix() {
  [ -f "$IMAT" ] || "$BIN/llama-imatrix" -m "$REF" $DEV -ngl 99 --n-cpu-moe "$(ncmoe_for q8_0)" -t 6 \
      -f "$D/calibration_datav3.txt" -c 512 -o "$IMAT"
}
step_base() {
  for set in wiki code; do
    [ -f "$R/base-$set.kld" ] || "$BIN/llama-perplexity" -m "$REF" $DEV -ngl 99 --n-cpu-moe "$(ncmoe_for q8_0)" -t 6 \
        -f "$D/$set.test.raw" -c $CTX --chunks $CHUNKS --kl-divergence-base "$R/base-$set.kld" > "$R/base-$set.log" 2>&1
  done
}
step_variants() {
  for v in $VARIANTS; do
    out=$G/Qwen4-35B-A3B-exp-$v.gguf
    [ -f "$out" ] || "$BIN/llama-quantize" --imatrix "$IMAT" --include-weights _exps \
        --tensor-type "ffn_(gate|up|down)_exps=$v" --tensor-type "per_layer_token_embd=q8_0" \
        --token-embedding-type q8_0 --output-tensor-type q8_0 "$BF16" "$out.tmp" q8_0 16 \
        && mv "$out.tmp" "$out"
  done
}
step_eval() {
  for v in $VARIANTS; do
    m=$G/Qwen4-35B-A3B-exp-$v.gguf
    for set in wiki code; do
      log=$R/$v-$set.log
      [ -f "$log" ] && grep -q 'Mean    KLD' "$log" && continue
      "$BIN/llama-perplexity" -m "$m" $DEV -ngl 99 --n-cpu-moe "$(ncmoe_for $v)" -t 6 \
          -c $CTX --kl-divergence-base "$R/base-$set.kld" --kl-divergence > "$log" 2>&1
    done
  done
  step_summary
}
step_summary() {
  printf "%-8s %-5s %10s %10s %10s %9s\n" experts set "KLD mean" "KLD p99" "top-1 %" "PPL ratio"
  for v in $VARIANTS; do for set in wiki code; do
    log=$R/$v-$set.log; [ -f "$log" ] || continue
    printf "%-8s %-5s %10s %10s %10s %9s\n" "$v" "$set" \
      "$(awk '/Mean    KLD/{print $3}' "$log")" "$(awk '$1=="99.0%" && $2=="KLD:"{print $3}' "$log")" \
      "$(awk '/^Same top p:/{print $4}' "$log")" "$(awk '/Mean PPL\(Q\)\/PPL\(base\)/{print $4}' "$log")"
  done; done
}

steps=${*:-ref imatrix base variants eval}
for s in $steps; do echo "### $s $(date +%T)"; step_$s; done
