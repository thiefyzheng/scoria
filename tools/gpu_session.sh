#!/bin/bash
# Run scoria's GPU tests/benchmarks in a quiet window: pause the round-2 KLD driver (SIGSTOP; a running
# llama-perplexity finishes, no new one starts), wait for the GPU to go idle, run, resume the driver.
# usage: gpu_session.sh OUTDIR [not-before HH:MM]
set -u
OUT=${1:?outdir}; mkdir -p "$OUT"
[ -n "${2:-}" ] && { t=$(date -d "$2" +%s); while [ "$(date +%s)" -lt "$t" ]; do sleep 10; done; }
S=/home/weizhenghuang/qwen4/scoria
PACK=/home/weizhenghuang/qwen4/packs/qwen4-35b-a3b-q4g32-i8g64.scoria
R=/home/weizhenghuang/qwen4/refout
DRV=$(ps -eo pid=,args= | awk '$2=="bash" && $3=="'$S'/tools/kld_round2.sh" && NF==3 {print $1}')
echo "driver pid: ${DRV:-none}  $(date +%T)"
[ -n "$DRV" ] && kill -STOP $DRV
while pgrep -x llama-perplexit >/dev/null; do sleep 5; done
echo "gpu idle $(date +%T)"
run() { local n=$1; shift; echo "=== $n $(date +%T)"; timeout 900 "$@" > "$OUT/$n.log" 2>&1; echo "exit $?"; tail -12 "$OUT/$n.log"; }
run test_gemv $S/build/test_gemv $PACK
run test_moe  $S/build/test_moe $PACK 0
run test_moe20 $S/build/test_moe $PACK 20
run test_hc   $S/build/test_hc $PACK $R/fx_hc_l2_attn
run test_gdn  $S/build/test_gdn $PACK $R/fx_gdn_l0
run test_qsa  $S/build/test_qsa $PACK $R/fx_qsa_l3
run mtp_mall  $S/build/mtp_mall_bench
run engine    $S/build/scoria-run $PACK --ids 760,6511,314,9338,369 --gen 64 --dump $OUT/paris-logits.bin
for ref in paris-fq paris; do
  echo "=== compare vs $ref"; /home/weizhenghuang/qwen4/venv-conv/bin/python $S/tools/compare_logits.py $OUT/paris-logits.bin $R/$ref.npz
done
[ -n "$DRV" ] && kill -CONT $DRV
echo "resumed driver $(date +%T)"
