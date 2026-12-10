#!/bin/bash
# Run a command with the GPU to ourselves: SIGSTOP the (setsid-detached) round-2 KLD driver, wait for any running
# llama-perplexity to finish, run, then SIGCONT. usage: gpu_window.sh CMD [ARGS...]
S=$(cd "$(dirname "$0")/.." && pwd)
WS=${SCORIA_WORKSPACE:-$(dirname "$S")}
DRV=$(ps -eo pid=,args= | awk '$2=="bash" && $3=="'$S'/tools/kld_round2.sh" && NF==3 {print $1}')
[ -n "$DRV" ] && kill -STOP $DRV
trap '[ -n "$DRV" ] && kill -CONT $DRV' EXIT
echo "driver ${DRV:-none} paused $(date +%T)"
# ignore zombies: a paused driver cannot reap its finished child
while ps -C llama-perplexit -o stat= 2>/dev/null | grep -qv "^Z"; do sleep 5; done
echo "gpu idle $(date +%T)"
"$@"
echo "done $(date +%T)"
