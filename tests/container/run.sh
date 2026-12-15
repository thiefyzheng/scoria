#!/usr/bin/env bash
# Fresh-install test in a podman container: install.sh from this checkout, the build, the setup wizard's hardware
# detection, a real server start and a chat request, the update and pack notices, and a simulated RAM change.
# The pack and the tokenizer files are mounted read-only from this machine (no download).
#
# usage: tests/container/run.sh [PACK] [MODEL_DIR]
#   PACK       a .scoria pack (default: $SCORIA_TEST_PACK, else the iq5 pack under ../packs)
#   MODEL_DIR  a directory with the tokenizer / config files (default: $SCORIA_TEST_MODEL_DIR, else ../Qwen4-35B-A3B)
# env: SCORIA_TEST_KEEP_SERVICE=1  do not stop the user's scoria-serve.service (it holds the GPU; stopped by default
#      and restarted at the end)
#      SCORIA_TEST_CPUS=LIST  CPUs for the container (default 0-5,10-15: leaves the desktop cores free)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
WS=$(dirname "$REPO")
PACK=${1:-${SCORIA_TEST_PACK:-$WS/packs/qwen4-35b-a3b-iqks3-dk20-hcu10-h6-mq4-i8g64.scoria}}
MODEL=${2:-${SCORIA_TEST_MODEL_DIR:-$WS/Qwen4-35B-A3B}}
IMAGE=localhost/scoria-fresh-test:fedora45
OUT=${SCORIA_TEST_OUT:-$REPO/build/container-test}
[ -f "$PACK" ] || { echo "pack not found: $PACK" >&2; exit 2; }
[ -f "$MODEL/tokenizer_config.json" ] || { echo "no tokenizer files in $MODEL" >&2; exit 2; }
[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ] && \
    echo "note: uncommitted changes are NOT tested (install.sh clones the checkout's HEAD: $(git -C "$REPO" rev-parse --short HEAD))"
mkdir -p "$OUT"
# what install.sh clones: this checkout's HEAD as a bundle (works from a worktree too)
br=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)
head=$(git -C "$REPO" rev-parse HEAD)
git -C "$REPO" bundle create -q "$OUT/src.bundle" HEAD "$br"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$head" ] || { echo "HEAD moved while bundling; re-run" >&2; exit 2; }

podman build -q -t "$IMAGE" -f "$HERE/Containerfile" "$HERE" >/dev/null

stopped=0
if [ -z "${SCORIA_TEST_KEEP_SERVICE:-}" ] && systemctl --user is-active -q scoria-serve 2>/dev/null; then
    systemctl --user stop scoria-serve && stopped=1
fi
restore() { [ $stopped = 1 ] && systemctl --user start scoria-serve; true; }
trap restore EXIT

# the support files the wizard would download next to the pack (the model's safetensors are not mounted)
supp=()
for f in "$MODEL"/*.json "$MODEL"/*.py "$MODEL"/tiktoken.model "$MODEL"/LICENSE; do
    [ -e "$f" ] && supp+=(-v "$f:/weights/support/$(basename "$f"):ro")
done

set +e
podman run --rm --name scoria-fresh-test \
    --device /dev/kfd --device /dev/dri --group-add keep-groups --security-opt label=disable \
    --ulimit memlock=-1:-1 --shm-size 1g \
    -v "$OUT/src.bundle:/src.bundle:ro" -v "$PACK:/weights/$(basename "$PACK"):ro" "${supp[@]}" \
    -v "$HERE/in_container.sh:/test.sh:ro" -v "$OUT:/out" \
    -e PACK_NAME="$(basename "$PACK")" -e TEST_CPUS="${SCORIA_TEST_CPUS:-0-5,10-15}" -e SRC_HEAD="$head" \
    "$IMAGE" bash /test.sh 2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e
echo "log: $OUT/run.log"
exit $rc
