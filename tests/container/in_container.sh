#!/usr/bin/env bash
# Runs inside the fresh container (tests/container/run.sh). Each step prints PASS/FAIL; the exit code is the number of
# failures. Mounted: /src.bundle (the checkout's HEAD), /weights/$PACK_NAME and /weights/support/* (read-only).
set -uo pipefail
fails=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; fails=$((fails + 1)); }
step() { echo; echo "=== $*"; }
# the build and the server stay off the desktop's cores (rootless podman cannot set a cpuset; affinity is inherited)
[ -n "${TEST_CPUS:-}" ] && taskset -p -c "$TEST_CPUS" $$ > /dev/null
D=/root/scoria
MD=$D/Qwen4-35B-A3B-scoria

step "1. install.sh (as a user runs it: no terminal -> the wizard runs --dry-run)"
git clone -q /src.bundle /tmp/src && cp /tmp/src/site/install.sh /root/install.sh
cd /root
SCORIA_REPO=/src.bundle SCORIA_DIR=$D bash /root/install.sh > /out/install.log 2>&1 < /dev/null
rc=$?
tail -25 /out/install.log
[ $rc = 0 ] && pass "install.sh exit 0" || fail "install.sh exit $rc (see install.log)"
[ "$(git -C $D rev-parse HEAD)" = "$SRC_HEAD" ] && pass "checkout at the tested commit" || fail "checkout is not $SRC_HEAD"
[ -x $D/build/scoria-serve ] && pass "engine built" || fail "build/scoria-serve missing"
$D/.venv/bin/python -c "import tiktoken, transformers, huggingface_hub" 2>/dev/null \
    && pass "venv has tiktoken, transformers, huggingface_hub" || fail "venv is missing Python packages"
[ -x $D/.venv/bin/hf ] && pass "hf CLI in the venv" || fail "no hf CLI in the venv"

step "2. setup wizard: hardware detection and recommendation"
grep -E "RAM|VRAM|Recommend|pack|profile" /out/install.log | head -12
grep -q "$PACK_NAME" /out/install.log && pass "wizard recommends the pack under test ($PACK_NAME)" \
    || fail "wizard did not recommend $PACK_NAME"

step "3. a finished download: the pack and the support files in $MD"
mkdir -p $MD
ln -sf /weights/$PACK_NAME $MD/$PACK_NAME
for f in /weights/support/*; do ln -sf "$f" $MD/$(basename "$f"); done
ls $MD | head -30

step "4. the server, started with the systemd template's ExecStart (tools/scoria-serve.service)"
cmd=$(sed -n '/^ExecStart=/,/^[A-Z][a-zA-Z]*=/p' $D/tools/scoria-serve.service | sed '$d' | sed 's/^ExecStart=//; s/\\$//' | tr '\n' ' ')
cmd=${cmd//%h/\/root}
echo "$cmd"
cd $D
rm -rf /out/home-cache; mkdir -p /out/home-cache   # /out outlives the container: start from a first-ever start
XDG_CACHE_HOME=/out/home-cache bash -c "exec $cmd" > /out/serve.log 2>&1 &
spid=$!
up=0
for i in $(seq 1 600); do
    if curl -sf http://127.0.0.1:8090/v1/models > /dev/null 2>&1; then up=1; break; fi
    kill -0 $spid 2>/dev/null || break
    sleep 1
done
[ $up = 1 ] && pass "server up after ${i}s" || { fail "server did not come up"; tail -40 /out/serve.log; }

if [ $up = 1 ]; then
    r=$(curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        "max_tokens": 400, "temperature": 0, "think_budget": 150}')
    echo "$r" | head -c 600; echo
    echo "$r" | grep -qi "paris" && pass "chat answer mentions Paris" || fail "unexpected chat answer"
    # a second request reuses the loaded engine
    r2=$(curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
        "messages": [{"role": "user", "content": "Write the number 42 and nothing else."}],
        "max_tokens": 300, "temperature": 0, "think_budget": 150}')
    echo "$r2" | grep -q "42" && pass "second request" || fail "second request: $(echo "$r2" | head -c 300)"
    # an image: the CPU vision encoder, with the vision tower read from the pack (a wizard install has no shards)
    img=$($D/.venv/bin/python -c "
import base64, io
from PIL import Image
b = io.BytesIO(); Image.new('RGB', (224, 224), (220, 20, 20)).save(b, 'PNG')
print(base64.b64encode(b.getvalue()).decode())")
    printf '{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,%s"}}, {"type": "text", "text": "What single color fills this image? Answer in one word."}]}], "max_tokens": 300, "temperature": 0, "think_budget": 150}' "$img" > /tmp/img.json
    r3=$(curl -s http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d @/tmp/img.json)
    echo "$r3" | head -c 400; echo
    echo "$r3" | grep -qi "red" && pass "image request (vision from the pack)" || fail "image request"
    grep -q "from the pack" /out/serve.log && pass "vision tower loaded from the pack" || fail "vision not loaded from the pack"
fi
sleep 3   # the notices come from background threads
grep -E "^==>" /out/serve.log
grep -q "update is available" /out/serve.log && fail "update notice on the current commit" || pass "no update notice"
grep -q "better pack\|does not fit\|newer .* is published" /out/serve.log && fail "pack notice on matching hardware" || pass "no pack notice"
[ -f /out/home-cache/scoria/hardware.json ] && pass "hardware fingerprint recorded" || fail "no hardware.json"
kill $spid 2>/dev/null; wait $spid 2>/dev/null

step "5. less RAM than before (simulated 31 GiB): wizard and server notices"
awk '/^MemTotal:/ {print "MemTotal:       32505856 kB"; next} {print}' /proc/meminfo > /tmp/meminfo31
SCORIA_MEMINFO=/tmp/meminfo31 $D/.venv/bin/python tools/serve.py --setup --dry-run > /out/setup31.log 2>&1
grep -qE "ram32" /out/setup31.log && pass "wizard recommends ram32 at 31 GiB" || { fail "wizard at 31 GiB"; cat /out/setup31.log; }
out=$(cd $D/tools && XDG_CACHE_HOME=/out/home-cache SCORIA_MEMINFO=/tmp/meminfo31 $D/.venv/bin/python -c "
import pack_check
hw = pack_check.read_hardware()
import packs
print('\n'.join(pack_check.check('$MD/$PACK_NAME', 'iq5', hw, manifest=packs.manifest(), tree=packs.published())))")
echo "$out"
echo "$out" | grep -q "Hardware changed.*RAM" && pass "RAM change reported" || fail "no RAM change line"
echo "$out" | grep -q "does not fit" && pass "fit warning at 31 GiB" || fail "no fit warning at 31 GiB"

step "6. update command on the installed checkout"
git -C $D remote set-url origin https://github.com/thiefyzheng/scoria.git
(cd $D/tools && $D/.venv/bin/python -c "
import update_check, sys
info = update_check.check()
print('update check:', 'update available' if info else 'up to date (or main is already in HEAD)')")
[ $? = 0 ] && pass "update check against GitHub runs" || fail "update check crashed"

echo
echo "=== $fails failure(s)"
exit $fails
