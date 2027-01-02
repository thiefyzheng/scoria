"""Set SCORIA_NANO_GGUF to the first UD-Q4_K_XL shard for the GPU check."""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("SCORIA_NANO_BUILD", ROOT / "build"))
sys.path.insert(0, str(ROOT / "tools"))
import serve


def test_nano_reasoning(monkeypatch):
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "THINK_O", 34)

    class Tokenizer:
        def decode(self, ids):
            return "".join(map(chr, ids))

    stream = serve.Stream(False, tok=Tokenizer(), think_c=35, tool_o=-1, stops=[2])
    assert stream.feed([34, 65, 35, 66, 2]) == [("reasoning_content", "A"), ("content", "B")]
    assert stream.finish() == []


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_greedy():
    # rdna-boosts-latest 236bc7c, temperature zero, same split checkpoint.
    cmd = [str(BUILD / "scoria-run"), os.environ["SCORIA_NANO_GGUF"], "--ids", "1,1000,2000"]
    result = subprocess.run(cmd + ["--gen", "6"], check=True, capture_output=True, text=True)
    assert "generated: 1032 1049 1046 1390 18135 55960" in result.stdout
    scores = result.stdout.split("top5")[-1].splitlines()[0].split()
    assert [int(pair.split(":")[0]) for pair in scores] == [1032, 2000, 1266, 1549, 1042]
    assert subprocess.run(cmd + ["--gen", "2046"]).returncode == 2


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_expert_cache(tmp_path):
    """Compare logits across cache sizes and optional 5060M vault.

    GPU cached kernels use FP16 fdot2 activations while CPU AVX2 misses use
    FP32 (mae ~1e-3, max |diff| ~1e-2). Verify exact argmax, exact top-5 IDs
    for all 9 positions, max |logit_diff| < 2.5e-2, and mae < 3e-3.
    """
    from array import array
    import re

    vocab = 262144
    n_pos = 9
    cmd = [str(BUILD / "scoria-run"), os.environ["SCORIA_NANO_GGUF"],
           "--ids", "1,1000,2000,1032,1049,1046,1390,18135,55960", "--quiet"]

    def read_logits(path):
        arr = array("f")
        arr.frombytes(path.read_bytes())
        assert len(arr) == n_pos * vocab
        return arr

    def top5_ids(arr, pos):
        sl = arr[pos * vocab:(pos + 1) * vocab]
        return sorted(range(vocab), key=lambda i: sl[i], reverse=True)[:5]

    configs = [(0, 0, "0", 0), (32, 1, "0", 0), (4096, 0, "0", 0), (4096, 1, "0", 0),
               (0, 0, "0", 1)]  # isolate wave GEMV from changes to expert residency
    if os.getenv("SCORIA_NANO_5060M", "4") != "0":
        configs.append((4096, 1, os.getenv("SCORIA_NANO_5060M", "4"), 0))

    baseline = None
    base_top5 = None
    for mib, overlap, use_5060, wave in configs:
        dump = tmp_path / f"{mib}-{overlap}-{use_5060}-{wave}"
        env = dict(os.environ, SCORIA_NANO_WAVE_GEMV=str(wave),
                   SCORIA_NANO_CACHE_STATS="1", SCORIA_NANO_CACHE_MIB=str(mib),
                   SCORIA_NANO_OVERLAP=str(overlap), SCORIA_NANO_5060M=use_5060)
        run = subprocess.run(cmd + ["--dump", str(dump)], check=True, env=env, capture_output=True, text=True)
        stats = re.findall(r"hits=(\d+) misses=(\d+) bytes=(\d+) evictions=(\d+)", run.stderr)
        assert len(stats) == n_pos
        for hits, misses, size, evictions in stats:
            assert int(hits) + int(misses) == 280
            assert int(size) % 3342336 == 0
        if use_5060 == "0":
            if mib == 0:
                assert all(h == "0" and e == "0" and b == "0" for h, _, b, e in stats)
            elif mib == 32:
                assert any(int(e) > 0 for _, _, _, e in stats)
            else:
                assert any(int(h) > 0 for h, _, _, _ in stats)
        logits = read_logits(dump)
        if baseline is None:
            baseline = logits
            base_top5 = [top5_ids(baseline, p) for p in range(n_pos)]
        else:
            diffs = [abs(a - b) for a, b in zip(logits, baseline)]
            max_diff = max(diffs)
            mae = sum(diffs) / len(diffs)
            assert max_diff < 2.5e-2, f"max logit diff {max_diff} for mib={mib} overlap={overlap} 5060m={use_5060}"
            assert mae < 3e-3, f"mae {mae} for mib={mib} overlap={overlap} 5060m={use_5060}"
            for p in range(n_pos):
                assert top5_ids(logits, p) == base_top5[p]


def test_nano_batch_plan(monkeypatch):
    queue = serve.NanoPrefillQueue()
    monkeypatch.setattr(serve, "_render_chat", lambda body: (body["tokens"],))
    common = list(range(32))
    for tails, expected in [([[40], [41], [42]], 32), ([[40], [40]], 32), ([[], [40]], 31)]:
        group = [{"body": {"tokens": common + tail}} for tail in tails]
        queue.plan(group)
        assert [x.get("prefix") for x in group] == [expected] * (len(group) - 1) + [None]
    for body in ({"tokens": [9, 8, 7]}, {}):
        group = [{"body": {"tokens": common}}, {"body": body}]
        queue.plan(group)
        assert all("prefix" not in x for x in group)


@pytest.mark.parametrize("ctx", [262144, 524288])
def test_nano_context_budget(monkeypatch, ctx):
    """Reserve room for the first output and allow every remaining slot."""
    from types import SimpleNamespace
    import threading

    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "ENGINE", SimpleNamespace(ctx=ctx, lock=threading.Lock()))
    handler = object.__new__(serve.H)
    handler._json = lambda code, obj: (code, obj)
    calls = []
    handler._run = lambda prompt, thinking, max_new, *args, **kwargs: calls.append((len(prompt), max_new))
    for remaining in (2, 1, 0, -1):
        size = ctx - remaining
        plan = {"rendered": ([], [], [], [], None, [42] * size)}
        result = handler._chat({"max_tokens": 64}, plan)
        if remaining <= 0:
            code, response = result
            assert code == 400
            message = response["error"]["message"]
            assert str(size) in message and str(ctx) in message
    assert calls == [(ctx - 2, 2), (ctx - 1, 1)]


@pytest.mark.parametrize("ctx", [262144, 524288])
def test_nano_long_prefix_protocol(monkeypatch, ctx):
    """Exercise queue planning and the real worker wire format without a GPU."""
    from io import StringIO
    from types import SimpleNamespace

    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "STOPS", [2])
    monkeypatch.setattr(serve, "_render_chat", lambda body: (body["tokens"],))
    shared = ctx - 2
    group = [{"body": {"tokens": [7] * shared + [tail]}} for tail in (1024, 1025)]
    serve.NanoPrefillQueue().plan(group)
    assert group[0]["prefix"] == shared and "prefix" not in group[1]

    engine = object.__new__(serve.Engine)
    engine.p = SimpleNamespace(stdin=StringIO(), poll=lambda: None,
                               stdout=StringIO(f"R {shared} 1 7.5\nT 123\nD length 1 0.1 1 0 0\n"))
    events = list(engine.generate(group[0]["rendered"][-1], 1, 0, 1, 0, 42,
                                  prefix_hints=[group[0]["prefix"]]))
    assert engine.p.stdin.getvalue() == (
        f"P 1 {shared}\nG 1 0 1 0 42 1 2 {ctx - 1} " + "7 " * shared + "1024\n"
    )
    assert events[0] == ("R", {"reused": shared, "prefilled": 1, "prefill_ms": 7.5})
    assert events[1] == ("T", [123])
    assert events[2][1]["n_gen"] == 1


def test_nano_queue_after_error(monkeypatch):
    import concurrent.futures
    import threading

    queue = serve.NanoPrefillQueue()
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "_render_chat", lambda body: (list(range(20)) + [body],))
    barrier = threading.Barrier(8)
    seen = []

    def request(i):
        barrier.wait(timeout=5)
        with queue.turn(i) as plan:
            seen.append((i, plan.get("prefix")))
            if i == 3:
                raise ValueError("client failed")
            return i

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(request, i) for i in range(8)]
        for i, future in enumerate(futures):
            if i == 3:
                with pytest.raises(ValueError):
                    future.result(timeout=5)
            else:
                assert future.result(timeout=5) == i
    assert sorted(i for i, _ in seen) == list(range(8))
    assert not queue.pending
    assert seen[-1][1] is None


@pytest.mark.skipif(not os.getenv("NANO_TOKENIZER_GGUF"), reason="requires Nano tokenizer only")
@pytest.mark.parametrize("streaming", [True, False])
def test_nano_tool_roundtrip(monkeypatch, streaming):
    from gguf_tokenizer import GgufTokenizer
    from types import SimpleNamespace

    tok = GgufTokenizer(os.environ["NANO_TOKENIZER_GGUF"])
    for key, value in dict(TOK=tok, MODEL_ARCH="nemochonk", A=SimpleNamespace(effort="low"),
                           THINK_O=34, THINK_C=35, TOOL_O=tok._vocab["[TOOL_CALLS]"],
                           STOPS=[tok.eos_id, tok.eot_id]).items():
        monkeypatch.setattr(serve, key, value)
    tools = [{"type": "function", "function": {"name": "read"}}]
    body = {"messages": [{"role": "user", "content": "read files"}], "tools": tools}
    assert "[AVAILABLE_TOOLS]" in tok.decode(serve._render_chat(body)[-1])
    assert "[AVAILABLE_TOOLS]" not in tok.decode(serve._render_chat(dict(body, tool_choice="none"))[-1])

    def parse(text, available=tools):
        st = serve.make_stream(False, tools=available)
        ids = tok.encode(text, False)
        chunks = [[i] for i in ids] if streaming else [ids]
        return [event for chunk in chunks for event in st.feed(chunk)] + st.finish()

    first = '[TOOL_CALLS]read[ARGS]{"path":"ž.py"}'
    second = '[TOOL_CALLS]read[ARGS]{}'
    events = parse("[THINK]plan[/THINK]" + first + second)
    calls = [v for k, v in events if k == "tool_call"]
    assert [c["index"] for c in calls] == [0, 1]
    assert calls[0]["id"] != calls[1]["id"]
    body["messages"].append(dict(role="assistant", content=None, tool_calls=calls))
    for call, result in zip(reversed(calls), ["second", "first"]):
        body["messages"].append(dict(role="tool", tool_call_id=call["id"], content=result))
    replay = tok.decode(serve._render_chat(body)[-1])
    assert first + second in replay
    assert replay.index("[TOOL_RESULTS]first") < replay.index("[TOOL_RESULTS]second")
    for bad in [first[:-1], second.replace("read", "unknown"), second.replace("{}", "[]")]:
        assert parse(bad) == [("content", bad)]
    assert all(k == "content" for k, v in parse(first, []))


def test_nano_call_boundaries(monkeypatch):
    monkeypatch.setattr(serve, "MODEL_ARCH", "nemochonk")
    monkeypatch.setattr(serve, "THINK_O", 1)

    class Tokenizer:
        def decode(self, ids):
            return "".join(map(chr, ids)).replace("@", "[TOOL_CALLS]")

    st = serve.NanoStream(False, tools=[{"function": {"name": "read"}}],
                          tok=Tokenizer(), think_c=2, tool_o=ord("@"), stops=[3])
    assert not any(k == "tool_call" for k, _ in st.feed([1, ord("@"), 2]))
    assert st.feed(map(ord, '@read[ARGS]{"file":')) == []
    events = st.feed(map(ord, '"a"}@read[ARGS]{'))
    assert events[0][0] == "tool_call"
    assert events[0][1]["function"] == {"name": "read", "arguments": '{"file":"a"}'}
    assert st.finish() == [("content", "[TOOL_CALLS]read[ARGS]{")]


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_prefill_tiles(tmp_path):
    """Check mixed image/text rows, an odd checkpoint and a short final tile."""
    from array import array

    image = tmp_path / "image.f32"
    image.write_bytes((array("f", [0.25, -0.5]) * 3072).tobytes())
    prefix = ([1, 2599, 9056, 1398, 10188, 1460] * 11)[:65]
    prefix[3:5] = [-1, -2]
    prompts = [prefix + [2599, 9056, 1398, 10188, 1460],
               prefix + [9056, 2599, 10188, 1460, 1398, 2599]]

    def run(rows):
        # Hold expert arithmetic constant. Cache migrations switch between
        # CPU FP32 and XTX FP16 and can change near-tied token decisions.
        env = dict(os.environ, SCORIA_NANO_PREFILL_ROWS=str(rows), SCORIA_NANO_5060M="0",
                   SCORIA_NANO_CACHE_MIB="0", SCORIA_NANO_CACHE_STATS="0",
                   SCORIA_NANO_STATS="1", SCORIA_NANO_PAIR_PREFILL="1", SCORIA_NANO_REUSE="1")
        lines = []
        for prompt in prompts:
            lines.extend(["P 1 65", f"V {image} 2:test", "G 4 0 1 0 42 0 " +
                          " ".join(map(str, [len(prompt), *prompt]))])
        binary = str(BUILD / "scoria-serve")
        # A closed pipe signals cancellation to the engine during prefill.
        commands = tmp_path / "commands"
        commands.write_text("\n".join([*lines, "Q", ""]))
        with commands.open() as stream:
            result = subprocess.run([binary, os.environ["SCORIA_NANO_GGUF"], "--ctx", "4096"],
                                    stdin=stream, env=env, text=True,
                                    capture_output=True, check=True, timeout=180)
        fields = [line.split() for line in result.stdout.splitlines()]
        assert [f[1:3] for f in fields if f[0] == "R"] == [["0", "70"], ["65", "6"]]
        assert ("Nano batch host time" in result.stderr) == bool(rows)
        ids = [int(x) for f in fields if f[0] == "T" for x in f[1:]]
        assert len(ids) == 8
        return ids

    assert run(64) == run(0)


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_large_tiles_and_split_decode(tmp_path):
    # 256 prompt rows plus a scalar tail. Disable residency changes for parity.
    prompt = [1] + [2599, 9056, 1398, 10188] * 64
    commands = tmp_path / "requests"
    commands.write_text("G 8 0 1 0 42 0 257 " + " ".join(map(str, prompt)) + "\nQ\n")

    def generate(rows, **options):
        env = dict(os.environ, SCORIA_NANO_PREFILL_ROWS=str(rows), SCORIA_NANO_5060M="0",
                   SCORIA_NANO_CACHE_MIB="0", SCORIA_NANO_CACHE_STATS="0",
                   SCORIA_NANO_STATS="1", SCORIA_NANO_DECODE_PROFILE="1", **options)
        env.pop("SCORIA_NANO_PRELOAD", None)
        with commands.open() as stream:
            result = subprocess.run([BUILD / "scoria-serve", os.environ["SCORIA_NANO_GGUF"],
                                     "--ctx", "4096"], stdin=stream, env=env, text=True,
                                    capture_output=True, check=True, timeout=180)
        assert "dec_prof serve] steps=7 " in result.stderr
        if rows > 64:
            assert f"max_rows={rows} " in result.stderr
        ids = [int(x) for line in result.stdout.splitlines() if line.startswith("T ")
               for x in line.split()[1:]]
        assert len(ids) == 8
        return ids

    ref = generate(64)
    assert generate(128, SCORIA_NANO_SPLIT_ROUTER="1") == ref
    assert generate(256, SCORIA_NANO_SPLIT_ROUTER="1", SCORIA_NANO_CPU_POOL="1") == ref
    assert generate(256, SCORIA_NANO_PF_WMMA="1", SCORIA_NANO_SPLIT_ATTN="1",
                    SCORIA_NANO_WAVE_GEMV="1") == ref


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
@pytest.mark.parametrize("balance,group4,rows", [(False, True, 64), (True, False, 64), (True, True, 512)])
def test_nano_stream_and_eviction(tmp_path, balance, group4, rows):
    # Layer 8 is routed. Fill all 64 slots, then force eviction and ring reuse.
    profile = tmp_path / "ranked"
    profile.write_text("nano-v1\n" + "\n".join(str(8 * 512 + i) for i in range(64)))
    env = dict(os.environ, SCORIA_NANO_PRELOAD=str(profile), SCORIA_NANO_PRELOAD_PCT="100",
               SCORIA_NANO_CACHE_HOT_PCT="50", SCORIA_NANO_CACHE_ADAPT="1",
               SCORIA_NANO_CACHE_MIB="204", SCORIA_NANO_CACHE_STATS="0", SCORIA_NANO_5060M="0",
               SCORIA_NANO_PREFILL_ROWS=str(rows), SCORIA_NANO_PF_GROUP4=str(int(group4)),
               SCORIA_NANO_PF_BALANCE=str(int(balance)), SCORIA_NANO_PF_STREAM=str(int(not balance)),
               SCORIA_NANO_PF_FAST=str(int(balance and rows > 64)),
               SCORIA_NANO_PF_STREAM_SLOTS="1", SCORIA_NANO_PF_PROFILE="1",
               SCORIA_NANO_PF_STREAM_CPU_US_ROW="1000", SCORIA_NANO_DEFER_PROMO="1",
               SCORIA_NANO_SPLIT_ROUTER="1", SCORIA_NANO_STATS="1")
    commands = tmp_path / "commands"
    prompt = [1] + [2599, 9056, 1398, 10188] * (rows // 4)
    commands.write_text(f"G 8 0 1 0 42 0 {len(prompt)} " + " ".join(map(str, prompt)) + "\nQ\n")
    with commands.open() as stream:
        result = subprocess.run([BUILD / "scoria-serve", os.environ["SCORIA_NANO_GGUF"],
                                 "--ctx", "4096"], env=env, stdin=stream, text=True,
                                capture_output=True, check=True, timeout=180)
    assert "Nano preloaded 64 experts" in result.stderr
    stats = re.search(r"pf_stream: (\d+) exps, (\d+) routes on XTX, (\d+) host routes", result.stderr)
    assert stats, result.stderr
    experts, gpu, cpu = map(int, stats.groups())
    assert 0 < experts <= gpu and cpu > 0
    assert sum(map(int, re.findall(r"Nano PF CPU: routes=(\d+)", result.stderr))) == cpu
    if balance:
        assert "pf_balance:" in result.stderr and experts > 4  # wrap the promotion ring
        # All but layer 8 start empty for this single prefill tile.
        assert 27 * rows * 10 <= gpu + cpu <= 28 * rows * 10
        if rows > 64:
            assert f"max_rows={rows} " in result.stderr
    assert sum(len(line.split()) - 1 for line in result.stdout.splitlines() if line.startswith("T ")) == 8


@pytest.mark.skipif(not os.getenv("SCORIA_NANO_GGUF"), reason="requires Nano and gfx1100")
def test_nano_decode_boundaries():
    """Clip a wide proposal at the context limit, a stop ID and an odd budget."""
    prompt = [1] + [2599, 9056, 1398, 10188, 1460, 13125, 1452] * 8
    cmd = [BUILD / "scoria-serve", os.environ["SCORIA_NANO_GGUF"],
           "--ctx", str(len(prompt) + 19), "--nano-lookup"]
    env = dict(os.environ, SCORIA_NANO_REUSE="1", SCORIA_NANO_VERIFY_ROWS="16",
               SCORIA_NANO_CACHE_STATS="0")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        def request(limit, stops=()):
            print("G", limit, 0, 1, 0, 42, len(stops), *stops, len(prompt), *prompt,
                  file=proc.stdin, flush=True)
            ids = []
            for line in proc.stdout:
                f = line.split()
                if f[0] == "T":
                    ids.extend(map(int, f[1:]))
                elif f[0] == "D":
                    assert len(ids) == int(f[2]) == int(f[4]) + int(f[6])
                    return ids, f[1], int(f[6])
                elif f[0] != "R":
                    pytest.fail(line)
            pytest.fail("worker exited early")

        try:
            assert proc.stdout.readline().startswith("READY")
            ids, reason, accepted = request(128)
            assert reason == "length" and len(ids) == 19 and accepted >= 15
            stop = ids[5]
            stopped, reason, _ = request(19, [stop])
            assert reason == "stop" and stopped == ids[:ids.index(stop)+1]
            assert request(7)[0] == ids[:7]
            assert request(19)[0] == ids
        finally:
            if proc.poll() is None:
                print("Q", file=proc.stdin, flush=True)
