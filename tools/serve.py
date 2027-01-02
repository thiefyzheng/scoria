#!/usr/bin/env python3
"""OpenAI-compatible chat server for scoria (one request at a time).

Front end only: Qwen's own chat encoder / response parser (the checkpoint's encoding_qwen4.py, via its tokenizer)
renders the prompt and parses tool calls; build/scoria-serve runs the model (prefix reuse, sampling, drafting).
Streams reasoning as `reasoning_content`, text as `content`, and each tool call as soon as it closes; honours OpenAI
`stop` sequences (held back across token boundaries so they never leak). Every request is logged to a JSONL
file with its prompt reuse, prefill time and decode speed.

usage: serve.py PACK [--port 8090] [--ctx 65536] [--model-dir DIR] [--log FILE] [--effort high]
"""
import argparse, base64, contextlib, hashlib, io, json, os, re, shlex, signal, struct, subprocess, sys, threading, time, urllib.parse, urllib.request, uuid
from functools import cached_property
from pathlib import Path
from collections import deque
from itertools import islice
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import paths
except ImportError:
    from tools import paths

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WS = os.environ.get("SCORIA_WORKSPACE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo parent: models, llama.cpp, data


def build_parser():
    ap = argparse.ArgumentParser(
        description="OpenAI-compatible HTTP chat server backed by scoria-serve.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("pack", nargs="?", default=None, help="path to .gguf (first shard or single file) or .scoria model pack (optional with --no-model or --setup)")
    ap.add_argument("--no-model", action="store_true",
                    help="start HTTP server with no model loaded so you can pick and load one from the WebUI")
    ap.add_argument("--models-dir", action="append", default=[], metavar="DIR",
                    help="directory to scan for compatible .gguf/.scoria models (repeatable; defaults to workspace/repo/cwd with --no-model)")
    ap.add_argument("--web-model", action="append", default=[], metavar="PACK",
                    help="additional compatible weights for the browser loader (repeatable)")
    ap.add_argument("--setup", action="store_true",
                    help="run hardware-scanning setup wizard (tools/setup.py) to recommend and download a model pack")
    ap.add_argument("--update", action="store_true",
                    help="update this scoria checkout (git pull --ff-only, rebuild, refresh Python deps) and exit; "
                         "the server checks for updates once a day (SCORIA_NO_UPDATE_CHECK=1 turns that off)")
    ap.add_argument("--port", type=int, default=8090, help="HTTP listen port")
    ap.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    ap.add_argument("--profile", default=None, choices=["iq5", "q5-stream", "q5k-max", "desktop", "ram32"],
                    help="VRAM/quality preset: iq5 (default pack: 5.31 bpw IQ5_KS/IQ5_K + INT8 KV stream, 2048-group "
                         "cache), q5-stream (5.25 bpw q5g64 + FP16 KV stream, 8192-group cache), "
                         "q5k-max (5.5 bpw Q5_K + INT8 KV stream, 4096-group cache), "
                         "desktop (no-iGPU single-XTX: FP16 KV stream + 2048-group cache, -510 MiB VRAM), or "
                         "ram32 (32 GiB host RAM: no PLE mlock + VRAM-only 65K INT8 KV)")
    ap.add_argument("--ctx", type=int, default=None,
                    help="max context length (default 65536, or 262144 with --profile iq5|q5-stream|q5k-max|desktop)")
    ap.add_argument("--nano-misses", choices=("cpu", "igpu", "hybrid"),
                    help="Nano expert cache misses (default SCORIA_NANO_MISSES or cpu). "
                         "hybrid splits batched prefill between CPU and iGPU, keeping decode on CPU. "
                         "igpu and hybrid require Vulkan.")
    ap.add_argument("--nano-lookup", action="store_true", help="experimental Nano prompt-lookup speculation")
    ap.add_argument("--kv", type=int, default=0, help="KV cache precision in bits (8, 16, or 0 for auto)")
    ap.add_argument("--kv-stream", action=argparse.BooleanOptionalAction, default=None,
                    help="enable or disable Host-RAM QSA KV streaming (default: profile/engine auto)")
    ap.add_argument("--kv-cache-g", type=int, default=0, help="GPU hot-group cache per QSA layer (power of 2 >= 512)")
    ap.add_argument("--kvbits", default="", help="experimental KVBits (.kvbits) cross-layer INT4 KV codec path")
    ap.add_argument("--mtp", type=int, default=None, help="speculative decoding MTP draft depth K")
    ap.add_argument("--dflash", default="", help="Glimmer draft GGUF or experimental Nano DFlash2 directory")
    ap.add_argument("--draft-vocab", default=os.path.join(ROOT, "data", "draft-vocab", "qwen4-mtp.txt"),
                    help="MTP draft vocabulary file (used with --mtp; the shipped one makes --profile iq5 with MTP fit "
                         "in 24 GiB; pass '' for the full head)")
    ap.add_argument("--model-dir", default=paths.resolve_model_dir(workspace=WS),
                    help="Hugging Face checkpoint directory for tokenizer, chat template, and vision weights")
    ap.add_argument("--model-id", default="scoria-qwen4-35b-a3b",
                    help="model ID reported by /v1/models and chat completions")
    ap.add_argument("--log", default=paths.resolve_log_path(),
                    help="JSONL file path for per-request metrics logging (default $SCORIA_LOG or ~/.local/state/scoria/serve-log.jsonl)")
    ap.add_argument("--effort", default="high", help="reasoning effort when the request names none: xhigh|high|low|off")
    ap.add_argument("--engine-bin", default=os.path.join(ROOT, "build", "scoria-serve"), help="path to scoria-serve binary")
    ap.add_argument("--engine-args", default="", help="extra args for scoria-serve")
    ap.add_argument("--think-budget", type=int, default=0,
                    help="max reasoning tokens per reply (0 = no limit): past it the server closes the think block "
                         "(a short note + </think>) and the model goes on to its answer or tool call")
    ap.add_argument("--cache-mb", type=int, default=4096, help="prefix cache budget in MiB (0 disables)")
    ap.add_argument("--cache-ttl", type=int, default=1800, help="prefix cache entry TTL in seconds (0 disables expiry)")
    ap.add_argument("--cache-dir", default=paths.resolve_cache_dir(),
                    help="persist prefix cache snapshots to this SSD directory (empty = host RAM; default $SCORIA_CACHE_DIR or config)")
    ap.add_argument("--idle-unload", type=int, default=0,
                    help="unload scoria-serve (freeing all VRAM) after N idle seconds; auto-reloads on next request (0 disables)")
    ap.add_argument("--lazy-load", action="store_true",
                    help="start HTTP server immediately without loading weights until the first request or POST /load")
    ap.add_argument("--vision", action=argparse.BooleanOptionalAction, default=True,
                    help="enable vision encoder (CPU by default; pass --vision-device cuda for an auxiliary CUDA GPU)")
    ap.add_argument("--mmproj", help="Glimmer or Nano vision projector GGUF (default: auto-discover sibling mmproj*.gguf)")
    ap.add_argument("--vision-device", default="cpu", choices=["cpu", "cuda", "5060m", "xtx", "igpu", "npu"],
                    help="vision encoder device: cpu, npu (OpenVINO), igpu (Vulkan), cuda/5060m (Qwen/Glimmer/Nano), or on-demand xtx (Glimmer)")
    ap.add_argument("--vision-mode", default="bf16", choices=["bf16", "fp8", "nvfp4"],
                    help="CUDA vision encoder precision (when --vision-device cuda)")
    ap.add_argument("--vision-lib", default="",
                    help="path to libscoria_vision.so (default: next to --engine-bin)")
    ap.add_argument("--vision-swap", type=int, default=0,
                    help="dynamically suspend K CUDA-offloaded layers to load vision on demand (0 = keep vision resident)")
    return ap


# Runtime globals, filled by init(). Kept at module scope so the pure helpers below (Stream, StopMatcher, tool-call
# parsing, SSE framing) import without a GPU, tokenizer or checkpoint -- see tests/py/.
A = build_parser().parse_args(["<unset>"])
TOK = Q = None
MODEL_ARCH = "qwen4exp"
GEN = {}
IM_END, EOT = 248046, 248044
THINK_O = THINK_C = TOOL_O = None
# closes a reasoning block that ran past --think-budget (the wording Qwen suggests for budget-forced answers)
THINK_BUDGET_NOTE = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
                     "directly now.\n")
THINK_BUDGET_IDS = []
STOPS = [IM_END, EOT]
ENGINE = None
VISION = None
VISION_LIB = ""
VISION_SWAP = 0
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
MAX_STOP_SEQS = 4
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)
VisionEncoder5060M = VisionEncoderCPU = compute_mrope_3d = None


STARTED = time.time()   # wall clock at server start: the dashboard's "since restart" window
RECENT_LOGS = deque(maxlen=2000)
RECENT_LOGS_LOCK = threading.Lock()


def _light_log_record(rec):
    return {k: v for k, v in rec.items() if k not in ("text", "ids", "gen")}

# Cover prompt construction and streaming as well as native engine access.
REQUEST_LOCK = threading.Lock()


SUPPORTED_ARCHES = ("qwen4exp", "muse-glimmer", "nemochonk")
DEFAULT_MODEL_IDS = {
    "qwen4exp": "scoria-qwen4-35b-a3b",
    "muse-glimmer": "muse-glimmer-1.5-30b",
    "nemochonk": "nemochonk-nano-95b-a7b",
}
_AUTO_MODEL_IDS = set(DEFAULT_MODEL_IDS.values()) | {"qwen4-35b-a3b", ""}
_SKIP_SCAN_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__",
    ".venv", "venv", "venv-conv", "build", "kvcache", ".cache", ".pytest_cache",
}
_SECOND_SHARD_RE = re.compile(r"-(?!00001-)\d{5}-of-\d{5}\.gguf$")


def _is_model_filename(name):
    low = name.lower()
    if low.startswith("mmproj-") or low.startswith("dflash-"):
        return False
    if _SECOND_SHARD_RE.search(name):
        return False
    return low.endswith(".gguf") or low.endswith(".scoria")


def _skip_gguf_val(f, vt):
    if vt in (0, 1, 7):
        f.seek(1, 1)
    elif vt in (2, 3):
        f.seek(2, 1)
    elif vt in (4, 5, 6):
        f.seek(4, 1)
    elif vt in (10, 11, 12):
        f.seek(8, 1)
    elif vt == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}.get(et)
        if sz:
            f.seek(cnt * sz, 1)
        else:
            for _ in range(cnt):
                _skip_gguf_val(f, et)


def _peek_gguf_arch(path):
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            _, _, nkv = struct.unpack("<IQQ", f.read(20))
            for _ in range(nkv):
                k = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.architecture" and vt == 8:
                    return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")
                _skip_gguf_val(f, vt)
    except Exception:
        return ""
    return ""


def _model_arch(path):
    p = str(path)
    low = p.lower()
    if low.endswith(".scoria"):
        return "qwen4exp"
    if low.endswith(".gguf"):
        mod = sys.modules.get("gguf_tokenizer")
        if mod is not None and hasattr(mod, "peek_gguf_arch"):
            return mod.peek_gguf_arch(p)
        return _peek_gguf_arch(p)
    return ""


def _scan_models_dir(base_dir, max_depth=3):
    from pathlib import Path

    found = []
    base = Path(base_dir)
    if not base.is_dir():
        return found
    for dirpath, dirnames, filenames in os.walk(str(base), followlinks=False):
        rel = os.path.relpath(dirpath, str(base))
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _SKIP_SCAN_DIRS and not d.startswith(".") and not d.startswith("pytest-")
                and not os.path.islink(os.path.join(dirpath, d))
            )
        for fn in sorted(filenames):
            if not _is_model_filename(fn):
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.islink(fp) or not os.path.isfile(fp):
                continue
            found.append(Path(fp))
    return found


def web_models():
    from pathlib import Path

    models = []
    seen = set()

    def add(p, skip_symlink=True):
        p = Path(p)
        if not p.is_file() or (skip_symlink and p.is_symlink()):
            return
        if not _is_model_filename(p.name):
            return
        try:
            rp = p.resolve()
        except OSError:
            return
        if rp in seen:
            return
        if _model_arch(rp) not in SUPPORTED_ARCHES:
            return
        seen.add(rp)
        models.append(str(p))

    def scan_roots(roots):
        dir_seen = set()
        for d in roots:
            if not d:
                continue
            try:
                rd = os.path.realpath(d)
            except OSError:
                continue
            if rd in dir_seen:
                continue
            dir_seen.add(rd)
            for p in _scan_models_dir(d, max_depth=3):
                add(p, skip_symlink=True)

    if A.pack:
        models.append(A.pack)
        try:
            seen.add(Path(A.pack).resolve())
        except OSError:
            pass

    for p in A.web_model:
        add(p, skip_symlink=False)

    if A.models_dir:
        scan_roots(A.models_dir)
    elif A.pack is None:
        scan_roots(paths.configured_model_dirs(workspace=WS, root=ROOT, cwd=os.getcwd()))
    elif not A.web_model:
        # GGUF repositories often keep each quantization in its own directory.
        root = Path(A.pack).absolute().parent
        roots = [root]
        quant = re.compile(r"(?:UD-)?I?Q[0-9][A-Za-z0-9_-]*")
        if quant.fullmatch(root.name) and root.parent.name.lower().endswith("-gguf"):
            roots.extend(d for d in root.parent.iterdir() if d != root and quant.fullmatch(d.name)
                         and d.is_dir() and not d.is_symlink())
        for d in roots:
            if d.is_dir():
                for p in sorted(d.glob("*")):
                    if not p.is_symlink():
                        add(p, skip_symlink=True)
    return models


def glimmer_drafters(pack):
    """Only consider local Glimmer helpers, never another model's drafter."""
    from pathlib import Path

    return sorted(str(p) for p in Path(pack).parent.glob("dflash-Muse-Glimmer-1.5-30B-*.gguf")
                  if not p.is_symlink() and p.is_file() and _peek_gguf_arch(p) == "dflash")


class Engine:
    @staticmethod
    def command(args):
        cmd = [args.engine_bin, args.pack]
        if getattr(args, "nano_lookup", False):
            cmd.append("--nano-lookup")
        if args.profile:
            cmd += ["--profile", args.profile]
        if args.ctx is not None:
            cmd += ["--ctx", str(args.ctx)]
        if args.kv:
            cmd += ["--kv", str(args.kv)]
        if args.kv_stream is True:
            cmd += ["--kv-stream"]
        elif args.kv_stream is False:
            cmd += ["--no-kv-stream"]
        if args.kv_cache_g:
            cmd += ["--kv-cache-g", str(args.kv_cache_g)]
        if args.kvbits:
            cmd += ["--kvbits", args.kvbits]
        extra = shlex.split(args.engine_args)
        if args.mtp is not None and "--mtp" not in extra:
            cmd += ["--mtp", str(args.mtp)]
        if args.dflash and "--dflash" not in extra:
            cmd += ["--dflash", args.dflash]
        mtp_on = bool(args.mtp) or "--mtp" in extra
        if mtp_on and args.draft_vocab and "--draft-vocab" not in extra:
            cmd += ["--draft-vocab", args.draft_vocab]
        if "--cache-mb" not in extra:
            cmd += ["--cache-mb", str(args.cache_mb)]
        if "--cache-ttl" not in extra:
            cmd += ["--cache-ttl", str(args.cache_ttl)]
        if args.cache_dir and "--cache-dir" not in extra:
            cmd += ["--cache-dir", args.cache_dir]
        cmd += extra
        return cmd

    def __init__(self):
        self.cmd = self.command(A) if A.pack else None
        self.p = None
        self.ctx = A.ctx
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self.last_load_s = None
        self.phase = "unloaded"
        self.phase_since = time.monotonic()
        self.phase_detail = {}
        self.last_drained = None   # set by _drain_locked() from the cancelled pass's closing D line (think budget)
        self._custom_models = []
        self.web_drafting = A.no_model and "--dflash" not in shlex.split(A.engine_args)
        self.draft_mode = "auto"
        if A.pack and not A.lazy_load:
            with self.lock:
                self._start_locked()
        if A.idle_unload > 0:
            t = threading.Thread(target=self._watchdog, daemon=True)
            t.start()

    @cached_property
    def _base_models(self):
        return web_models()

    @property
    def models(self):
        base = list(self._base_models)
        seen = set(base)
        for p in getattr(self, "_custom_models", ()):
            if p not in seen:
                base.append(p)
                seen.add(p)
        return base

    def loader(self):
        pack, ctx, kv = A.pack, A.ctx, A.kv
        models = self.models
        idx = models.index(pack) if (pack is not None and pack in models) else -1
        arches = [_model_arch(p) for p in models]
        candidates = [[os.path.basename(d) for d in glimmer_drafters(p)]
                      if self.web_drafting and arch == "muse-glimmer" else []
                      for p, arch in zip(models, arches)]
        return dict(models=[os.path.basename(p) for p in models], arches=arches,
                    nano_lookup=getattr(A, "nano_lookup", False),
                    web_drafting=self.web_drafting, drafters=candidates, draft_mode=self.draft_mode,
                    drafter=os.path.basename(A.dflash) if A.dflash else None,
                    model=idx, ctx=ctx, kv=kv, loaded=self.is_loaded(),
                    pack=pack, arch=(MODEL_ARCH if pack else None))

    def configure(self, body):
        if not isinstance(body, dict):
            raise ValueError("Expected JSON object with ctx, kv, and model or path")
        allowed = {"model", "ctx", "kv", "path"}
        if self.web_drafting:
            allowed.update(("draft_mode", "nano_lookup"))
        if not set(body).issubset(allowed) or not {"ctx", "kv"}.issubset(body):
            raise ValueError("Expected integer model, ctx and kv")
        if type(body["ctx"]) is not int or type(body["kv"]) is not int:
            raise ValueError("Expected integer model, ctx and kv")
        ctx, kv = body["ctx"], body["kv"]
        raw_path = body.get("path")
        use_path = False
        if raw_path is not None:
            if type(raw_path) is not str:
                raise ValueError("Invalid model path")
            raw_path = raw_path.strip()
            if raw_path:
                use_path = True
        if use_path:
            pack_path = os.path.expanduser(raw_path)
            if not os.path.isfile(pack_path):
                raise ValueError(f"Model file not found: {pack_path}")
            if not _is_model_filename(os.path.basename(pack_path)):
                raise ValueError(f"Unsupported model file: {os.path.basename(pack_path)}")
            pack = os.path.abspath(pack_path)
        else:
            if "model" not in body or type(body["model"]) is not int:
                raise ValueError("Expected integer model, ctx and kv")
            index = body["model"]
            models = self.models
            if not 0 <= index < len(models):
                raise ValueError("Invalid model, context or KV precision")
            pack = models[index]
        target_arch = _model_arch(pack)
        if target_arch not in SUPPORTED_ARCHES:
            raise ValueError(f"Unsupported model architecture: {target_arch or 'unknown'}")
        if target_arch == "nemochonk" and (ctx > 524288 or kv):
            raise ValueError("NemoChonk requires automatic KV precision and at most 524288 tokens")
        if not 256 <= ctx <= 1048576 or kv not in (0, 8, 16):
            raise ValueError("Invalid model, context or KV precision")
        if {"--ctx", "--kv"}.intersection(shlex.split(A.engine_args)):
            raise ValueError("Move --ctx and --kv out of --engine-args to use the loader")
        args = argparse.Namespace(**vars(A))
        args.pack, args.ctx, args.kv = pack, ctx, kv
        if type(body.get("nano_lookup", False)) is not bool:
            raise ValueError("nano_lookup must be a boolean")
        args.nano_lookup = target_arch == "nemochonk" and body.get("nano_lookup", False)
        if target_arch == "nemochonk":
            args.profile = None
            args.dflash = ""
            args.mtp = None
            args.kv_stream = None
            if MODEL_ARCH != "nemochonk":
                args.mmproj = None
        elif target_arch == "muse-glimmer" and MODEL_ARCH != "muse-glimmer":
            args.mtp = None
        elif target_arch == "qwen4exp" and MODEL_ARCH != "qwen4exp":
            args.dflash = ""
            args.mmproj = None
        mode = body.get("draft_mode", "auto")
        if self.web_drafting and target_arch == "muse-glimmer":
            choices = glimmer_drafters(pack)
            if mode == "auto":
                if len(choices) > 1:
                    raise ValueError("Multiple DFlash files found. Select one or turn acceleration off.")
                args.dflash = choices[0] if choices else ""
            elif mode == "off":
                args.dflash = ""
            else:
                args.dflash = next((p for p in choices if os.path.basename(p) == mode), "")
                if not args.dflash:
                    raise ValueError("DFlash file unavailable. Reopen model settings.")
        cmd = self.command(args)
        need_runtime = (A.pack is None or target_arch != MODEL_ARCH
                        or (pack != A.pack and target_arch != "qwen4exp"))
        runtime = _load_runtime_state(pack, target_arch, args) if need_runtime else None
        with self.lock:
            if cmd != self.cmd:
                previous = self.cmd, self.ctx
                loaded = self.is_loaded()
                self._stop_locked("reconfigure")
                self.cmd, self.ctx = cmd, ctx
                try:
                    self._start_locked()
                except Exception:
                    self.cmd, self.ctx = previous
                    self.set_phase("unloaded")
                    if loaded and previous[0]:
                        self._start_locked()
                    raise
                A.pack, A.ctx, A.kv = pack, ctx, kv
                A.nano_lookup = args.nano_lookup
                A.profile, A.dflash, A.mtp = args.profile, args.dflash, args.mtp
                A.kv_stream, A.mmproj = args.kv_stream, args.mmproj
                if runtime is not None:
                    _apply_runtime_state(runtime)
                    _VIS_EMB_CACHE.clear()
                if use_path and pack not in self.models:
                    if not hasattr(self, "_custom_models"):
                        self._custom_models = []
                    self._custom_models.append(pack)
            else:
                self._start_locked()
            self.draft_mode = mode if target_arch == "muse-glimmer" else "auto"
            return self.loader()

    def set_phase(self, phase, detail=None):
        self.phase = phase
        self.phase_since = time.monotonic()
        self.phase_detail = detail or {}

    def is_loaded(self):
        return self.p is not None and self.p.poll() is None

    def _start_locked(self):
        if self.is_loaded():
            return 0.0
        if not self.cmd:
            raise RuntimeError("No model selected; use the WebUI model loader")
        self.set_phase("loading")
        t0 = time.monotonic()
        env = None
        if getattr(A, "nano_misses", None):
            env = dict(os.environ, SCORIA_NANO_MISSES=A.nano_misses)
        p = subprocess.Popen(self.cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = p.stdout.readline()
        if not line.startswith("READY"):
            self.set_phase("unloaded")
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                pass
            raise RuntimeError("engine failed to start: " + line)
        parts = line.split()
        if len(parts) >= 2:
            self.ctx = int(parts[1])
        self.p = p
        self.last_used = time.monotonic()
        self.last_load_s = round(self.last_used - t0, 2)
        self.set_phase("idle")
        print(f"scoria-serve loaded in {self.last_load_s:.2f} s (ctx {self.ctx})", file=sys.stderr, flush=True)
        return self.last_load_s

    def _stop_locked(self, reason="manual"):
        if not self.is_loaded():
            self.p = None
            self.set_phase("unloaded")
            return False
        p = self.p
        self.p = None
        try:
            p.stdin.write("Q\n")
            p.stdin.flush()
            p.wait(timeout=10)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        self.set_phase("unloaded")
        print(f"scoria-serve unloaded ({reason}), VRAM freed", file=sys.stderr, flush=True)
        return True

    def ensure_loaded(self):
        with self.lock:
            return self._start_locked()

    def unload(self, reason="manual"):
        with self.lock:
            return self._stop_locked(reason)

    def status(self):
        loaded = self.is_loaded()
        now = time.monotonic()
        phase = self.phase
        if not loaded and phase not in ("loading", "unloaded"):
            phase = "unloaded"
        active = phase in ("prefilling", "decoding", "vision", "loading", "draining")
        return {
            "status": "ok",
            "loaded": loaded,
            "phase": phase,
            "phase_s": round(now - self.phase_since, 1),
            "phase_detail": dict(self.phase_detail),
            "ctx": self.ctx,
            "idle_s": 0.0 if (loaded and active) else (round(now - self.last_used, 1) if loaded else None),
            "idle_unload_s": A.idle_unload,
            "last_load_s": self.last_load_s,
            "started": STARTED,
            "log": os.path.abspath(os.path.expanduser(A.log)) if A.log else "",
            "cache_dir": os.path.abspath(os.path.expanduser(A.cache_dir)) if A.cache_dir else "",
        }

    def _watchdog(self):
        while True:
            time.sleep(5)
            if not self.is_loaded():
                continue
            if self.phase in ("prefilling", "decoding", "vision", "loading", "draining"):
                continue
            if time.monotonic() - self.last_used < A.idle_unload:
                continue
            if not self.lock.acquire(blocking=False):
                continue
            try:
                if (self.is_loaded()
                        and self.phase not in ("prefilling", "decoding", "vision", "loading", "draining")
                        and (time.monotonic() - self.last_used >= A.idle_unload)):
                    self._stop_locked(f"idle {A.idle_unload}s")
            finally:
                self.lock.release()

    def cache_stats(self):
        with self.lock:
            if not self.is_loaded():
                return {"loaded": False, "entries": 0, "used_mb": 0.0, "budget_mb": float(A.cache_mb),
                        "ttl_s": A.cache_ttl, "hits": 0, "reused_tokens": 0}
            try:
                self.p.stdin.write("S\n")
                self.p.stdin.flush()
                line = self.p.stdout.readline()
            except OSError as e:
                self.p = None
                return {"loaded": False, "error": f"engine pipe error: {e}"}
            f = line.split() if line else []
            if len(f) < 7 or f[0] != "S":
                return {"loaded": False, "error": line.strip() if line else "engine exited"}
            return {"loaded": True, "entries": int(f[1]), "used_mb": float(f[2]), "budget_mb": float(f[3]),
                    "ttl_s": int(f[4]), "hits": int(f[5]), "reused_tokens": int(f[6])}

    def suspend_5060m(self, k: int):
        self._start_locked()
        self.p.stdin.write(f"VS {k}\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line or not line.startswith("OK"):
            raise RuntimeError("VS failed: " + (line or "eof"))

    def resume_5060m(self):
        self.p.stdin.write("VR\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line or not line.startswith("OK"):
            raise RuntimeError("VR failed: " + (line or "eof"))

    def generate(self, prompt, max_new, temp, top_p, top_k, seed, prefix_hints=(), vision_arg=None):
        """yields ('R', dict) once, then ('T', [ids]) ..., then ('D', dict). Caller holds self.lock."""
        handed_off = False
        try:
            self._start_locked()
            self.last_used = time.monotonic()
            self.set_phase("prefilling", {"prompt": len(prompt)})
            if prefix_hints:
                self.p.stdin.write("P " + str(len(prefix_hints)) + " " + " ".join(str(x) for x in prefix_hints) + "\n")
            if vision_arg is not None:
                shm_path, rope_delta = vision_arg
                self.p.stdin.write(f"V {shm_path} {rope_delta}\n")
            req = [max_new, temp, top_p, top_k, seed, len(STOPS), *STOPS, len(prompt), *prompt]
            self.p.stdin.write("G " + " ".join(str(x) for x in req) + "\n")
            self.p.stdin.flush()
            handed_off = True
        finally:
            if not handed_off and vision_arg is not None:
                with contextlib.suppress(OSError):
                    os.unlink(vision_arg[0])
        finished = False
        try:
            gen_count = 0
            while True:
                line = self.p.stdout.readline()
                if not line:
                    self.p = None
                    raise RuntimeError("engine exited")
                f = line.split()
                if not f:
                    continue
                if f[0] == "T":
                    toks = [int(x) for x in f[1:]]
                    gen_count += len(toks)
                    self.phase_detail["gen"] = gen_count
                    yield "T", toks
                elif f[0] == "R":
                    info = {"reused": int(f[1]), "prefilled": int(f[2]), "prefill_ms": float(f[3])}
                    self.set_phase("decoding", {"prompt": len(prompt), "reused": info["reused"],
                                                "prefilled": info["prefilled"], "gen": 0})
                    yield "R", info
                elif f[0] == "D":
                    d = {"reason": f[1], "n_gen": int(f[2]), "decode_ms": float(f[3]), "steps": int(f[4])}
                    if len(f) > 6:
                        d["drafted"], d["accepted"] = int(f[5]), int(f[6])
                    finished = True
                    yield "D", d
                    return
                elif f[0] == "E":
                    finished = True
                    raise RuntimeError("engine: " + line[2:].strip())
        finally:
            if not finished and self.is_loaded():
                self._drain_locked()
            self.last_used = time.monotonic()
            self.set_phase("idle" if self.is_loaded() else "unloaded")

    def _drain_locked(self):
        """The caller abandoned a generation early (stop string hit, client disconnected). Send 'C' so scoria-serve
        aborts decoding immediately, then consume any already-buffered T lines up to the closing D/E so the next
        request never reads this one's tail. Caller holds self.lock.
        Sets self.last_drained to the drained tail + stats only when the drain ends on a full D line; it is cleared
        first, so an EOF / E / failed drain never leaves a previous request's tail for the caller to resume from."""
        self.last_drained = None
        self.set_phase("draining", dict(self.phase_detail))
        try:
            try:
                self.p.stdin.write("C\n")
                self.p.stdin.flush()
            except OSError:
                pass
            drained = []
            while True:
                line = self.p.stdout.readline()
                if not line:
                    self.p = None
                    return
                if line[:1] == "T":
                    drained += [int(x) for x in line.split()[1:]]
                if line[:1] in ("D", "E"):
                    f = line.split()
                    if f[0] == "D" and len(f) > 4:   # kept for callers that resume (think budget)
                        self.last_drained = {"toks": drained, "n_gen": int(f[2]), "decode_ms": float(f[3]), "steps": int(f[4]),
                                             **({"drafted": int(f[5]), "accepted": int(f[6])} if len(f) > 6 else {})}
                    return
        except Exception as e:
            print(f"engine drain failed ({e}); restarting on next request", file=sys.stderr, flush=True)
            self._stop_locked("drain failed")


def load_pil_image(url: str):
    if url.startswith("data:"):
        from PIL import Image
        _, b64 = url.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64)))
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported image URL scheme: {scheme!r}")
    from PIL import Image
    with urllib.request.urlopen(url, timeout=15) as r:
        return Image.open(io.BytesIO(r.read()))


_VIS_EMB_CACHE = {}  # sha256(url) -> (np.ndarray [n_tok, 2048], (t, gh, gw))
_VIS_CPU_FALLBACK = None


def _encode_vision_batch(enc, images):
    """Split on memory pressure before falling back to CPU for one image."""
    global _VIS_CPU_FALLBACK
    try:
        embeds, grids = enc.encode_images(images)
    except Exception as ex:
        if "out of memory" not in str(ex).lower() and "scoria_vision_forward" not in str(ex):
            raise
        enc.trim_scratch()
        if len(images) > 1:
            mid = len(images) // 2
            yield from _encode_vision_batch(enc, images[:mid])
            yield from _encode_vision_batch(enc, images[mid:])
            return
        if isinstance(enc, VisionEncoderCPU):
            raise
        if _VIS_CPU_FALLBACK is None:
            _VIS_CPU_FALLBACK = VisionEncoderCPU(A.model_dir, A.pack)
        embeds, grids = _VIS_CPU_FALLBACK.encode_images(images)
    else:
        enc.trim_scratch()
    sizes = [int(t * h * w) // 4 for t, h, w in grids]
    if len(grids) != len(images) or sum(sizes) != len(embeds):
        raise ValueError("Vision embedding count does not match image grids")
    start = 0
    for size, grid in zip(sizes, grids):
        yield embeds[start:start + size].copy(), grid
        start += size


def encode_images_cached(urls):
    import numpy as np
    keys = [hashlib.sha256(u.encode("utf-8", "ignore")).hexdigest() for u in urls]
    results = {k: _VIS_EMB_CACHE[k] for k in keys if k in _VIS_EMB_CACHE}
    missing = {k: u for k, u in zip(keys, urls) if k not in results}

    def encode(enc):
        from vision_5060m import smart_resize

        def flush(batch):
            for key, result in zip(batch, _encode_vision_batch(enc, list(batch.values())), strict=True):
                if len(_VIS_EMB_CACHE) >= 64:
                    _VIS_EMB_CACHE.pop(next(iter(_VIS_EMB_CACHE)))
                results[key] = _VIS_EMB_CACHE[key] = result

        # Keep each batch within one full-resolution image's patch budget.
        batch, pixels = {}, 0
        for key, url in missing.items():
            img = load_pil_image(url)
            h, w = smart_resize(img.height, img.width)
            if batch and pixels + h * w > 1048576:
                flush(batch)
                batch, pixels = {}, 0
            batch[key] = img
            pixels += h * w
        if batch:
            flush(batch)

    if missing:
        if VISION is not None:
            encode(VISION)
        else:
            with ENGINE.lock:
                ENGINE.suspend_5060m(VISION_SWAP)
                try:
                    with contextlib.closing(VisionEncoder5060M(A.model_dir, VISION_LIB, mode=A.vision_mode)) as enc:
                        encode(enc)
                finally:
                    ENGINE.resume_5060m()
    return np.concatenate([results[k][0] for k in keys], axis=0), [results[k][1] for k in keys]


def extract_content_and_images(content, images_out):
    if content is None or isinstance(content, str):
        return content
    has_img = any(isinstance(c, dict) and c.get("type") in ("image_url", "input_image", "image") for c in content)
    if not has_img:
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") in ("text", "input_text"):
                parts.append(c.get("text", ""))
        return "".join(parts)
    out_parts = []
    for c in content:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t in ("text", "input_text"):
            out_parts.append({"type": "text", "text": c.get("text", "")})
        elif t in ("image_url", "input_image"):
            u = c.get("image_url")
            if isinstance(u, dict):
                u = u.get("url", "")
            if MODEL_ARCH in ("muse-glimmer", "nemochonk") and (not u or VISION is None):
                label = "Glimmer" if MODEL_ARCH == "muse-glimmer" else "Nano"
                raise ValueError(f"{label} requires an image URL and an enabled --mmproj")
            if u and (VISION is not None or (VISION_SWAP > 0 and VISION_LIB)):
                images_out.append(u)
                out_parts.append({"type": "image"})
    return out_parts


def norm_messages(msgs):
    out, images = [], []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if "content" in m:
            m["content"] = extract_content_and_images(m["content"], images)
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out, images


def effort_of(body):
    e = body.get("reasoning_effort")
    if isinstance(body.get("reasoning"), dict):
        e = body["reasoning"].get("effort", e)
    if MODEL_ARCH == "nemochonk":
        # The Nano preview template has no disabled mode. Use its lowest
        # supported effort for clients that request none/off.
        levels = {"off": "low", "none": "low", "minimal": "low", "low": "low",
                  "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
        return levels.get(e, levels.get(A.effort, "high"))
    if e is None:
        return A.effort
    return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh",
            "none": "off", "off": "off"}.get(e, A.effort)


def norm_stop(stop):
    """Validates an OpenAI `stop` field (None | str | list of <= 4 str) into a list of non-empty strings."""
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
        raise ValueError("stop must be a string or a list of strings")
    if len(stop) > MAX_STOP_SEQS:
        raise ValueError(f"stop accepts at most {MAX_STOP_SEQS} sequences")
    return [x for x in dict.fromkeys(stop) if x]


class StopMatcher:
    """Text-level OpenAI stop sequences for a stream of deltas.

    feed() returns the text that is safe to emit now: any tail that could still grow into a stop string is held back,
    so a stop string split across token boundaries never leaks. Once a stop string is seen, `hit` is set and all
    further input is discarded. flush() releases the held-back tail at end of generation."""

    def __init__(self, stops):
        self.stops = list(stops or [])
        self.held = ""
        self.hit = None

    def _holdback(self, s):
        """Length of the longest suffix of s that is a proper prefix of some stop string."""
        best = 0
        for st in self.stops:
            for k in range(min(len(st) - 1, len(s)), best, -1):
                if s.endswith(st[:k]):
                    best = k
                    break
        return best

    def feed(self, text):
        if self.hit is not None:
            return ""
        if not self.stops:
            return text
        s = self.held + text
        cut = -1
        for st in self.stops:
            i = s.find(st)
            if i >= 0 and (cut < 0 or i < cut):
                cut, self.hit = i, st
        if cut >= 0:
            self.held = ""
            return s[:cut]
        k = self._holdback(s)
        self.held = s[len(s) - k:] if k else ""
        return s[:len(s) - k]

    def flush(self):
        out, self.held = ("" if self.hit is not None else self.held), ""
        return out


_FN_RE = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


def _param_types(tools, name):
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
            return {k: (v.get("type") if isinstance(v, dict) else None) for k, v in props.items()}
    return {}


def _coerce_param(raw, typ):
    v = raw[1:] if raw.startswith("\n") else raw
    v = v[:-1] if v.endswith("\n") else v
    if typ == "string" or (isinstance(typ, list) and "string" in typ):
        return v
    try:
        return json.loads(v)
    except ValueError:
        return v


def _tool_names(tools):
    out = []
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            out.append(fn["name"])
    return out


def _fix_name(name, tools):
    """Maps a near-miss tool name onto the request's tools when that is unambiguous: the model sometimes writes
    `Bash`/`Write` (other agents' spelling) for `bash`/`write`, which the client then rejects as an unknown tool."""
    names = _tool_names(tools)
    if not isinstance(name, str) or not names or name in names:
        return name
    hits = list(dict.fromkeys(n for n in names if n.lower() == name.lower()))
    return hits[0] if len(hits) == 1 else name


_BARE_FN_RE = re.compile(r"^\s*=([A-Za-z_][\w.-]*)>(.*?)(?:</function>|$)", re.S)   # `<tool_call>=NAME>` (lost `<function`)


def parse_tool_block(inner, tools=None):
    """One `<tool_call>` body -> {"name", "arguments" (JSON string)} or None if unparseable.

    Accepts both Qwen tool-call dialects: the JSON one ({"name": ..., "arguments": {...}}) and the XML one
    (<function=NAME><parameter=P>value</parameter></function>), coercing XML values by the tool's JSON schema."""
    s = inner.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
            args = obj.get("arguments", obj.get("parameters", {}))
            return {"name": _fix_name(obj["name"], tools),
                    "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}
        return None
    # `=NAME>` first: a `<function=...>` inside its parameter values must not be taken for the call itself
    m = _BARE_FN_RE.match(s) if s.startswith("=") else _FN_RE.search(s)
    if not m or not m.group(1).strip():
        return None
    name = _fix_name(m.group(1).strip(), tools)
    types = _param_types(tools, name)
    args = {pm.group(1).strip(): _coerce_param(pm.group(2), types.get(pm.group(1).strip()))
            for pm in _PARAM_RE.finditer(m.group(2))}
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def split_tool_calls(text, tools=None):
    """Splits decoded assistant text into (content, [tool_call fn dicts]). Complete but malformed blocks stay in
    content verbatim so nothing the model wrote is silently lost."""
    calls, parts, pos = [], [], 0
    pat = re.compile(re.escape(TOOL_CALL_O) + r"(.*?)" + re.escape(TOOL_CALL_C), re.S)
    for m in pat.finditer(text):
        tc = parse_tool_block(m.group(1), tools)
        parts.append(text[pos:m.start()] if tc else text[pos:m.end()])
        if tc:
            calls.append(tc)
        pos = m.end()
    parts.append(text[pos:])
    content = "".join(parts)
    return (content.strip() if calls else content), calls


def openai_tool_call(index, fn):
    return {"index": index, "id": "call_" + uuid.uuid4().hex[:16], "type": "function",
            "function": {"name": fn["name"], "arguments": fn["arguments"]}}


class Stream:
    """Splits generated ids into reasoning / content / tool-call phases and yields deltas.

    feed() returns a list of (field, value): ("reasoning_content", str), ("content", str) or ("tool_call", dict) where
    the dict is an OpenAI tool call with its `index`. Content passes through the request's StopMatcher; once a stop
    string is hit `stopped` is set and the caller should end generation. Tool calls are emitted as soon as their
    closing tag is decoded."""

    def __init__(self, thinking, stop=None, tools=None, tok=None, think_c=None, tool_o=None, stops=None):
        self.tok = tok or TOK
        self.think_c = THINK_C if think_c is None else think_c
        self.tool_o = TOOL_O if tool_o is None else tool_o
        self.eos = set(STOPS if stops is None else stops)
        self.tools = tools
        self.phase = "think" if thinking else "content"
        self.buf, self.sent = [], ""
        self.tool_ids, self.tool_parsed = [], 0   # tool-phase ids; chars of their decoded text already consumed
        self.tool_calls = []
        self.matcher = StopMatcher(stop)
        self.counts = {"think": 0, "content": 0, "tool": 0}
        self.n_used = 0   # generated ids consumed before a stop string ended the reply

    @property
    def stopped(self):
        return self.matcher.hit is not None

    def _flush(self):
        s = self.tok.decode(self.buf)
        if s.endswith("\ufffd"):
            return None
        d, self.sent = s[len(self.sent):], s
        return d or None

    def _content(self, out, d):
        d = self.matcher.feed(d)
        if d:
            out.append(("content", d))

    def _tool_text(self, out, final=False):
        s = self.tok.decode(self.tool_ids)
        if s.endswith("\ufffd") and not final:
            return
        while True:
            j = s.find(TOOL_CALL_C, self.tool_parsed)
            if j < 0:
                break
            seg_end = j + len(TOOL_CALL_C)
            seg = s[self.tool_parsed:seg_end]
            i = seg.find(TOOL_CALL_O)
            lead, block = (seg[:i], seg[i:]) if i >= 0 else ("", TOOL_CALL_O + seg)
            tc = parse_tool_block(block[len(TOOL_CALL_O):-len(TOOL_CALL_C)], self.tools)
            if tc:
                if lead.strip():
                    out.append(("content", lead))
                tc = openai_tool_call(len(self.tool_calls), tc)
                self.tool_calls.append(tc)
                out.append(("tool_call", tc))
            else:
                out.append(("content", seg))
            self.tool_parsed = seg_end
        if final:
            rest = s[self.tool_parsed:]
            if rest.strip() and not self.tool_calls:
                out.append(("content", rest))   # unterminated call (length cut / malformed): surface it, don't drop it
            self.tool_parsed = len(s)

    def feed(self, ids):
        out = []
        for t in ids:
            if self.stopped:
                break
            self.n_used += 1
            if t in self.eos:
                continue
            if MODEL_ARCH == "nemochonk" and self.phase != "tool" and t == THINK_O:
                self.phase, self.buf, self.sent = "think", [], ""
                self.counts["think"] += 1
                continue
            if self.phase == "think" and t == self.think_c:
                self.phase, self.buf, self.sent = "content", [], ""
                self.counts["think"] += 1
                continue
            if self.phase != "tool" and t == self.tool_o and not (MODEL_ARCH == "nemochonk" and self.phase == "think"):
                self.phase = "tool"
                tail = self.matcher.flush()
                if tail:
                    out.append(("content", tail))
            self.counts[self.phase] += 1
            if self.phase == "tool":
                self.tool_ids.append(t)
                self._tool_text(out)
                continue
            self.buf.append(t)
            d = self._flush()
            if d:
                if self.phase == "think":
                    out.append(("reasoning_content", d))
                else:
                    self._content(out, d)
        return out

    def finish(self):
        """End of generation: releases held-back content and any unterminated tool text."""
        out = []
        if self.phase == "tool":
            self._tool_text(out, final=True)
        else:
            tail = self.matcher.flush()
            if tail:
                out.append(("content", tail))
        return out


def sse_chunk_bytes(rid, created, model, delta, finish=None, usage=None):
    """One chat.completion.chunk as an HTTP/1.1 chunked-transfer frame carrying an SSE `data:` event."""
    obj = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        obj["usage"] = usage
    return http_chunk(("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode())


def http_chunk(b):
    return b"%x\r\n%s\r\n" % (len(b), b)


SSE_DONE = http_chunk(b"data: [DONE]\n\n") + b"0\r\n\r\n"


def default_ctx(profile):
    return 262144 if profile in ("iq5", "q5-stream", "q5k-max", "desktop") else 65536


# Imports in the tokenizer's remote code that scoria never needs. tokenization_qwen4.py imports xgrammar inside
# init_xgrammar (grammar-constrained decoding, unused here), but transformers' static check demands every import, and
# xgrammar has no wheel for every Python (none for 3.15, Fedora 45's).
OPTIONAL_TOKENIZER_IMPORTS = ("xgrammar",)


def allow_optional_tokenizer_imports():
    try:
        from transformers import dynamic_module_utils as dmu
    except ImportError:
        return
    orig = dmu.get_imports
    if getattr(orig, "_scoria_optional", False):
        return

    def get_imports(filename):
        return [i for i in orig(filename) if i not in OPTIONAL_TOKENIZER_IMPORTS]
    get_imports._scoria_optional = True
    dmu.get_imports = get_imports


_ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
_ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


def _unesc_xml(s):
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'").replace("&amp;", "&")


def _parse_atem_calls(text, tools=None):
    out = []
    for im in _ATEM_INVOKE_RE.finditer(text):
        name = _fix_name(_unesc_xml(im.group(1).strip()), tools)
        types = _param_types(tools, name)
        args = {}
        for pm in _ATEM_PARAM_RE.finditer(im.group(2)):
            k = _unesc_xml(pm.group(1).strip())
            raw_v = _unesc_xml(pm.group(2))
            args[k] = _coerce_param(raw_v, types.get(k))
        out.append({"name": name, "arguments": json.dumps(args, ensure_ascii=False)})
    return out


class GlimmerStream:
    """Splits Muse Glimmer 1.5 assistant output into reasoning (`to=self`), content (`to=user`), and ATEM tool calls."""

    def __init__(self, stop=None, tools=None, tok=None, stops=None):
        self.tok = tok or TOK
        self.eos = set(STOPS if stops is None else stops)
        self.start_id = getattr(self.tok, "start_id", -1)
        self.msg_id = getattr(self.tok, "message_id", -1)
        self.eom_id = getattr(self.tok, "eom_id", -1)
        self.tools = tools
        self.state = "header"   # "header" | "think" | "content" | "tool"
        self.hdr_ids = []
        self.buf, self.sent = [], ""
        self.recipient = None
        self.tool_buf = []
        self.tool_calls = []
        self.matcher = StopMatcher(stop)
        self.counts = {"think": 0, "content": 0, "tool": 0}
        self.n_used = 0

    @property
    def stopped(self):
        return self.matcher.hit is not None

    def _flush_buf(self):
        s = self.tok.decode(self.buf, skip_special_tokens=True)
        if s.endswith("\ufffd"):
            return None
        d, self.sent = s[len(self.sent):], s
        return d

    def _flush_tool(self):
        txt = self.tok.decode(self.tool_buf, skip_special_tokens=True)
        # Glimmer can put the function name in the header and only parameters in the body.
        if self.recipient in _tool_names(self.tools) and not _ATEM_INVOKE_RE.search(txt):
            if not txt.strip() or _ATEM_PARAM_RE.search(txt):
                txt = f'<atem:invoke name="{self.recipient}">{txt}</atem:invoke>'
        self.recipient = None
        self.tool_buf = []
        out = []
        for fn in _parse_atem_calls(txt, self.tools):
            tc = openai_tool_call(len(self.tool_calls), fn)
            self.tool_calls.append(tc)
            out.append(("tool_call", tc))
        return out

    def feed(self, tids):
        out = []
        for tid in tids:
            if self.stopped or tid in self.eos:
                if tid in self.eos and self.state == "tool":
                    out.extend(self._flush_tool())
                continue
            self.n_used += 1
            if tid == self.start_id or tid == self.eom_id:
                if self.state == "tool":
                    out.extend(self._flush_tool())
                self.state = "header"
                self.hdr_ids, self.buf, self.sent = [], [], ""
                continue
            if self.state == "header":
                if tid == self.msg_id:
                    hdr = self.tok.decode(self.hdr_ids, skip_special_tokens=True).lower()
                    if "to=self" in hdr:
                        self.state = "think"
                    elif "to=user" in hdr or "to=commentary" in hdr:
                        self.state = "content"
                    elif "to=" in hdr:
                        match = re.search(r"to=([\w.-]+)", hdr)
                        self.recipient = _fix_name(match.group(1), self.tools) if match else None
                        self.state = "tool"
                    else:
                        self.state = "content"
                    self.hdr_ids, self.buf, self.sent = [], [], ""
                else:
                    self.hdr_ids.append(tid)
                continue
            if self.state == "tool":
                self.counts["tool"] += 1
                self.tool_buf.append(tid)
                continue
            self.buf.append(tid)
            d = self._flush_buf()
            if not d:
                continue
            if self.state == "think":
                self.counts["think"] += 1
                out.append(("reasoning_content", d))
            else:
                self.counts["content"] += 1
                d = self.matcher.feed(d)
                if d:
                    out.append(("content", d))
        return out

    def finish(self):
        out = []
        if self.state == "tool":
            out.extend(self._flush_tool())
        tail = self.matcher.flush()
        if tail:
            out.append(("content", tail))
        return out


class NanoStream(Stream):
    """Buffer one Tekken call until the next call marker or end of generation."""

    def _tool_text(self, out, final=False):
        if not final and (len(self.tool_ids) < 2 or self.tool_ids[-1] != self.tool_o):
            return
        ids = self.tool_ids if final else self.tool_ids[:-1]
        self.tool_ids = [] if final else [self.tool_o]
        if not ids:
            return
        name, _, args = self.tok.decode(ids[1:]).partition("[ARGS]")
        name, args = name.strip(), args.strip()
        try:
            valid = isinstance(json.loads(args), dict)
        except (ValueError, RecursionError):
            valid = False
        if not valid or name not in _tool_names(self.tools):
            out.append(("content", self.tok.decode(ids)))
            return
        call = openai_tool_call(len(self.tool_calls), {"name": name, "arguments": args})
        self.tool_calls.append(call)
        out.append(("tool_call", call))


def make_stream(thinking, stop=None, tools=None):
    if MODEL_ARCH == "nemochonk":
        return NanoStream(thinking, stop=stop, tools=tools, tool_o=TOOL_O if tools else -1)
    if MODEL_ARCH == "muse-glimmer":
        return GlimmerStream(stop=stop, tools=tools)
    return Stream(thinking, stop=stop, tools=tools)


def _init_qwen_vision(pack, args):
    global VisionEncoder5060M, VisionEncoderCPU, compute_mrope_3d
    if not args.vision:
        return None, "", 0
    vswap = args.vision_swap if args.vision_device == "cuda" else 0
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        from vision_5060m import VisionEncoder5060M, VisionEncoderCPU, compute_mrope_3d
    except ImportError as e:
        print(f"vision disabled (optional dependency missing: {e}; text serving works normally)",
              file=sys.stderr, flush=True)
        return None, "", 0
    if args.vision_device == "npu":
        from npu_vision import NPUVision
        return NPUVision("qwen", args.model_dir), "", 0
    if args.vision_device == "igpu":
        from igpu_vision import qwen_encoder
        lib = args.vision_lib or Path(args.engine_bin).with_name("libscoria_igpu_vision.so")
        if not Path(lib).is_file():
            raise ValueError("Build with -DSCORIA_VULKAN_VISION=ON for integrated GPU vision")
        return qwen_encoder(args.model_dir, pack, lib), str(lib), 0
    if args.vision_device == "cuda":
        vlib = args.vision_lib or os.path.join(os.path.dirname(os.path.abspath(args.engine_bin)), "libscoria_vision.so")
        if os.path.exists(vlib):
            if vswap <= 0:
                try:
                    return VisionEncoder5060M(args.model_dir, vlib, mode=args.vision_mode), vlib, vswap
                except Exception as e:
                    print(f"5060M vision encoder unavailable ({e}); falling back to CPU vision", file=sys.stderr, flush=True)
                    return VisionEncoderCPU(args.model_dir, pack), vlib, vswap
            print(f"5060M vision dynamic-swap enabled (suspend {vswap} layers on image)", flush=True)
            return None, vlib, vswap
        print(f"{vlib} not found; falling back to CPU vision encoder", file=sys.stderr, flush=True)
        return VisionEncoderCPU(args.model_dir, pack), "", vswap
    enc = VisionEncoderCPU(args.model_dir, pack)
    print("CPU vision encoder enabled (lazy-loads on first image; pass --vision-device cuda for 5060M)", flush=True)
    return enc, "", vswap


def _find_nano_mmproj(pack, explicit_mmproj):
    from pathlib import Path
    if explicit_mmproj:
        return Path(explicit_mmproj)
    p = Path(pack)
    matches = sorted(p.parent.glob("mmproj*.gguf"))
    if not matches and p.parent.parent != p.parent:
        matches = sorted(p.parent.parent.glob("mmproj*.gguf"))
    if len(matches) > 1:
        raise ValueError("multiple Nano projectors found, select one with --mmproj")
    return matches[0] if matches else None


def _load_runtime_state(pack, target_arch, args):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    if target_arch == "nemochonk":
        from pathlib import Path
        from gguf_tokenizer import GgufTokenizer
        tok = GgufTokenizer(pack)
        vis = None
        if args.vision:
            projector = _find_nano_mmproj(pack, args.mmproj)
            if projector:
                if args.vision_device == "xtx":
                    raise ValueError("Nano vision supports --vision-device cpu, npu (OpenVINO), igpu, 5060m, or cuda (not xtx)")
                if args.vision_lib:
                    lib = Path(args.vision_lib)
                elif args.vision_device == "npu":
                    lib = Path(args.engine_bin).with_name("libscoria_npu_preproc.so")
                    if not lib.is_file():
                        raise ValueError("Build the scoria_npu_preproc target for NPU vision")
                elif args.vision_device == "igpu":
                    lib = Path(args.engine_bin).with_name("libscoria_nano_vision_igpu.so")
                    if not lib.exists():
                        raise ValueError("Build with -DSCORIA_VULKAN_VISION=ON for integrated GPU vision")
                elif args.vision_device in ("5060m", "cuda"):
                    lib = Path(args.engine_bin).with_name("libscoria_nano_vision_5060m.so")
                else:
                    lib = Path(args.engine_bin).with_name("libscoria_nano_vision_cpu.so")
                if not lib.exists() and not args.mmproj and not args.vision_lib:
                    print(f"Nano vision disabled (missing {lib}; text serving works normally)",
                          file=sys.stderr, flush=True)
                else:
                    from nano_vision import NanoVision
                    vis = NanoVision(lib, pack, projector, args.vision_device, tok)
                    print(f"Nano vision enabled on {args.vision_device} via {lib.name} ({projector})", flush=True)
        return {
            "arch": "nemochonk", "tok": tok, "q": None, "gen": dict(tok.default_gen),
            "stops": [tok.eos_id, tok.eot_id], "think_o": 34, "think_c": 35, "tool_o": tok._vocab["[TOOL_CALLS]"],
            "think_budget_ids": [], "tool_call_o": "<tool_call>", "tool_call_c": "</tool_call>",
            "model_id": DEFAULT_MODEL_IDS["nemochonk"] if args.model_id in _AUTO_MODEL_IDS else args.model_id,
            "vision": vis, "vision_lib": "", "vision_swap": 0,
        }
    if target_arch == "muse-glimmer":
        from gguf_tokenizer import GgufTokenizer
        tok = GgufTokenizer(pack)
        vis = None
        if args.vision:
            from pathlib import Path
            matches = list(Path(pack).parent.glob("mmproj-Muse-Glimmer*.gguf"))
            if not args.mmproj and len(matches) > 1:
                raise ValueError("multiple Glimmer projectors found, select one with --mmproj")
            projector = args.mmproj or (matches[0] if matches else None)
            if projector:
                if args.vision_device == "cuda":
                    raise ValueError("use --vision-device 5060m for Glimmer GPU offload")
                if args.vision_lib:
                    lib = Path(args.vision_lib)
                elif args.vision_device == "npu":
                    lib = Path(args.engine_bin).with_name("libscoria_npu_preproc.so")
                    if not lib.is_file():
                        raise ValueError("Build the scoria_npu_preproc target for NPU vision")
                elif args.vision_device == "igpu":
                    lib = Path(args.engine_bin).with_name("libscoria_glimmer_vision_igpu.so")
                    if not lib.exists():
                        raise ValueError("Build with -DSCORIA_VULKAN_VISION=ON for integrated GPU vision")
                elif args.vision_device == "5060m":
                    cuda_lib = Path(args.engine_bin).with_name("libscoria_glimmer_vision_5060m.so")
                    lib = cuda_lib if cuda_lib.exists() else Path(args.engine_bin).with_name("libscoria_glimmer_vision.so")
                else:
                    lib = Path(args.engine_bin).with_name("libscoria_glimmer_vision.so")
                if not lib.exists() and not args.mmproj and not args.vision_lib:
                    print(f"Glimmer vision disabled (missing {lib}; text serving works normally)",
                          file=sys.stderr, flush=True)
                else:
                    from glimmer_vision import GlimmerVision
                    vis = GlimmerVision(lib, pack, projector, args.vision_device, tok)
                    print(f"Glimmer vision enabled on {args.vision_device} via {lib.name} ({projector})", flush=True)
        return {
            "arch": "muse-glimmer", "tok": tok, "q": None, "gen": dict(tok.default_gen),
            "stops": [tok.eos_id, tok.eot_id], "think_o": -1, "think_c": -1, "tool_o": -1,
            "think_budget_ids": [], "tool_call_o": "<tool_call>", "tool_call_c": "</tool_call>",
            "model_id": DEFAULT_MODEL_IDS["muse-glimmer"] if args.model_id in _AUTO_MODEL_IDS else args.model_id,
            "vision": vis, "vision_lib": "", "vision_swap": 0,
        }
    if args.vision_device in ("5060m", "xtx") or args.mmproj:
        raise ValueError("--mmproj and --vision-device 5060m/xtx require Glimmer")
    from transformers import AutoTokenizer
    allow_optional_tokenizer_imports()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if args.model_dir not in sys.path:
        sys.path.insert(0, args.model_dir)
    import encoding_qwen4 as q_mod
    gen = json.load(open(os.path.join(args.model_dir, "generation_config.json")))
    think_o = tok.tokenize_segment(q_mod.THINK_O, allow_special=True)[0]
    think_c = tok.tokenize_segment(q_mod.THINK_C, allow_special=True)[0]
    think_budget_ids = tok.tokenize_segment(THINK_BUDGET_NOTE) + [think_c]
    tool_o = tok.tokenize_segment(q_mod.TOOL_CALL_O, allow_special=True)[0]
    vis, vlib, vswap = _init_qwen_vision(pack, args)
    return {
        "arch": "qwen4exp", "tok": tok, "q": q_mod, "gen": gen, "stops": [IM_END, EOT],
        "think_o": think_o, "think_c": think_c, "tool_o": tool_o,
        "think_budget_ids": think_budget_ids,
        "tool_call_o": getattr(q_mod, "TOOL_CALL_O", "<tool_call>"),
        "tool_call_c": getattr(q_mod, "TOOL_CALL_C", "</tool_call>"),
        "model_id": DEFAULT_MODEL_IDS["qwen4exp"] if args.model_id in _AUTO_MODEL_IDS else args.model_id,
        "vision": vis, "vision_lib": vlib, "vision_swap": vswap,
    }


def _apply_runtime_state(rt):
    global TOK, Q, GEN, THINK_O, THINK_C, TOOL_O, TOOL_CALL_O, TOOL_CALL_C, THINK_BUDGET_IDS
    global MODEL_ARCH, STOPS, VISION, VISION_LIB, VISION_SWAP, _VIS_CPU_FALLBACK
    _VIS_CPU_FALLBACK = None
    MODEL_ARCH = rt["arch"]
    TOK = rt["tok"]
    Q = rt["q"]
    GEN = rt["gen"]
    STOPS = rt["stops"]
    THINK_O = rt["think_o"]
    THINK_C = rt["think_c"]
    TOOL_O = rt["tool_o"]
    THINK_BUDGET_IDS = rt["think_budget_ids"]
    TOOL_CALL_O = rt["tool_call_o"]
    TOOL_CALL_C = rt["tool_call_c"]
    A.model_id = rt["model_id"]
    old_vis = VISION
    VISION = rt["vision"]
    VISION_LIB = rt["vision_lib"]
    VISION_SWAP = rt["vision_swap"]
    if old_vis is not None and old_vis is not VISION and hasattr(old_vis, "close"):
        old_vis.close()


def init(argv=None):
    """Parse args, load the tokenizer / chat encoder and start the engine (and optional vision encoder)."""
    global A, ENGINE
    ap = build_parser()
    A = ap.parse_args(argv)
    if not A.pack and not A.no_model:
        ap.error("the following arguments are required: pack (or pass --no-model or --setup)")
    if A.ctx is None:
        A.ctx = default_ctx(A.profile)
    A.think_budget = max(0, A.think_budget)   # negative = disabled, same as 0
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    if not A.pack:
        _apply_runtime_state({
            "arch": "qwen4exp", "tok": None, "q": None, "gen": {}, "stops": [IM_END, EOT],
            "think_o": None, "think_c": None, "tool_o": None, "think_budget_ids": [],
            "tool_call_o": "<tool_call>", "tool_call_c": "</tool_call>",
            "model_id": A.model_id, "vision": None, "vision_lib": "", "vision_swap": 0,
        })
        ENGINE = Engine()
        return
    arch = _model_arch(A.pack)
    if A.nano_lookup and arch != "nemochonk":
        raise ValueError("--nano-lookup requires Nano")
    if arch == "nemochonk":
        if (A.dflash and A.nano_lookup) or A.mtp or A.profile or A.kv:
            raise ValueError("NemoChonk requires the default engine settings (with optional --mmproj / --vision-device)")
        if A.ctx > 524288:
            raise ValueError("Nano supports up to 524288 tokens")
        _apply_runtime_state(_load_runtime_state(A.pack, "nemochonk", A))
        ENGINE = Engine()
        return
    if arch == "muse-glimmer":
        _apply_runtime_state(_load_runtime_state(A.pack, "muse-glimmer", A))
        ENGINE = Engine()
        return
    _apply_runtime_state(_load_runtime_state(A.pack, "qwen4exp", A))
    ENGINE = Engine()


def log(rec):
    light = _light_log_record(rec)
    with RECENT_LOGS_LOCK:
        RECENT_LOGS.append(light)
    if A.log:
        os.makedirs(os.path.dirname(os.path.abspath(A.log)), exist_ok=True)
        with open(A.log, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _render_chat(body):
    msgs, images = norm_messages(body.get("messages", []))
    tools = [] if body.get("tool_choice") == "none" else body.get("tools") or []
    stop = norm_stop(body.get("stop"))
    effort = effort_of(body)
    if MODEL_ARCH == "nemochonk" and images and VISION is None:
        raise ValueError("Nano requires an enabled --mmproj for image inputs")
    prompt = TOK.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=True,
                                     return_dict=True, reasoning_effort=effort, preserve_thinking=True)["input_ids"]
    if prompt and isinstance(prompt[0], list):
        prompt = prompt[0]
    return msgs, images, tools, stop, effort, prompt


class NanoPrefillQueue:
    """Group concurrent requests in FIFO order. Each handler owns its own socket."""
    def __init__(self):
        self.cv = threading.Condition()
        self.pending = deque()

    def plan(self, group):
        prompts = []
        for item in group:
            item["tokenizer"] = TOK
            try:
                item["rendered"] = _render_chat(item["body"])
                prompts.append(item["rendered"][-1])
            except Exception:
                # The owning HTTP handler returns the normal validation error.
                return
        if any(len(item["rendered"]) >= 2 and item["rendered"][1] for item in group):
            return
        limit = min(map(len, prompts)) - 1
        shared = 0
        while shared < limit and all(p[shared] == prompts[0][shared] for p in prompts[1:]):
            shared += 1
        if shared >= 16:
            for item in group[:-1]:
                item["prefix"] = shared

    @contextlib.contextmanager
    def turn(self, body):
        item = {"body": body}
        with self.cv:
            self.pending.append(item)
            self.cv.notify_all()
        try:
            with self.cv:
                self.cv.wait_for(lambda: self.pending[0] is item)
                if "tokenizer" not in item:
                    self.cv.wait_for(lambda: len(self.pending) >= 8, timeout=0.005)
                    group = list(islice(self.pending, 8))
                else:
                    group = []
            with REQUEST_LOCK:
                if MODEL_ARCH == "nemochonk" and len(group) > 1:
                    self.plan(group)
                yield item if item.get("tokenizer") is TOK else {}
        finally:
            with self.cv:
                self.pending.popleft()
                self.cv.notify_all()


NANO_QUEUE = NanoPrefillQueue()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _client_gone(self, rid=None):
        self.close_connection = True
        print(f"client disconnected{' during ' + rid if rid else ''}", file=sys.stderr, flush=True)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except CLIENT_GONE:
            self._client_gone()

    def do_GET(self):
        if self.path == "/api/scoria/instance" and A.no_model:
            return self._json(200, {"service": "scoria-loader", "host": A.host})
        if self.path == "/v1/scoria/loader":
            return self._json(200, ENGINE.loader())
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            if A.pack is None:
                return self._json(200, {"object": "list", "data": []})
            has_vis = bool(VISION is not None or (VISION_SWAP > 0 and VISION_LIB))
            return self._json(200, {"object": "list", "data": [{
                "id": A.model_id, "object": "model", "owned_by": "scoria",
                "capabilities": {"vision": has_vis, "reasoning": True, "tools": True},
            }]})
        if self.path.startswith("/health"):
            return self._json(200, ENGINE.status())
        if self.path.rstrip("/") == "/logs":
            with RECENT_LOGS_LOCK:
                recs = list(RECENT_LOGS)
            return self._json(200, {
                "log": os.path.abspath(os.path.expanduser(A.log)) if A.log else "",
                "started": STARTED,
                "records": recs,
            })
        if self.path.rstrip("/") == "/cache":
            return self._json(200, ENGINE.cache_stats())
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/v1/scoria/loader":
            if self.headers.get("X-Scoria-Loader") != "1":
                self.close_connection = True
                return self._json(403, {"error": {"message": "Missing loader header"}})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4096:
                    self.close_connection = True
                    raise ValueError("Invalid configuration size")
                body = json.loads(self.rfile.read(size))
                if not REQUEST_LOCK.acquire(blocking=False):
                    return self._json(409, {"error": {"message": "Server busy. Try again when idle."}})
                try:
                    result = ENGINE.configure(body)
                finally:
                    REQUEST_LOCK.release()
                return self._json(200, result)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            except Exception as e:
                return self._json(500, {"error": {"message": str(e)}})
        path = self.path.rstrip("/")
        if path == "/unload":
            unloaded = ENGINE.unload("http")
            return self._json(200, {"unloaded": unloaded, **ENGINE.status()})
        if path == "/load":
            if A.pack is None:
                return self._json(400, {"error": {"message": "No model selected; use the WebUI model loader"}})
            try:
                load_s = ENGINE.ensure_loaded()
                return self._json(200, {"load_s": load_s, **ENGINE.status()})
            except Exception as e:
                return self._json(500, {"error": {"message": str(e)}})
        if not path.endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        if A.pack is None:
            return self._json(503, {"error": {"message": "No model loaded. Open the WebUI to select and load a model."}})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except ValueError as e:
            return self._json(400, {"error": {"message": f"bad request body: {e}"}})
        if not isinstance(body, dict):
            return self._json(400, {"error": {"message": "bad request body: expected JSON object"}})
        if MODEL_ARCH == "nemochonk":
            with NANO_QUEUE.turn(body) as plan:
                return self._chat(body, plan)
        with REQUEST_LOCK:
            return self._chat(body)

    def _chat(self, body, plan=None):
        shm_path = None
        vision_arg = None
        vision_ms = 0.0
        try:
            try:
                rendered = (plan or {}).get("rendered") or _render_chat(body)
                msgs, images, tools, stop, effort, prompt = rendered
                if images and MODEL_ARCH in ("muse-glimmer", "nemochonk"):
                    if VISION is None:
                        raise ValueError("vision is disabled on this server")
                    ENGINE.set_phase("vision", {"images": len(images), "done": 0})
                    tv0 = time.time()
                    try:
                        if hasattr(VISION, "prepare_urls"):
                            prompt, vision_arg = VISION.prepare_urls(
                                prompt, images, load_pil_image, ENGINE.ctx,
                                on_progress=lambda done, total: ENGINE.set_phase(
                                    "vision", {"images": total, "done": done}))
                        else:
                            prompt, vision_arg = VISION.prepare(prompt, (load_pil_image(u) for u in images), ENGINE.ctx)
                    finally:
                        ENGINE.last_used = time.monotonic()
                        if ENGINE.phase == "vision":
                            ENGINE.set_phase("idle" if ENGINE.is_loaded() else "unloaded")
                    shm_path = vision_arg[0]
                    vision_ms = (time.time() - tv0) * 1000.0
                elif images and (VISION is not None or (VISION_SWAP > 0 and VISION_LIB)):
                    ENGINE.set_phase("vision", {"images": len(images)})
                    tv0 = time.time()
                    try:
                        embeds, grids = encode_images_cached(images)
                    finally:
                        if ENGINE.phase == "vision":
                            ENGINE.set_phase("idle" if ENGINE.is_loaded() else "unloaded")
                    vision_ms = (time.time() - tv0) * 1000.0
                    # Expand each 248056 placeholder to (t * gh * gw) // 4 tokens
                    expanded = []
                    gi = 0
                    for tid in prompt:
                        if tid == 248056 and gi < len(grids):
                            t, gh, gw = grids[gi]
                            expanded.extend([248056] * ((t * gh * gw) // 4))
                            gi += 1
                        else:
                            expanded.append(tid)
                    prompt = expanded
                    pos3, rope_delta = compute_mrope_3d(prompt, grids)
                    shm_path = f"/dev/shm/scoria_vis_{os.getpid()}_{uuid.uuid4().hex[:12]}.bin"
                    with open(shm_path, "wb") as f:
                        f.write(struct.pack("<ii", embeds.shape[0], len(prompt)))
                        f.write(embeds.tobytes())
                        f.write(pos3.tobytes())
                    vision_arg = (shm_path, rope_delta)
                prefix_hints = [plan["prefix"]] if plan and plan.get("prefix") else []
                sys_msgs = []
                for m in msgs:
                    if m.get("role") == "system":
                        sys_msgs.append(m)
                    else:
                        break
                if MODEL_ARCH != "nemochonk" and (sys_msgs or tools) and len(sys_msgs) < len(msgs):
                    try:
                        sys_ids = TOK.apply_chat_template(sys_msgs, tools=tools, add_generation_prompt=False, tokenize=True,
                                                          return_dict=True, reasoning_effort=effort, preserve_thinking=True)["input_ids"]
                        if sys_ids and isinstance(sys_ids[0], list):
                            sys_ids = sys_ids[0]
                        k = 0
                        lim = min(len(sys_ids), len(prompt) - 1)
                        while k < lim and sys_ids[k] == prompt[k]:
                            k += 1
                        if k >= 128:
                            prefix_hints.append(k)
                    except Exception:
                        pass
            except Exception as e:
                return self._json(400, {"error": {"message": f"render failed: {e}"}})
            thinking = bool(prompt) and prompt[-1] == THINK_O
            try:
                if MODEL_ARCH == "nemochonk" and len(prompt) >= ENGINE.ctx:
                    raise ValueError(f"Nano prompt has {len(prompt)} tokens, context is {ENGINE.ctx}. Leave room for output.")
                raw_max = body.get("max_completion_tokens")
                if raw_max is None:
                    raw_max = body.get("max_tokens")
                max_new = 32768 if raw_max is None else int(raw_max)
                max_new = max(1, min(max_new, ENGINE.ctx - len(prompt) - (0 if MODEL_ARCH == "nemochonk" else 1)))
                temp = body.get("temperature", GEN.get("temperature", 1.0))
                temp = 0.0 if temp is None else float(temp)
                raw_top_p = body.get("top_p", GEN.get("top_p", 1.0))
                top_p = 1.0 if raw_top_p is None else float(raw_top_p)
                raw_top_k = body.get("top_k", GEN.get("top_k", 0))
                top_k = 0 if raw_top_k is None else int(raw_top_k)
                raw_seed = body.get("seed")
                seed = (time.time_ns() & 0xffffffff) if raw_seed is None else int(raw_seed)
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": {"message": f"invalid sampling parameter: {e}"}})
            stream = bool(body.get("stream"))
            rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            with ENGINE.lock:
                self._run(prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints,
                          vision_arg, vision_ms, stop=stop, tools=tools)
        finally:
            if shm_path is not None:
                with contextlib.suppress(OSError):
                    os.unlink(shm_path)

    @contextlib.contextmanager
    def _keepalive(self, enabled, interval=15.0):
        """Keep streaming clients connected during long prefill and buffered tool calls."""
        if not enabled:
            yield
            return
        stop = threading.Event()
        self._write_lock = threading.Lock()
        self._last_send = time.monotonic()

        def ping():
            while not stop.wait(interval):
                with self._write_lock:
                    if time.monotonic() - self._last_send < interval:
                        continue
                    try:
                        self.wfile.write(http_chunk(b": keepalive\n\n"))
                        self.wfile.flush()
                    except OSError:
                        self.close_connection = True
                        return

        thread = threading.Thread(target=ping, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            self._write_lock = None

    def _chunk(self, rid, created, delta, finish=None, usage=None):
        with getattr(self, "_write_lock", None) or contextlib.nullcontext():
            self.wfile.write(sse_chunk_bytes(rid, created, A.model_id, delta, finish, usage))
            self.wfile.flush()
            self._last_send = time.monotonic()

    def _run(self, prompt, thinking, max_new, temp, top_p, top_k, seed, stream, rid, created, body, prefix_hints=(),
             vision_arg=None, vision_ms=0.0, stop=None, tools=None):
        st = make_stream(thinking, stop=stop, tools=tools)
        gen, info, done = [], {}, {}
        t0 = time.time()
        text = {"reasoning_content": "", "content": ""}
        tool_calls = []

        def emit(items):
            for field, d in items:
                if field == "tool_call":
                    tool_calls.append(d)
                    if stream:
                        self._chunk(rid, created, {"tool_calls": [d]})
                    continue
                text[field] += d
                if stream:
                    self._chunk(rid, created, {field: d})

        try:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self._chunk(rid, created, {"role": "assistant", "content": ""})
            # closing() ends the generation inside ENGINE.lock even when we leave early (stop string, client gone),
            # so the engine drains its tail before the next request can talk to it.
            try:   # per request: "think_budget" in the body (0 = no limit), else --think-budget
                budget = int(body.get("think_budget", A.think_budget)) if thinking else 0
            except (TypeError, ValueError):
                budget = A.think_budget if thinking else 0
            budget = max(0, budget)   # negative (CLI or request) = disabled, not "over budget on the first token"
            if MODEL_ARCH != "qwen4exp":  # Qwen thought-budget injection uses Qwen-only control tokens
                budget = 0
            if vision_arg is not None:   # the engine consumes the image embeddings file: a resume could not resend it
                budget = 0
            ctx, left = prompt, max_new
            while True:
                over = False
                with self._keepalive(stream), contextlib.closing(
                        ENGINE.generate(ctx, left, temp, top_p, top_k, seed, prefix_hints, vision_arg)) as g:
                    for kind, val in g:
                        if kind == "R":
                            if info:   # a resumed pass: how much of prompt + gen the engine still had
                                done["resume_reused"], done["resume_prefill_ms"] = val["reused"], val["prefill_ms"]
                            else:
                                info = val
                        elif kind == "T":
                            gen += val
                            emit(st.feed(val))
                            if st.stopped:
                                break
                            if budget and st.phase == "think" and st.counts["think"] >= budget:
                                over = True   # cancel (closing() drains the engine) and close the think ourselves
                                break
                        else:
                            for k in ("n_gen", "decode_ms", "steps", "drafted", "accepted"):
                                if k in val:
                                    done[k] = done.get(k, 0) + val[k]
                            done["reason"] = val["reason"]
                if not over:
                    break
                dr = dict(getattr(ENGINE, "last_drained", None) or {})
                ENGINE.last_drained = None
                tail = dr.pop("toks", [])
                for k, v in dr.items():   # the cancelled pass's stats
                    done[k] = done.get(k, 0) + v
                if tail:   # decoded before the cancel landed: more reasoning, and the engine's KV already holds it,
                    gen += tail   # so prompt + gen matches its position exactly and only the note is prefilled
                    emit(st.feed(tail))
                if st.stopped or any(t in st.eos for t in tail):
                    done["reason"] = "stop"
                    break
                inject = THINK_BUDGET_IDS if st.phase == "think" else []   # the tail may have closed it already
                left = max_new - len(gen) - len(inject)
                if left < 1:
                    break
                emit(st.feed(inject))   # the note shows at the end of the reasoning; </think> switches to content
                gen += inject
                if inject:
                    done["think_capped"] = True
                budget = 0
                ctx, prefix_hints, vision_arg = prompt + gen, (), None   # the engine reuses prompt + gen from its KV
            emit(st.finish())
        except CLIENT_GONE:
            return self._client_gone(rid)
        except Exception as e:
            try:
                if stream:
                    self._chunk(rid, created, {"content": f"\n[scoria error: {e}]"}, finish="stop")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                return self._json(500, {"error": {"message": str(e)}})
            except CLIENT_GONE:
                return self._client_gone(rid)
        if not tool_calls and not st.stopped and Q is not None and st.tool_ids:
            # incremental parser found nothing it understands: defer to the checkpoint's own response parser
            try:
                parsed = Q.parse_assistant_response_ids(([THINK_O] if thinking else []) + gen, TOK)
                for tc in parsed.get("tool_calls") or []:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    emit([("tool_call", openai_tool_call(len(tool_calls), {
                        "name": _fix_name(fn.get("name"), st.tools), "arguments": args if isinstance(args, str) else json.dumps(args)}))])
            except CLIENT_GONE:
                return self._client_gone(rid)
            except Exception as e:
                print("parse:", e, file=sys.stderr)
        if tool_calls:
            finish = "tool_calls"
        elif st.stopped:
            finish = "stop"
        else:
            finish = "stop" if done.get("reason") == "stop" else "length"
        n_gen = st.n_used if st.stopped else len(gen)
        usage = {"prompt_tokens": len(prompt), "completion_tokens": n_gen, "total_tokens": len(prompt) + n_gen,
                 "prompt_tokens_details": {"cached_tokens": info.get("reused", 0)}}
        dec_s = max(done.get("decode_ms", 0), 1e-3) / 1000
        timings = {"prompt_n": info.get("prefilled", 0), "prompt_ms": info.get("prefill_ms", 0),
                   "vision_ms": round(vision_ms, 1),
                   "predicted_n": n_gen, "predicted_ms": done.get("decode_ms", 0),
                   "predicted_per_second": n_gen / dec_s, "steps": done.get("steps", 0)}
        log({"t": time.time(), "prompt": len(prompt), **info, **done, "tok_s": round(n_gen / dec_s, 1),
             "phases": st.counts, "tool_calls": len(tool_calls), "temp": temp, "top_p": top_p, "top_k": top_k,
             "effort": effort_of(body) if MODEL_ARCH == "nemochonk" else ("think" if thinking else "off"), "wall_s": round(time.time() - t0, 2),
             **({"stop_hit": True} if st.stopped else {}),
             **({"text": text, "ids": list(prompt), "gen": list(gen)} if os.environ.get("SCORIA_LOG_TEXT") else {})})
        try:
            if stream:
                self._chunk(rid, created, {}, finish=finish, usage=usage)
                self.wfile.write(SSE_DONE)
                self.wfile.flush()
            else:
                msg = {"role": "assistant", "content": text["content"] or None}
                if text["reasoning_content"]:
                    msg["reasoning_content"] = text["reasoning_content"]
                if tool_calls:
                    msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in tool_calls]
                self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": A.model_id,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                 "usage": usage, "timings": timings})
        except CLIENT_GONE:
            self._client_gone(rid)


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import update_check
    if "--update" in raw_argv:
        sys.exit(update_check.run_update())
    if "--setup" in raw_argv:
        setup_argv = [a for a in raw_argv if a != "--setup"]
        if update_check.prompt_update():
            print("Re-run the setup to continue with the updated code.", flush=True)
            return
        import setup as setup_wizard
        rc = setup_wizard.main(setup_argv)
        if rc:
            sys.exit(rc)
        return
    import pack_check
    hw = None if update_check.disabled() else pack_check.read_hardware()   # before the engine takes its VRAM
    init(argv)
    class _ServeHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = _ServeHTTPServer((A.host, A.port), H)

    def _shutdown(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    label = A.model_id if A.pack else "no model loaded"
    print(f"scoria serve on http://{A.host}:{A.port}/v1 ({label}, idle_unload={A.idle_unload}s)", flush=True)
    update_check.notify_async()
    if A.pack:
        pack_check.notify_async(A.pack, A.profile, hw)
    try:
        srv.serve_forever()
    finally:
        ENGINE.unload("shutdown")
        if VISION is not None and hasattr(VISION, "close"):
            VISION.close()


if __name__ == "__main__":
    main()
