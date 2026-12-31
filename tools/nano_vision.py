"""NemoChonk Nano (Mistral 5 Nano) image projection via CPU, CUDA, Vulkan or OpenVINO."""
from collections import OrderedDict
import ctypes as C
import glob
import hashlib
import os
import tempfile
import threading
import weakref


def expand(prompt, lengths, img_tok, img_end_tok):
    if prompt.count(img_tok) != len(lengths):
        raise ValueError("Nano image placeholders do not match attached images")
    result = []
    offset = 0
    sizes = iter(lengths)
    for token in prompt:
        if token != img_tok:
            result.append(token)
            continue
        n = next(sizes)
        result.extend(range(-1 - offset, -1 - offset - n, -1))
        result.append(img_end_tok)
        offset += n
    return result


def _projector_tag(projector):
    try:
        real = os.path.realpath(os.fspath(projector))
        st = os.stat(real)
        raw = f"{real}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8", "replace")
    except OSError:
        raw = os.fsencode(projector)
    return hashlib.sha256(raw).hexdigest()[:12]


class NanoVision:
    def __init__(self, library, target, projector, device, tokenizer):
        vocab = getattr(tokenizer, "_vocab", {}) or {}
        img_tok = vocab.get("[IMG]")
        img_end_tok = vocab.get("[IMG_END]")
        if img_tok is None:
            enc = tokenizer.encode("[IMG]", add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError("missing Nano [IMG] token")
            img_tok = enc[0]
        if img_end_tok is None:
            enc = tokenizer.encode("[IMG_END]", add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError("missing Nano [IMG_END] token")
            img_end_tok = enc[0]
        self.img_tok = int(img_tok)
        self.img_end_tok = int(img_end_tok)

        self.npu = None
        if device == "npu":
            from npu_vision import NPUVision
            self.npu = NPUVision("nano", projector, library)
            self.width = self.npu.width
            self.ctx = self._trim = None
        else:
            self.lib = lib = C.CDLL(os.fspath(library))
            lib.nano_vision_error.restype = C.c_char_p
            lib.nano_vision_free.argtypes = [C.c_void_p]
            lib.nano_vision_free.restype = None
            lib.nano_vision_init.argtypes = [C.c_char_p, C.c_char_p, C.c_bool, C.POINTER(C.c_int)]
            lib.nano_vision_init.restype = C.c_void_p
            lib.nano_vision_encode.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int)]
            lib.nano_vision_encode.restype = C.POINTER(C.c_float)
            self._trim = getattr(lib, "nano_vision_trim_scratch", None)
            if self._trim is not None:
                self._trim.argtypes = [C.c_void_p]
                self._trim.restype = None

            use_gpu = device in ("5060m", "cuda")
            width = C.c_int()
            self.ctx = lib.nano_vision_init(os.fsencode(target), os.fsencode(projector), use_gpu, C.byref(width))
            if not self.ctx:
                err = lib.nano_vision_error()
                raise RuntimeError(err.decode("utf-8", "replace") if err else "nano_vision_init failed")
            self._finalizer = weakref.finalize(self, lib.nano_vision_free, self.ctx)
            self.width = width.value
        self.device = device
        self.lock = threading.RLock()
        self.cache = OrderedDict()
        self.hash_cache = {}
        self.url_cache = {}
        self.disk_index = {}
        self.ram_cache_bytes = max(0, int(os.environ.get("SCORIA_VISION_CACHE_MB", "4096"))) * 1024**2
        self.disk_cache_bytes = max(0, int(os.environ.get("SCORIA_VISION_DISK_CACHE_MB", "16384"))) * 1024**2
        self.disk_cache_dir = os.path.join(tempfile.gettempdir(), "scoria-nano-vision-cache")
        mode_tag = f"_{device}" if device else ""
        self.proj_tag = _projector_tag(projector) + mode_tag

    def close(self):
        lock = getattr(self, "lock", None)

        def _free():
            if getattr(self, "npu", None):
                self.npu.close()
                return
            fin = getattr(self, "_finalizer", None)
            if fin is not None:
                fin.detach()
                self._finalizer = None
            ctx = getattr(self, "ctx", None)
            if ctx:
                self.ctx = None
                self.lib.nano_vision_free(ctx)

        if lock is not None:
            with lock:
                _free()
        else:
            _free()

    def trim_scratch(self):
        trim = getattr(self, "_trim", None)
        if trim is None:
            return
        with self.lock:
            if self.ctx:
                trim(self.ctx)

    def _key_hex(self, key):
        w, h, digest = key
        return f"{w}x{h}_{digest.hex()[:24]}"

    def _store_ram_locked(self, key, rows, row_hash):
        self.cache[key] = rows
        self.cache.move_to_end(key)
        self.hash_cache[key] = row_hash
        total = sum(a.nbytes for a in self.cache.values())
        while total > self.ram_cache_bytes and self.cache:
            evicted_key, evicted = self.cache.popitem(last=False)
            total -= evicted.nbytes
            self.hash_cache.pop(evicted_key, None)

    def _load_disk_locked(self, key):
        if self.disk_cache_bytes <= 0 or not self.disk_cache_dir:
            return None
        import numpy as np
        info = self.disk_index.get(key)
        candidates = [info[0]] if info is not None else []
        if not candidates:
            pat = os.path.join(self.disk_cache_dir, f"{self.proj_tag}_{self._key_hex(key)}_*.f32")
            candidates = sorted(glob.glob(pat))
        for path in candidates:
            base = os.path.basename(path)
            if not base.endswith(".f32"):
                continue
            parts = base[:-4].rsplit("_", 2)
            if len(parts) != 3 or "x" not in parts[1]:
                continue
            try:
                n_rows_s, width_s = parts[1].split("x", 1)
                n_rows, width = int(n_rows_s), int(width_s)
                row_hash = parts[2]
                if n_rows <= 0 or width != self.width:
                    continue
                expected = n_rows * width * 4
                if os.path.getsize(path) != expected:
                    continue
                rows = np.fromfile(path, dtype=np.float32).reshape(n_rows, width)
                if not np.isfinite(rows).all():
                    continue
                try:
                    os.utime(path, None)
                except OSError:
                    pass
                self.disk_index[key] = (path, n_rows, row_hash)
                self._store_ram_locked(key, rows, row_hash)
                return rows, row_hash
            except OSError:
                self.disk_index.pop(key, None)
                continue
        return None

    def _save_disk_locked(self, key, rows, row_hash):
        if self.disk_cache_bytes <= 0 or not self.disk_cache_dir:
            return
        try:
            os.makedirs(self.disk_cache_dir, exist_ok=True)
            name = f"{self.proj_tag}_{self._key_hex(key)}_{len(rows)}x{self.width}_{row_hash}.f32"
            final = os.path.join(self.disk_cache_dir, name)
            if not os.path.exists(final):
                fd, tmp = tempfile.mkstemp(dir=self.disk_cache_dir, prefix=".tmp_", suffix=".f32")
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(rows.tobytes())
                    os.replace(tmp, final)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
            self.disk_index[key] = (final, len(rows), row_hash)
            entries = []
            total = 0
            for p in glob.glob(os.path.join(self.disk_cache_dir, "*.f32")):
                try:
                    st = os.stat(p)
                    entries.append((st.st_mtime, st.st_size, p))
                    total += st.st_size
                except OSError:
                    continue
            if total > self.disk_cache_bytes:
                entries.sort()
                removed = set()
                for _, sz, p in entries:
                    if total <= self.disk_cache_bytes:
                        break
                    if p == final:
                        continue
                    try:
                        os.unlink(p)
                        total -= sz
                        removed.add(p)
                    except OSError:
                        continue
                if removed:
                    for k, (kp, _, _) in list(self.disk_index.items()):
                        if kp in removed:
                            self.disk_index.pop(k, None)
        except OSError:
            pass

    def _encode_rgb_locked(self, key, w, h, rgb):
        import numpy as np
        if key in self.cache:
            self.cache.move_to_end(key)
            rows = self.cache[key]
            row_hash = self.hash_cache.get(key)
            if row_hash is None:
                row_hash = hashlib.sha256(rows).hexdigest()
                self.hash_cache[key] = row_hash
            return rows, row_hash
        hit = self._load_disk_locked(key)
        if hit is not None:
            return hit
        if getattr(self, "npu", None):
            rows = self.npu.encode(rgb)
        else:
            n = C.c_int()
            ptr = self.lib.nano_vision_encode(self.ctx, w, h, rgb.ctypes.data, C.byref(n))
            if not ptr:
                err = self.lib.nano_vision_error()
                raise RuntimeError(err.decode("utf-8", "replace") if err else "nano_vision_encode failed")
            rows = np.ctypeslib.as_array(ptr, shape=(n.value, self.width)).copy()
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite Nano vision embeddings")
        row_hash = hashlib.sha256(rows).hexdigest()
        self._save_disk_locked(key, rows, row_hash)
        self._store_ram_locked(key, rows, row_hash)
        return rows, row_hash

    def encode_with_hash(self, image):
        import numpy as np
        rgb = np.ascontiguousarray(image.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        key = (w, h, hashlib.sha256(rgb).digest())
        with self.lock:
            rows, row_hash = self._encode_rgb_locked(key, w, h, rgb)
            return key, rows, row_hash

    def encode(self, image):
        return self.encode_with_hash(image)[1]

    def encode_url(self, url, loader):
        url_key = hashlib.sha256(url.encode("utf-8", "ignore")).hexdigest()
        with self.lock:
            key = self.url_cache.get(url_key)
            if key is not None:
                if key in self.cache:
                    self.cache.move_to_end(key)
                    rows = self.cache[key]
                    row_hash = self.hash_cache.get(key)
                    if row_hash is None:
                        row_hash = hashlib.sha256(rows).hexdigest()
                        self.hash_cache[key] = row_hash
                    return rows, row_hash
                hit = self._load_disk_locked(key)
                if hit is not None:
                    return hit
        img = loader(url)
        key, rows, row_hash = self.encode_with_hash(img)
        with self.lock:
            self.url_cache[url_key] = key
        return rows, row_hash

    def prepare_urls(self, prompt, urls, loader, ctx, on_progress=None):
        urls = list(urls)
        total = len(urls)
        if on_progress is not None:
            on_progress(0, total)
        parts = []
        sizes = []
        f = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="scoria_nano_", delete=False)
        try:
            with f:
                for i, url in enumerate(urls):
                    rows, row_hash = self.encode_url(url, loader)
                    sizes.append(len(rows))
                    if len(prompt) + sum(sizes) >= ctx:
                        raise ValueError("images exceed the context window")
                    parts.append(f"{len(rows)}:{row_hash}")
                    f.write(rows)
                    if on_progress is not None:
                        on_progress(i + 1, total)
            return expand(prompt, sizes, self.img_tok, self.img_end_tok), (f.name, ",".join(parts))
        except BaseException:
            os.unlink(f.name)
            raise

    def prepare(self, prompt, images, ctx):
        parts = []
        sizes = []
        f = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="scoria_nano_", delete=False)
        try:
            with f:
                for image in images:
                    rows = self.encode(image)
                    sizes.append(len(rows))
                    if len(prompt) + sum(sizes) >= ctx:
                        raise ValueError("images exceed the context window")
                    parts.append(f"{len(rows)}:{hashlib.sha256(rows).hexdigest()}")
                    f.write(rows)
            return expand(prompt, sizes, self.img_tok, self.img_end_tok), (f.name, ",".join(parts))
        except BaseException:
            os.unlink(f.name)
            raise
