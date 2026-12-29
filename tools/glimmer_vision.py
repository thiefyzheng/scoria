"""Glimmer image projection via the optional llama.cpp mtmd adapter."""
from collections import OrderedDict
import ctypes as C
import hashlib
import os
import tempfile
import threading
import weakref



def expand(prompt, lengths, tokens):
    start, patch, end = tokens
    if prompt.count(patch) != len(lengths):
        raise ValueError("Glimmer image placeholders do not match attached images")
    result = []
    offset = 0
    sizes = iter(lengths)
    for token in prompt:
        if token != patch:
            result.append(token)
            continue
        n = next(sizes)
        result.append(start)
        result.extend(range(-1 - offset, -1 - offset - n, -1))
        result.append(end)
        offset += n
    return result


class GlimmerVision:
    def __init__(self, library, target, projector, device, tokenizer):
        self.tokens = tokenizer.encode("<|image_start|><|patch|><|image_end|>", add_special_tokens=False)
        if len(self.tokens) != 3:
            raise ValueError("missing Glimmer image tokens")
        self.lib = lib = C.CDLL(library)
        lib.glimmer_vision_error.restype = C.c_char_p
        lib.glimmer_vision_free.argtypes = [C.c_void_p]
        lib.glimmer_vision_free.restype = None
        lib.glimmer_vision_init.argtypes = [C.c_char_p, C.c_char_p, C.c_bool, C.POINTER(C.c_int)]
        lib.glimmer_vision_init.restype = C.c_void_p
        lib.glimmer_vision_encode.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.POINTER(C.c_int)]
        lib.glimmer_vision_encode.restype = C.POINTER(C.c_float)
        width = C.c_int()
        self.ctx = lib.glimmer_vision_init(os.fsencode(target), os.fsencode(projector), device == "5060m",
                                         C.byref(width))
        if not self.ctx:
            raise RuntimeError(lib.glimmer_vision_error().decode())
        weakref.finalize(self, lib.glimmer_vision_free, self.ctx)
        self.width = width.value
        self.lock = threading.Lock()
        self.cache = OrderedDict()

    def encode(self, image):
        import numpy as np
        rgb = np.ascontiguousarray(image.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        key = (w, h, hashlib.sha256(rgb).digest())
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            n = C.c_int()
            ptr = self.lib.glimmer_vision_encode(self.ctx, w, h, rgb.ctypes.data, C.byref(n))
            if not ptr:
                raise RuntimeError(self.lib.glimmer_vision_error().decode())
            rows = np.ctypeslib.as_array(ptr, shape=(n.value, self.width)).copy()
            if not np.isfinite(rows).all():
                raise ValueError("nonfinite Glimmer vision embeddings")
            self.cache[key] = rows
            while sum(a.nbytes for a in self.cache.values()) > 1024 * 1024**2:
                self.cache.popitem(last=False)
            return rows

    def prepare(self, prompt, images, ctx):
        # The worker treats negative IDs as row offsets. Emit per-image
        # len:sha256 entries so appending a new image preserves KV reuse for
        # earlier unchanged images.
        parts = []
        sizes = []
        f = tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="scoria_glimmer_", delete=False)
        try:
            with f:
                for image in images:
                    rows = self.encode(image)
                    sizes.append(len(rows))
                    if len(prompt) + sum(sizes) + len(sizes) >= ctx:
                        raise ValueError("images exceed the context window")
                    parts.append(f"{len(rows)}:{hashlib.sha256(rows).hexdigest()}")
                    f.write(rows)
            return expand(prompt, sizes, self.tokens), (f.name, ",".join(parts))
        except BaseException:
            os.unlink(f.name)
            raise
