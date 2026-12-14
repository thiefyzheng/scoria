"""llama.cpp's own quantizers (libggml-base) through ctypes: fake-quant a tensor to a GGML type and back.

fq_ggml(w, "Q4_K", imp) quantizes w [..., N, K] row by row (K = n_per_row) with ggml_quantize_chunk, optionally with
an importance vector per leading index (imp [E, K] for experts [E, N, K], or [K]), and dequantizes it again. This is
exactly what llama-quantize stores for that tensor given the same imatrix.
"""
import ctypes, os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

LIB = os.environ.get("SCORIA_GGML_LIB", os.path.expanduser("~/qwen4/llama.cpp/build-vk/bin/libggml-base.so"))
def _sym(n):   # dequantize_row_q4_K, dequantize_row_iq4_xs, dequantize_row_q8_0
    return "dequantize_row_" + (n.lower() if n.startswith("IQ") else "q" + n[1:])


TYPES = {"Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210),
         "IQ4_XS": (23, 256, 136), "Q8_0": (8, 32, 34)}
_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(LIB)
        _lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        _lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                             ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        _lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        for n in TYPES:
            f = getattr(_lib, _sym(n))
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        for t, _, _ in TYPES.values():
            _lib.ggml_quantize_init(t)
    return _lib


def bpw(name):
    _, blk, sz = TYPES[name]
    return 8.0 * sz / blk


def _quant(name, x, im):
    t, blk, sz = TYPES[name]
    n, k = x.shape
    q = np.empty(n * (k // blk) * sz, dtype=np.uint8)
    lib().ggml_quantize_chunk(t, x.ctypes.data, q.ctypes.data, 0, n, k, None if im is None else im.ctypes.data)
    return q


def _deq(name, q, n, k):
    y = np.empty((n, k), dtype=np.float32)
    getattr(lib(), _sym(name))(q.ctypes.data, y.ctypes.data, n * k)
    return y


def _one(name, x, im):
    """x: float32 numpy [N, K] contiguous; im: float32 [K] or None -> dequantized float32 [N, K]"""
    return _deq(name, _quant(name, x, im), *x.shape)


def fq_ggml(w, name, imp=None, threads=None, cache=None):
    """cache: path of a .npy holding the quantized bytes [E, bytes] (written on the first call, reused after)"""
    if cache:
        shp = w.shape
        k = shp[-1]
        n = shp[-2] if w.dim() >= 2 else 1
        lib()
        if os.path.exists(cache):
            qs = np.load(cache, mmap_mode="r")
        else:
            x = np.ascontiguousarray(w.float().reshape(-1, n, k).numpy())   # numpy only inside the threads
            imv = None if imp is None else imp.float().reshape(-1, k).numpy().astype(np.float32)
            with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
                qs = np.stack(list(ex.map(lambda e: _quant(name, np.ascontiguousarray(x[e]),
                                                           None if imv is None else np.ascontiguousarray(imv[e if imv.shape[0] > 1 else 0])),
                                          range(x.shape[0]))))
            os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
            np.save(cache + ".tmp.npy", qs)
            os.replace(cache + ".tmp.npy", cache)
        with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
            ys = list(ex.map(lambda e: _deq(name, np.ascontiguousarray(qs[e]), n, k), range(qs.shape[0])))
        return torch.from_numpy(np.stack(ys)).reshape(shp)
    return _fq_ggml(w, name, imp, threads)


def _fq_ggml(w, name, imp=None, threads=None):
    shp = w.shape
    k = shp[-1]
    x = w.float().reshape(-1, *shp[-2:]) if w.dim() >= 2 else w.float().reshape(1, 1, k)
    ims = None
    if imp is not None:
        imv = imp.float().reshape(-1, k).numpy().astype(np.float32)
        ims = [np.ascontiguousarray(imv[e if imv.shape[0] > 1 else 0]) for e in range(x.shape[0])]
    lib()   # load once, before the worker threads
    xs = [np.ascontiguousarray(x[e].numpy()) for e in range(x.shape[0])]
    with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
        ys = list(ex.map(lambda e: _one(name, xs[e], None if ims is None else ims[e]), range(len(xs))))
    return torch.from_numpy(np.stack(ys)).reshape(shp)
