"""ik_llama.cpp's IQK quantizers (IQ4_K, IQ4_KS, IQ5_K, IQ5_KS, IQ6_K ...) through ctypes, for measuring them on
our rulers. Same role as ggml_q.py for mainline llama.cpp; library: SCORIA_IK_LIB (a CPU build of ik_llama.cpp's
libggml.so). Row-wise types (..._KS) carry a per-row header, so everything goes row by row via ggml_row_size.
"""
import ctypes, os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LIB = os.environ.get("SCORIA_IK_LIB", os.path.expanduser("~/qwen4/ik_llama.cpp/build-cpu/ggml/src/libggml.so"))
TYPES = {"Q5_K": 13, "IQ4_XS": 23, "IQ4_K": 139, "IQ5_K": 140, "IQ6_K": 141, "IQ4_KS": 144, "IQ4_KSS": 146,
         "IQ5_KS": 152, "IQ4_KT": 155, "IQ3_KT": 154}
_lib = None
_to_float = {}


class _Traits(ctypes.Structure):   # ggml_type_traits_t (ik_llama.cpp ggml.h)
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64),
                ("type_size", ctypes.c_size_t), ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p),
                ("from_float", ctypes.c_void_p), ("from_float_ref", ctypes.c_void_p),
                ("from_float_to_mat", ctypes.c_void_p), ("vec_dot", ctypes.c_void_p), ("vec_dot_type", ctypes.c_int),
                ("nrows", ctypes.c_int64), ("ncols", ctypes.c_int64), ("gemv", ctypes.c_void_p),
                ("gemm", ctypes.c_void_p), ("row_meta_size", ctypes.c_int64)]


def _sym(n):   # dequantize_row_q5_K (K types keep the capital), dequantize_row_iq5_ks
    return "dequantize_row_" + (n.lower() if n.startswith("IQ") else "q" + n[1:])


def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(LIB)
        class _Init(ctypes.Structure):
            _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]
        _lib.ggml_init.restype = ctypes.c_void_p
        _lib.ggml_init.argtypes = [_Init]
        _lib.ggml_init(_Init(1 << 20, None, False))   # builds the fp16 / IQK tables the dequantizers use
        _lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        _lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                             ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
        _lib.ggml_row_size.restype = ctypes.c_size_t
        _lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        _lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        _lib.ggml_internal_get_type_traits.restype = _Traits
        _lib.ggml_internal_get_type_traits.argtypes = [ctypes.c_int]
        proto = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
        for n in TYPES:   # the exported dequantize_row_* of some types are stubs here; use the type traits' to_float
            _to_float[n] = proto(_lib.ggml_internal_get_type_traits(TYPES[n]).to_float)
            _lib.ggml_quantize_init(TYPES[n])
    return _lib


def bpw(name, k):
    return 8.0 * lib().ggml_row_size(TYPES[name], k) / k


def quant(name, x, im):
    """x float32 [n, k] -> uint8 [n, row_size]"""
    n, k = x.shape
    rs = lib().ggml_row_size(TYPES[name], k)
    q = np.zeros(n * rs, dtype=np.uint8)
    lib().ggml_quantize_chunk(TYPES[name], x.ctypes.data, q.ctypes.data, 0, n, k,
                              None if im is None else im.ctypes.data, None)
    return q.reshape(n, rs)


def deq(name, q, k):
    n, rs = q.shape
    y = np.empty((n, k), dtype=np.float32)
    lib()
    f = _to_float[name]
    for r in range(n):
        f(q[r].ctypes.data, y[r].ctypes.data, k)
    return y


def qraw(w, name, imp=None, threads=8):
    """quantize w [E, N, K] (torch or numpy) with imp [E, K] -> ik's raw rows, uint8 [E, N, row_size]"""
    return _run(w, name, imp, threads, "raw")


def fq(w, name, imp=None, threads=8):
    """fake-quant w [E, N, K] (torch) with imp [E, K] (or None). ik's libggml segfaults when loaded next to torch, so
    the work runs in a torch-free subprocess (this file as a script) that reads and writes .npy files."""
    import torch
    return torch.from_numpy(_run(w, name, imp, threads, "fq")).reshape(w.shape)


def _np(t):
    return t if isinstance(t, np.ndarray) else t.float().numpy()


def _run(w, name, imp, threads, mode):
    import subprocess, sys, tempfile
    shp = w.shape
    with tempfile.TemporaryDirectory(dir=os.environ.get("SCORIA_TMP")) as d:
        np.save(os.path.join(d, "w.npy"), np.ascontiguousarray(_np(w), dtype=np.float32).reshape(-1, *shp[-2:]))
        if imp is not None:
            np.save(os.path.join(d, "imp.npy"), np.ascontiguousarray(_np(imp), dtype=np.float32).reshape(-1, shp[-1]))
        subprocess.run([sys.executable, "-I", os.path.abspath(__file__), name, d, str(threads), mode], check=True)
        return np.load(os.path.join(d, "y.npy"))


def _worker(name, d, threads, mode="fq"):
    x = np.load(os.path.join(d, "w.npy"))
    imp = np.load(os.path.join(d, "imp.npy")) if os.path.exists(os.path.join(d, "imp.npy")) else None
    lib()
    def one(e):
        xe = np.ascontiguousarray(x[e])
        im = None if imp is None else np.ascontiguousarray(imp[e if imp.shape[0] > 1 else 0])   # [E, K] or shared [1, K]
        q = quant(name, xe, im)
        return q if mode == "raw" else deq(name, q, xe.shape[1])
    if threads > 1:
        with ThreadPoolExecutor(threads) as ex:
            ys = list(ex.map(one, range(x.shape[0])))
    else:
        ys = [one(e) for e in range(x.shape[0])]
    np.save(os.path.join(d, "y.npy"), np.stack(ys))


if __name__ == "__main__":
    import sys
    _worker(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "fq")
