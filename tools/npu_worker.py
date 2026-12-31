"""Private OpenVINO process. Only this interpreter needs the NPU runtime."""

import ctypes as C
import json
import os
import sys
import time
import weakref
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as op


class Projector:
    def __init__(self, path, library, nano):
        lib = self.lib = C.CDLL(str(library))
        ptr, integer = C.c_void_p, C.c_int
        lib.npu_open.argtypes = [C.c_char_p, C.c_bool, ptr]
        lib.npu_open.restype = ptr
        lib.npu_error.restype = C.c_char_p
        lib.npu_weight.argtypes = [ptr, C.c_char_p, ptr]
        lib.npu_patches.argtypes = [ptr, integer, integer, ptr, ptr]
        lib.npu_patches.restype = lib.npu_weight.restype = C.POINTER(C.c_float)
        lib.npu_positions.argtypes = [ptr, ptr, ptr]
        lib.npu_positions.restype = None
        lib.npu_free.argtypes = [ptr]
        lib.npu_free.restype = None
        self.info = np.empty(3, np.float32)
        self.ctx = lib.npu_open(os.fsencode(path), nano, self.info.ctypes.data)
        if not self.ctx:
            raise RuntimeError(lib.npu_error().decode())
        weakref.finalize(self, lib.npu_free, self.ctx)

    def weight(self, name):
        size = C.c_int64()
        ptr = self.lib.npu_weight(self.ctx, name.encode(), C.byref(size))
        if size.value < 0:
            raise RuntimeError(self.lib.npu_error().decode())
        if size.value:
            return np.ctypeslib.as_array(ptr, (size.value,)).astype(np.float16)

    def patches(self, rgb):
        h, w, _ = rgb.shape
        grid = (C.c_int * 3)()
        ptr = self.lib.npu_patches(self.ctx, w, h, rgb.ctypes.data, grid)
        if not ptr:
            raise RuntimeError(self.lib.npu_error().decode())
        gw, gh, self.windows = grid
        return np.ctypeslib.as_array(ptr, (gh * gw, 588)).astype(np.float16), (gh, gw)

    def positions(self, n):
        pos = np.empty((n, 1536), np.float32)
        ids = np.empty(4 * n + self.windows, np.int32)
        self.lib.npu_positions(self.ctx, pos.ctypes.data, ids.ctypes.data)
        return pos, *ids[: 4 * n].reshape(4, n), ids[4 * n :].tolist()


class QwenWeights:
    def __init__(self, path):
        self.path = Path(path)
        self.index = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.headers = {}
        cfg = json.loads((self.path / "config.json").read_text())["vision_config"]
        if (cfg["depth"], cfg["hidden_size"], cfg["num_heads"]) != (27, 1152, 16):
            raise ValueError("Unsupported Qwen4 vision geometry")
        self.info = (1e-6, cfg.get("rope_parameters", {}).get("rope_theta", 10000), 0)

    def weight(self, name):
        name = "model.visual." + name
        if name not in self.index:
            return None
        path = (self.path / self.index[name]).resolve()
        if path.parent != self.path.resolve():
            raise ValueError("Invalid visual shard path")
        with path.open("rb") as f:
            if path not in self.headers:
                size = int.from_bytes(f.read(8), "little")
                if not 0 < size < 100_000_000:
                    raise ValueError("Invalid safetensors header")
                self.headers[path] = size + 8, json.loads(f.read(size))
            base, header = self.headers[path]
            meta = header[name]
            a, b = meta["data_offsets"]
            if meta["dtype"] != "BF16" or b - a != 2 * int(np.prod(meta["shape"])):
                raise ValueError("Expected BF16 weights for " + name)
            f.seek(base + a)
            bits = np.frombuffer(f.read(b - a), "<u2").astype("<u4") << 16
            return bits.view("<f4").astype(np.float16)


def const(x):
    return op.constant(np.ascontiguousarray(x, dtype=np.float16))


def gather(x, indices, axis=0):
    return op.gather(
        x, op.constant(np.asarray(indices, np.int32)), op.constant(np.int64(axis))
    )


class Tower:
    def __init__(self, kind, path, library):
        self.kind = kind
        self.nano = kind == "nano"
        self.qwen = kind == "qwen"
        self.depth, self.d, self.chunk = {
            "nano": (30, 2048, 5),
            "glimmer": (50, 1536, 10),
            "qwen": (27, 1152, 27),
        }[kind]
        self.weights = (
            QwenWeights(path) if self.qwen else Projector(path, library, self.nano)
        )
        self.eps, self.theta, self.extra = map(float, self.weights.info)
        self.core = ov.Core()
        if "NPU" not in self.core.available_devices:
            raise RuntimeError(
                f"No OpenVINO NPU available: {self.core.available_devices}"
            )
        cache = os.getenv("SCORIA_NPU_CACHE")
        if cache:
            Path(cache).mkdir(parents=True, exist_ok=True)
            self.core.set_property({"CACHE_DIR": cache})
        self.grid = None
        self.graphs = []

    def weight(self, name):
        a = self.weights.weight(name)
        if a is None:
            raise ValueError("Missing visual weight " + name)
        return a

    def linear(self, x, name):
        k = (
            x.get_output_shape(0)[-1]
            if hasattr(x, "get_output_shape")
            else x.get_shape()[-1]
        )
        w = self.weight(name + ".weight").reshape(-1, k)
        b = self.weights.weight(name + ".bias")
        # Reorder adjacent GGUF rotary pairs once so the NPU can split
        # contiguous halves instead of gathering each pair at inference.
        if name.endswith((".attn_q", ".attn_k")):
            order = np.arange(self.d).reshape(16, -1, 2).transpose(0, 2, 1).ravel()
            w = w[order]
            if b is not None:
                b = b[order]
        y = op.matmul(x, const(w), False, True)
        return op.add(y, const(b)) if b is not None else y

    def norm(self, x, name):
        scale = const(self.weight(name + ".weight"))
        if self.nano:
            avg = op.reduce_mean(
                op.multiply(x, x), op.constant(np.array([1], np.int64)), True
            )
            return op.multiply(
                op.divide(x, op.sqrt(op.add(avg, op.constant(np.float16(self.eps))))),
                scale,
            )
        eps = self.eps
        if self.kind == "glimmer" and name != "v.pre_ln":
            eps /= 32**2
        y = op.mvn(x, op.constant(np.array([1], np.int64)), True, eps, "inside_sqrt")
        return op.add(op.multiply(y, scale), const(self.weight(name + ".bias")))

    def prepare(self, grid):
        gh, gw = grid
        n = self.n = gh * gw
        dim = self.d // 16
        y, x = np.indices(grid).reshape(2, n)
        self.windows = [n]
        self.order = np.arange(n)
        if self.qwen:
            order = (
                np.arange(n)
                .reshape(gh // 2, 2, gw // 2, 2)
                .transpose(0, 2, 1, 3)
                .ravel()
            )
            y, x = y[order], x[order]
            table = (
                self.weight("pos_embed.weight")
                .reshape(48, 48, self.d)
                .astype(np.float32)
            )
            iy, ix = y * (47 / (gh - 1)), x * (47 / (gw - 1))
            self.pos = np.zeros((n, self.d), np.float32)
            for a in (np.floor(iy).astype(int), np.floor(iy).astype(int) + 1):
                for b in (np.floor(ix).astype(int), np.floor(ix).astype(int) + 1):
                    self.pos += (
                        table[a.clip(0, 47), b.clip(0, 47)]
                        * ((1 - abs(a - iy)) * (1 - abs(b - ix)))[:, None]
                    )
            freq = self.theta ** (-np.arange(18) / 18)
            angles = np.outer(y, freq)
            angles = np.tile(np.concatenate([angles, np.outer(x, freq)], 1), (1, 2))
        elif self.nano:
            self.order = (
                np.arange(n)
                .reshape(gh // 2, 2, gw // 2, 2)
                .transpose(0, 2, 1, 3)
                .ravel()
            )
            self.sep = self.weights.weight("v.token_embd.img_break")
            f = np.arange(dim // 4) * 4
            angles = np.concatenate(
                [
                    np.outer(y, self.theta ** (-f / dim)),
                    np.outer(x, self.theta ** (-(f + 2) / dim)),
                ],
                1,
            ).repeat(2, 1)
        else:
            self.pos, self.sparse, self.order, x, y, self.windows = (
                self.weights.positions(n)
            )
            freq = self.theta ** (-np.arange(dim // 4) / (dim // 4))
            angles = np.concatenate([np.outer(x, freq), np.outer(y, freq)], 1).repeat(
                2, 1
            )
        if not self.qwen:
            angles = np.tile(angles[:, ::2], (1, 2))
        self.cos, self.sin = const(np.cos(angles)), const(np.sin(angles))

    def rope(self, t):
        a, b = op.split(t, op.constant(np.int64(2)), 2).outputs()
        rotated = op.concat([op.negative(b), a], 2)
        return op.add(op.multiply(t, self.cos), op.multiply(rotated, self.sin))

    def attention(self, q, k, v, windows):
        if len(windows) == 1:
            return op.scaled_dot_product_attention(q, k, v)
        parts = [
            op.variadic_split(
                a, op.constant(np.int64(1)), op.constant(np.array(windows, np.int64))
            ).outputs()
            for a in (q, k, v)
        ]
        return op.concat(
            [op.scaled_dot_product_attention(*group) for group in zip(*parts)], 1
        )

    def residual(self, x):
        # Keep Glimmer residuals and their variance in range on FP16 hardware.
        if self.kind == "glimmer":
            return op.multiply(x, op.constant(np.float16(1 / 32)))
        return x

    def block(self, z, i):
        p = f"blocks.{i}." if self.qwen else f"v.blk.{i}."
        n, d = self.n, self.d
        ln = p + ("norm" if self.qwen else "ln")
        x = self.norm(z, ln + "1")
        if self.qwen:
            qkv = op.split(
                self.linear(x, p + "attn.qkv"), op.constant(np.int64(1)), 3
            ).outputs()
        else:
            qkv = [self.linear(x, p + "attn_" + c) for c in "qkv"]
        q, k, v = [
            op.transpose(op.reshape(t, [n, 16, d // 16], False), [1, 0, 2]) for t in qkv
        ]
        local = (
            self.kind == "glimmer" and i + 1 != self.depth and (i + 1) % int(self.extra)
        )
        a = self.attention(
            self.rope(q), self.rope(k), v, self.windows if local else [n]
        )
        a = op.reshape(op.transpose(a, [1, 0, 2]), [n, d], False)
        z = op.add(
            z,
            self.residual(
                self.linear(a, p + ("attn.proj" if self.qwen else "attn_out"))
            ),
        )
        x = self.norm(z, ln + "2")
        up = self.linear(x, p + ("mlp.linear_fc1" if self.qwen else "ffn_up"))
        if self.nano:
            gate = self.linear(x, p + "ffn_gate")
            if self.extra > 0:
                gate = op.minimum(gate, op.constant(np.float16(self.extra)))
                up = op.clamp(up, -self.extra, self.extra)
            up = op.multiply(op.swish(gate, op.constant(np.float16(1))), up)
        else:
            up = op.gelu(up, "tanh" if self.qwen else "erf")
        return op.add(
            z,
            self.residual(
                self.linear(up, p + ("mlp.linear_fc2" if self.qwen else "ffn_down"))
            ),
        )

    def project(self, z):
        if self.qwen:
            x = op.reshape(
                self.norm(z, "merger.norm"), [self.n // 4, 4 * self.d], False
            )
            return self.linear(
                op.gelu(self.linear(x, "merger.linear_fc1"), "erf"), "merger.linear_fc2"
            )
        if self.weights.weight("v.post_ln.weight") is not None:
            z = self.norm(z, "v.post_ln")
        if self.nano:
            z = self.norm(z, "mm.input_norm")
        z = op.reshape(gather(z, self.order), [self.n // 4, 4, self.d], False)
        z = op.reshape(op.transpose(z, [0, 2, 1]), [self.n // 4, 4 * self.d], False)
        if self.nano:
            z = self.linear(z, "mm.patch_merger")
            return self.linear(op.gelu(self.linear(z, "mm.1"), "tanh"), "mm.2")
        return self.linear(
            op.gelu(self.linear(op.gelu(self.linear(z, "mm.0"), "erf"), "mm.1"), "erf"),
            "mm.2",
        )

    def build(self, grid):
        start = time.perf_counter()
        self.graphs.clear()
        self.grid = None
        self.prepare(grid)
        for i in range(0, self.depth, self.chunk):
            k = self.d if i else (1536 if self.qwen else 588)
            inp = op.parameter([self.n, k], dtype=np.float16)
            z = inp
            if not i:
                z = self.linear(z, "patch_embed.proj" if self.qwen else "v.patch_embd")
                if not self.nano:
                    z = op.add(z, const(self.pos))
                    if not self.qwen:
                        z = gather(z, self.sparse)
                if not self.qwen and self.weights.weight("v.pre_ln.weight") is not None:
                    z = self.residual(self.norm(z, "v.pre_ln"))
            for layer in range(i, i + self.chunk):
                z = self.block(z, layer)
            if i + self.chunk == self.depth:
                z = self.project(z)
            model = ov.Model([z], [inp])
            compiled = self.core.compile_model(model, "NPU")
            devices = compiled.get_property("EXECUTION_DEVICES")
            if not devices or not all(d.startswith("NPU") for d in devices):
                raise RuntimeError(f"Unexpected execution devices: {devices}")
            self.graphs.append(compiled)
            print(
                f"{self.kind} {grid} blocks {i + self.chunk}/{self.depth} {devices} {time.perf_counter() - start:.2f}s",
                file=sys.stderr,
                flush=True,
            )
        self.grid = grid

    def encode(self, image, grid=None):
        if self.qwen:
            x = image.astype(np.float16)
        else:
            x, grid = self.weights.patches(image)
        if grid != self.grid:
            self.build(grid)
        for graph in self.graphs:
            x = graph([x])[0]
            if os.getenv("SCORIA_NPU_TRACE"):
                print(
                    x.shape,
                    np.isfinite(x).mean(),
                    np.nanmax(abs(x)),
                    file=sys.stderr,
                    flush=True,
                )
        if self.nano and self.sep is not None:
            h, w = grid
            out = np.empty((h // 2, w // 2 + 1, 3072), np.float16)
            out[:, :-1] = x.reshape(h // 2, w // 2, 3072)
            out[:, -1] = self.sep
            x = out.reshape(-1, 3072)[:-1]
        if not np.isfinite(x).all():
            raise RuntimeError("NPU returned nonfinite image embeddings")
        return x.astype(np.float32)


def serve(kind, path, library):
    # Reserve the original stdout for the binary protocol. Native driver
    # diagnostics must not be interpreted as image metadata.
    with os.fdopen(os.dup(1), "wb") as channel:
        os.dup2(2, 1)

        def reply(**fields):
            channel.write(json.dumps(fields).encode() + b"\n")
            channel.flush()

        try:
            tower = Tower(kind, path, library)
        except Exception as exc:  # noqa: BLE001 - report driver errors through the worker protocol
            reply(error=str(exc))
            return
        reply(ready=True)
        for header in sys.stdin.buffer:
            gh, gw = json.loads(header)
            shape = (gh * gw, 1536) if tower.qwen else (gh, gw, 3)
            dtype = np.float16 if tower.qwen else np.uint8
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            data = sys.stdin.buffer.read(size)
            if len(data) != size:
                break
            try:
                image = np.frombuffer(data, dtype=dtype).reshape(shape)
                result = tower.encode(image, (gh, gw))
            except Exception as exc:  # noqa: BLE001 - report driver errors through the worker protocol
                reply(error=str(exc))
                continue
            reply(shape=result.shape)
            channel.write(memoryview(result).cast("B"))
            channel.flush()


if __name__ == "__main__":
    serve(*sys.argv[1:])
