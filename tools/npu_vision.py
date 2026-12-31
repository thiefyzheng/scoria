"""One isolated OpenVINO worker per selected vision encoder."""

import json
import os
import subprocess
import sys
import threading
import weakref
from pathlib import Path

import numpy as np


def _shutdown(proc):
    try:
        proc.stdin.close()
    except BrokenPipeError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    proc.stdout.close()


class NPUVision:
    def __init__(self, kind, weights, library=""):
        self.kind = kind
        self.width = {"qwen": 2048, "nano": 3072, "glimmer": 6656}[kind]
        self.lock = threading.Lock()
        here = Path(__file__).resolve().parent
        default = here.parent / ".venv-npu/bin/python"
        python = os.environ.get(
            "SCORIA_NPU_PYTHON", default if default.is_file() else sys.executable
        )
        # Keep an optional local Level Zero driver/compiler isolated from
        # the text worker and other accelerators in the server process.
        env = os.environ.copy()
        libs = Path(python).parent.parent / "lib/npu"
        if libs.is_dir():
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                filter(None, (str(libs.resolve()), env.get("LD_LIBRARY_PATH")))
            )
        self.proc = subprocess.Popen(
            [
                python,
                "-I",
                str(here / "npu_worker.py"),
                kind,
                str(weights),
                str(library),
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._close = weakref.finalize(self, _shutdown, self.proc)
        try:
            if not self._read().get("ready"):
                raise RuntimeError("Unexpected NPU worker response")
        except Exception:
            self.close()
            raise

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(
                "NPU worker stopped. Check OpenVINO, SCORIA_NPU_PYTHON and NPU driver logs."
            )
        msg = json.loads(line)
        if "error" in msg:
            raise RuntimeError("NPU vision: " + msg["error"])
        return msg

    def encode(self, image, grid=None):
        if self.kind == "qwen":
            h, w = grid
            if image.shape != (h * w, 1536):
                raise ValueError("Invalid Qwen4 patch array")
            image = np.ascontiguousarray(image, dtype=np.float16)
        else:
            h, w, c = image.shape
            if c != 3:
                raise ValueError("Expected RGB pixels")
            image = np.ascontiguousarray(image, dtype=np.uint8)
        with self.lock:
            self.proc.stdin.write(json.dumps([h, w]).encode() + b"\n")
            self.proc.stdin.write(memoryview(image).cast("B"))
            self.proc.stdin.flush()
            rows, width = self._read()["shape"]
            if not 0 < rows <= 65536 or width != self.width:
                raise RuntimeError("Invalid NPU embedding dimensions")
            buf = self.proc.stdout.read(rows * width * 4)
            if len(buf) != rows * width * 4:
                raise RuntimeError("Incomplete NPU image embeddings")
            return np.frombuffer(buf, np.float32).reshape(rows, width)

    def encode_images(self, images, min_pixels=65536, max_pixels=1048576):
        from vision_5060m import image_to_patches

        outputs, grids = [], []
        for image in images:
            patches, grid = image_to_patches(image, min_pixels, max_pixels)
            outputs.append(self.encode(patches, grid[1:]))
            grids.append(grid)
        return np.concatenate(outputs), grids

    def trim_scratch(self):
        pass

    def close(self):
        with self.lock:
            self._close()
