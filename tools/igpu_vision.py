"""Vulkan projections for the PyTorch Qwen4 vision tower."""
import ctypes as C
import weakref


class VulkanLinear:
    def __init__(self, path):
        lib = self.lib = C.CDLL(str(path))
        ptr = C.c_void_p
        lib.igpu_create.restype = ptr
        lib.igpu_free.argtypes = [ptr]
        lib.igpu_free.restype = None
        lib.igpu_error.restype = C.c_char_p
        lib.igpu_linear.argtypes = [ptr, ptr, ptr, C.c_bool, ptr, C.c_int, C.c_int, C.c_int]
        self.ctx = lib.igpu_create()
        if not self.ctx:
            raise RuntimeError(lib.igpu_error().decode())

        self._free = weakref.finalize(self, lib.igpu_free, self.ctx)

    def close(self):
        if self.ctx:
            self._free()
            self.ctx = None

    def apply(self, x, weight, y):
        import torch
        n, k = weight.shape
        if (x.dtype != torch.float32 or y.dtype != torch.float32 or
                weight.dtype not in (torch.float32, torch.bfloat16) or
                any(t.device.type != "cpu" or not t.is_contiguous() for t in (x, y, weight)) or
                x.shape[-1] != k or y.shape != (*x.shape[:-1], n)):
            raise ValueError("Invalid host tensors for Vulkan projection")
        if not self.ctx:
            raise RuntimeError("Vulkan vision encoder is closed")
        if self.lib.igpu_linear(self.ctx, x.data_ptr(), weight.data_ptr(),
                                 weight.element_size() == 2, y.data_ptr(), x.numel() // k, n, k):
            raise RuntimeError(self.lib.igpu_error().decode())


def qwen_encoder(model_dir, pack, library):
    import torch
    from vision_5060m import VisionEncoderCPU

    class Project(torch.nn.Module):
        def __init__(self, layer, gpu):
            super().__init__()
            self.weight, self.bias, self.gpu = layer.weight, layer.bias, gpu

        def forward(self, x):
            x = x.float().contiguous()
            y = x.new_empty((*x.shape[:-1], self.weight.shape[0]))
            self.gpu.apply(x, self.weight, y)
            if self.bias is not None:
                y.add_(self.bias)
            return y.to(self.weight.dtype)

    class QwenVulkan(VisionEncoderCPU):
        def __init__(self):
            super().__init__(model_dir, pack)
            self.gpu = VulkanLinear(library)

        def _ensure_loaded(self):
            if self.model is not None:
                return
            super()._ensure_loaded()
            for name, layer in list(self.model.named_modules()):
                if isinstance(layer, torch.nn.Linear) and not (layer.in_features % 16 or layer.out_features % 32):
                    self.model.set_submodule(name, Project(layer, self.gpu))

        def close(self):
            super().close()
            self.gpu.close()

    return QwenVulkan()
