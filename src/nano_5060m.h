#pragma once
#include <cstddef>
#include <cstdint>

namespace scoria {

// Shared staging buffer layout between HIP (RX 7900 XTX) and CUDA (RTX 5060M).
constexpr size_t kNanoOffLatF32   = 0x00000;  // float[768]
constexpr size_t kNanoOffLatF16   = 0x01000;  // uint16_t[768]
constexpr size_t kNanoOffIds      = 0x02000;  // int[10]
constexpr size_t kNanoOffWts      = 0x02080;  // float[10]
constexpr size_t kNanoOffOutF32   = 0x04000;  // float[768]
constexpr size_t kNanoOffOutF16   = 0x05000;  // uint16_t[768]
constexpr size_t kNanoOffSlotIds  = 0x06000;  // int[10] (XTX Tier-1 cache hit slots)
constexpr size_t kNanoOffHitWts   = 0x06080;  // float[10]
constexpr size_t kNanoOffCpuOut   = 0x08000;  // float[768] (Tier-3 CPU partial)
constexpr int kNanoPrefillRows = 64;
constexpr size_t kNanoStageBytes  = 1u << 20;

#ifdef SCORIA_CUDA
class Nano5060m {
public:
    Nano5060m();
    ~Nano5060m();
    Nano5060m(const Nano5060m&) = delete;
    Nano5060m& operator=(const Nano5060m&) = delete;

    // Upload up to `max_layers` full MXFP4 MoE layers (each 1.594 GiB) if VRAM permits.
    // Returns number of layers actually uploaded (0 if disabled / insufficient VRAM).
    int max_fit_layers(int requested) const;
    int upload_layer(const uint8_t* up_host, const uint8_t* down_host);
    void finish_upload();
    bool register_staging(void* host_ptr, size_t bytes);
    void capture_graphs();

    void launch_layer(int slot, bool fp16_io);
    void launch_batch(int slot, int rows, const float* latent, const int* ids,
                      const float* weights, const int* order, float* output);
    void sync();

    int n_layers() const;
    bool mapped() const;

private:
    void* state_ = nullptr;
};
#endif

}  // namespace scoria
