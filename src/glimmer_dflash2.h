// Single-GPU DFlash-2 speculative drafter for Muse Glimmer 1.5 (pure ROCm/HIP on gfx1100).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "glimmer_model.h"

namespace scoria {

class GlimmerDFlash2 {
public:
    GlimmerDFlash2(const std::string& gguf_path, GlimmerModel& target);
    ~GlimmerDFlash2();
    GlimmerDFlash2(const GlimmerDFlash2&) = delete;
    GlimmerDFlash2& operator=(const GlimmerDFlash2&) = delete;

    // Target layers to capture from GlimmerModel (e.g. [2, 14, 26, 38, 50])
    const std::vector<int>& target_layers() const { return target_layers_; }
    int block_size() const { return block_size_; }
    int swa() const { return swa_; }
    double upload_seconds() const { return upload_s_; }

    // Device scratch buffer sized [max_cap, n_target_layers * H] for GlimmerModel::prefill / step_batch
    float* capture_buf() const;
    int capture_buf_cap() const;

    // Inject `n_tok` captured target hidden states (at `capture_buf()`) into DFlash-2 KV cache at [pos0 .. pos0+n_tok).
    void inject(int n_tok, int pos0);

    // Draft `block_size - 1` tokens starting after `anchor_tok` at position `ctx_len` (where `anchor_tok` is at `ctx_len`).
    // Writes `block_size` tokens into `block_out[0..block_size-1]` where `block_out[0] = anchor_tok`.
    void draft(int anchor_tok, int ctx_len, int* block_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<int> target_layers_;
    int block_size_ = 16;
    int swa_ = 2048;
    double upload_s_ = 0.0;
};

}  // namespace scoria
