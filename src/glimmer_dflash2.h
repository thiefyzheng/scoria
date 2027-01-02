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

    // block_out must hold block_size() tokens, starting with anchor_tok.
    // Request tree_width nodes for greedy verification, or zero for a chain.
    // max_width caps drafted nodes (including anchor_tok); 0 means block_size().
    // p_cum > 0 stops a greedy linear chain once cumulative argmax selector probability drops below p_cum
    // (always keeping at least 1 draft token when the width budget is >= 2).
    // Returns the active draft width in [1, block_size()] to pass to step_batch and accept.
    // Pass tree() to step_batch before accepting the target predictions.
    int draft(int anchor_tok, int ctx_len, int* block_out, int tree_width = 0,
              int max_width = 0, float p_cum = 0.f);
    glimmer::VerifyTree tree() const;
    // Keep only the greedy target path, compact KV and capture rows, return its length.
    int accept(int pos, int width, int* block, const int* predictions, int& bonus);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<int> target_layers_;
    int block_size_ = 16;
    int swa_ = 2048;
    double upload_s_ = 0.0;
};

}  // namespace scoria
