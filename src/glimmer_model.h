// Muse Glimmer 1.5 (30B dense GQA + gated attention + 3:1 SWA/Global) inference engine for gfx1100.
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pack.h"
#include "kernels/glimmer.h"

namespace scoria {

// Reduce logits to sorted top-64 pairs on device. Reuses the idle FFN buffer
// and overwrites logits after partitioning. Host outputs are ready after sync.
void glimmer_top64(float* logits, int rows, int vocab, float* scratch, int ff,
                   float* values, int* ids, hipStream_t stream);

struct GlimmerOptions {
    int max_ctx = 8192;
    int prefill_chunk = 256;
    int max_slots = 1;
    int kv_bits = 0;  // 0 = auto (fp16 if it fits with headroom, else int8 global KV), 8 = int8 global, 16 = fp16
};

class GlimmerModel {
public:
    GlimmerModel(const std::string& path, const GlimmerOptions& opt = {});
    ~GlimmerModel();
    GlimmerModel(const GlimmerModel&) = delete;
    GlimmerModel& operator=(const GlimmerModel&) = delete;

    // Single-token decode step at position `pos`. Returns greedy argmax token id.
    int step(int token, int pos, float* logits_out = nullptr);

    // Prefill `n` tokens starting at `pos0`. Optionally returns last token's logits and argmax,
    // and optionally captures the last `min(n, max_tail)` tokens' hidden states at `capture_layers` into `capture_out`
    // (device pointer laid out as [n_captured, n_capture * H]).
    int prefill(const int* tokens, int n, int pos0, float* last_logits_out = nullptr,
                const int* capture_layers = nullptr, int n_capture = 0,
                float* capture_out = nullptr, int max_tail = 0,
                // Negative token -1-i selects projected image row i.
                const float* image_rows = nullptr, int n_rows = 0);

    // Batched step (e.g. DFlash-2 verify of M tokens). Returns argmax per token in argmax_out[M].
    // capture_out (device pointer) is laid out as [M, n_capture * H].
    void step_batch(const int* tokens, int M, int pos0,
                    float* logits_out = nullptr, int* argmax_out = nullptr,
                    const int* capture_layers = nullptr, int n_capture = 0,
                    float* capture_out = nullptr,
                    int* top64_ids = nullptr,  // when set, logits_out also has stride 64
                    glimmer::VerifyTree tree = {});

    void commit_path(int pos, unsigned mask, float* capture, int n_capture);

    // Multi-slot batched decode step: advance M concurrent agents (slot_ids[0..M-1] at positions[0..M-1]) in one pass!
    void step_slots(const int* slot_ids, const int* tokens, const int* positions, int M, int* argmax_out);

    void reset();

    int vocab_size() const { return vocab_; }
    int n_layers() const { return n_layers_; }
    int hidden_size() const { return H_; }
    int max_ctx() const { return max_ctx_; }
    bool kv_int8() const { return kv_int8_; }
    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }
    double upload_seconds() const { return upload_s_; }

    // Shared accessors for single-GPU DFlash-2 drafter (zero duplicate weights!)
    glimmer::Mat lm_head_mat() const;
    const uint8_t* emb_host() const;
    int emb_ggml_type() const;
    size_t emb_row_bytes() const;
    float logit_scale() const;
    float softcap() const;
    hipStream_t stream() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int vocab_ = 0, n_layers_ = 0, H_ = 0, max_ctx_ = 0, bos_id_ = 200000, eos_id_ = 200001;
    bool kv_int8_ = false;
    double upload_s_ = 0.0;
};

}  // namespace scoria
