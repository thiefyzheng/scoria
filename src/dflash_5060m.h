// DFlash2 speculative drafter running on secondary NVIDIA RTX 5060M (Blackwell, CUDA)
// alongside Scoria's main Qwen4-35B-A3B model on RX 7900 XTX.
// Pure C++ interface (no CUDA headers exposed to HIP translation units).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace scoria {

class Pack;

class DFlash5060M {
public:
    static constexpr int kBlockSize = 8;    // 1 anchor + 7 draft slots
    static constexpr int kMaxDrafts = 7;
    static constexpr int kNumTaps   = 5;
    static constexpr int kTapDim    = 2048;

    // Load DFlash2 safetensors from `dflash_dir`, plus `lm_head` (restricted to `draft_vocab` if non-empty)
    // and `mask_token_id` embedding from `pack`, onto CUDA device 0 (FP8 E4M3 weights + BF16 codebooks).
    DFlash5060M(const std::string& dflash_dir, const Pack& pack, const std::vector<int>& draft_vocab);
    ~DFlash5060M();

    const std::vector<int>& tap_layers() const { return tap_layers_; }
    int mask_token_id() const { return mask_token_id_; }
    double load_seconds() const { return load_s_; }
    size_t vram_bytes() const { return vram_bytes_; }

    // Reset ring KV cache (increment epoch, zero cost).
    void reset();

    // Feed `n` committed prompt context rows into the 5060M ring KV cache (batched in chunks of <= 64).
    // `h_taps_fp16`: [n, 5 * 2048] fp16 host buffer; `pos0`: starting token position.
    void feed_context(const uint16_t* h_taps_fp16, int n, int pos0);

    // Run one DFlash2 round on 5060M:
    //   1. Ingest `n_ctx` newly committed tap rows (`h_taps_fp16` [n_ctx, 5 * 2048] fp16) at positions `ctx_pos0 .. ctx_pos0 + n_ctx - 1`.
    //   2. Run the 5-layer DFlash2 block (`B = 8`: anchor `anchor_tok` at `anchor_pos`, plus 7 mask tokens).
    //   3. Write 7 draft token IDs into `out_tok[0..6]` and their selector confidence probabilities into `out_prob[0..6]`.
    // `anchor_emb_bf16`: 2048 bf16 values for `anchor_tok`.
    void draft_round(const uint16_t* h_taps_fp16, int n_ctx, int ctx_pos0,
                     int anchor_tok, int anchor_pos, const uint16_t* anchor_emb_bf16,
                     int* out_tok, float* out_prob);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<int> tap_layers_ = {19, 23, 27, 31, 35};
    int mask_token_id_ = 248077;
    double load_s_ = 0.0;
    size_t vram_bytes_ = 0;
};

}  // namespace scoria
