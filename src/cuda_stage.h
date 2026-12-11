// Experimental RTX 5060M (Blackwell) layer-pipeline prefill stage (branch exp-5060m-prefill).
// Pure C++ interface (no CUDA headers exposed to HIP code).
// Owns layers [split_layer .. n_layers-1] in FP8 E4M3 (dense) + NVFP4 mxf4nvf4 (routed experts) on CUDA device 0,
// running asynchronously on a background worker thread overlapped with XTX layers [0 .. split_layer-1].
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace scoria {

class Pack;

class CudaStage {
public:
    // Load layers [split_layer .. n_layers-1] from pack onto CUDA device 0 (FP8 dense + NVFP4 routed experts).
    CudaStage(const Pack& pack, int split_layer, int n_layers, const std::vector<std::string>& layer_types,
              int max_ctx, int max_chunk);
    ~CudaStage();

    int split_layer() const { return split_layer_; }
    double load_seconds() const { return load_s_; }

    // Reset recurrent (GDN) states on 5060M.
    void reset();

    // Enqueue chunk `slot` (0 or 1): `h_res_fp16` is pinned host buffer of `n * 8192` fp16 values (2 bytes each).
    // Optional `pos3` ([n, 3] int32) supplies 3D mRoPE positions for multimodal prompts.
    void submit_chunk(int slot, const uint16_t* h_res_fp16, int n, int pos0,
                      const int* pos3 = nullptr, int rope_delta = 0);

    // Wait until the worker has finished reading `h_res_fp16` for `slot` (so XTX can safely overwrite it).
    void wait_slot_free(int slot);

    // Wait for all submitted chunks to complete on 5060M, and copy the last chunk's final token residual
    // (8192 floats) into `last_res_out`.
    void finish_and_get_last_res(float* last_res_out);

    // Dynamic-swap support (Path B): temporarily free `k` layers' NVFP4 weights on 5060M (~1.4 GB)
    // so an on-demand BF16 vision encoder can run, then re-upload from host RAM over PCIe 5.0 (~60 ms).
    void suspend_for_vision(int k = 3);
    void resume_after_vision();

    // Export offloaded layers' states to host buffers so Model can upload them back to XTX for decode:
    //   GDN layer l: rec_out [32*128*128] f32, conv_out [8192*3] f32 (written to conv[pos_end & 1])
    //   QSA layer l: K_out [pos_end * 2 * 256] fp16, V_out [pos_end * 2 * 256] fp16,
    //                Ik_out [(pos_end/4) * 128] fp16, tail_out [4 * 128] f32.
    void export_gdn_state(int layer, float* rec_out, float* conv_out);
    void export_qsa_cache(int layer, int n_tok, uint16_t* K_out, uint16_t* V_out, uint16_t* Ik_out, float* tail_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int split_layer_ = 0;
    double load_s_ = 0.0;
};

}  // namespace scoria
