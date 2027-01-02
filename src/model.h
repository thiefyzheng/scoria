// Qwen4-35B-A3B decode engine, first assembly: one token per step, plain kernel launches on one stream
// (no persistent kernel yet). Correctness first: this is the baseline the fused megakernel must match.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pack.h"

namespace scoria {

class CudaStage;
class DFlash5060M;

struct ModelOptions {
    int max_ctx = 8192;
    int kv_bits = 0;   // QSA K/V cache: 16 (fp16), 8 (int8, fp16 scale per 32 dims) or 0 = auto (fp16 when it fits
                       // in free VRAM after the weights, else int8). env SCORIA_KV overrides
    int kv_stream = -1;        // -1 = auto (enabled for max_ctx > 131072), 0 = off, 1 = force on. env SCORIA_KV_STREAM overrides
    int kv_cache_g = 0;        // GPU hot-group cache per QSA layer (power of 2 >= 512; 0 = default 8192). env SCORIA_KV_CACHE_G overrides
    bool mtp = false;          // load the MTP layer and a draft head (speculative decoding)
    int spec_max = 0;          // largest verify window (1 + drafts) that keeps per-token states, <= MMAX
    std::string draft_vocab;   // MTP / DFlash2 draft vocabulary file (Basalt format); empty = whole head
    std::string dflash_dir;    // optional DFlash2 safetensors directory (runs on RTX 5060M when SCORIA_CUDA=1)
    std::string kvbits_path;   // optional KVBits (.kvbits) cross-layer INT4 KV codec path (env SCORIA_KVBITS)
    bool lock_ple = false;     // after upload: page out the gpu-resident parts of the mmap and mlock the PLE table
                               // (decode looks up 16 random table rows per token; a page fault there costs ms)
};

// Apply a named quality/VRAM profile to ModelOptions. Returns false if the profile name is unknown.
// Profiles set defaults only for fields not explicitly overridden by the caller:
//   "iq5"       : default. IQ5_KS/IQ5_K experts (5.31 bpw, pack ...-iqks3-dk20-hcu10-h6-mq4-i8g64) + INT8 KV streaming
//                 + 2048-group (8K) GPU cache (4096 leaves room for only 128-token prefill chunks: 5.6K-token prefill
//                 2.45 s vs 1.40 s); default 256K ctx
//   "q5-stream" : (deprecated pack) all-q5g64 (5.25 bpw) + FP16 KV streaming (<=512K, int8 above) + 8192-group (32K) GPU cache; default 256K ctx
//   "q5k-max"   : Q5_K experts (5.50 bpw) + INT8 KV streaming + 4096-group (16K) GPU cache; default 256K ctx
inline bool apply_profile(const std::string& name, ModelOptions& opt,
                          bool ctx_set = false, bool kv_set = false, bool cache_g_set = false) {
    if (name == "iq5") {
        if (!ctx_set) opt.max_ctx = 262144;
        opt.kv_stream = 1;
        if (!kv_set) opt.kv_bits = 8;
        if (!cache_g_set) opt.kv_cache_g = 2048;
        return true;
    }
    if (name == "q5-stream") {
        if (!ctx_set) opt.max_ctx = 262144;
        opt.kv_stream = 1;
        if (!kv_set) opt.kv_bits = (opt.max_ctx > 524288) ? 8 : 16;
        if (!cache_g_set) opt.kv_cache_g = 8192;
        return true;
    }
    if (name == "q5k-max") {
        if (!ctx_set) opt.max_ctx = 262144;
        opt.kv_stream = 1;
        if (!kv_set) opt.kv_bits = 8;
        if (!cache_g_set) opt.kv_cache_g = 4096;
        return true;
    }
    if (name == "desktop") {
        // Single-XTX driving desktop (no iGPU): keep full FP16 KV in host RAM, shrink GPU hot-group cache (-510 MiB VRAM).
        if (!ctx_set) opt.max_ctx = 262144;
        opt.kv_stream = 1;
        if (!kv_set) opt.kv_bits = 16;
        if (!cache_g_set) opt.kv_cache_g = 2048;
        return true;
    }
    if (name == "ram32") {
        // 32 GiB host RAM: don't mlock the 20.3 GiB PLE table and keep KV in VRAM (zero pinned host KV).
        opt.lock_ple = false;
        opt.kv_stream = 0;
        if (!ctx_set) opt.max_ctx = 65536;
        if (!kv_set) opt.kv_bits = 8;
        return true;
    }
    return false;
}

struct RawBytes {
    std::unique_ptr<uint8_t[]> ptr;
    size_t sz = 0;
    void alloc(size_t n) { ptr = n ? std::unique_ptr<uint8_t[]>(new uint8_t[n]) : nullptr; sz = n; }
    uint8_t* data() { return ptr.get(); }
    const uint8_t* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};
using KVBlockPtr = std::shared_ptr<const RawBytes>;

struct HostSnapshot {
    static constexpr int BLK_TOK = 4096;
    int pos = 0;
    int rope_delta = 0;
    bool kv8 = false;
    bool has_mtp = false;
    int blk_tok = BLK_TOK;
    int n_qsa = 0;
    std::vector<int> tokens;
    std::vector<float> state;       // GDN conv[0], conv[1], rec + PLE state (~66 MB)
    std::vector<float> last_res;    // b_.res[0] (8192 floats = 32 KB)
    std::vector<KVBlockPtr> kv_blocks; // [pos / blk_tok], each in exact .blk layer-major format (may be null if on SSD)
    RawBytes kv_tail;               // remainder [n_blk*blk_tok .. pos) + open-group tails across all n_qsa layers
    size_t bytes_meta() const {
        return state.size() * 4 + last_res.size() * 4 + kv_tail.size() + tokens.size() * 4;
    }
    size_t bytes() const {
        size_t total = bytes_meta();
        for (const auto& b : kv_blocks) if (b) total += b->size();
        return total;
    }
};

class Model {
public:
    Model(const std::string& pack_path, const ModelOptions& opt);
    ~Model();
    // Run one token at position pos (positions must be fed in order from 0). Returns argmax; logits() on host.
    int step(int token, int pos);
    const std::vector<float>& logits();
    double upload_seconds() const { return upload_s_; }
    int vocab() const { return vocab_; }
    bool kv_int8() const { return kv8_; }
    bool kv_stream() const { return kv_stream_; }
    bool kvbits() const { return kvbits_active_; }
    void reset();
    void dump_qsa_kv(const std::string& path, int max_tok = -1) const;
    int pos() const { return (int)tokens_.size(); }
    const std::vector<int>& tokens() const { return tokens_; }
    // Recurrent-state checkpoint (GDN state + conv, PLE conv state; ~67 MB of device copies). The attention caches
    // are position-indexed, so restore(slot) rewinds the model to the checkpoint's position exactly.
    // Top-64 (value desc) of the last step's logits (batch=false) or of the last step_batch's first M rows.
    // Returns pinned host arrays of M*64 values / ids, valid until the next call.
    void topk(bool batch, int M, const float** vals, const int** ids);
    void snapshot(int slot);
    void restore(int slot);
    int snapshot_pos(int slot) const { return slot < (int)snaps_.size() ? snaps_[slot].pos : -1; }
    // Full host-RAM checkpoint (recurrent state + QSA/MTP KV caches for [0..pos)). Zero VRAM cost.
    // slot >= 0 builds it for snapshot(slot)'s position instead of the live one: the KV below that position is
    // append-only, and snapshot() also keeps the parts decode overwrites (QSA tails, last residual), so the
    // server can save the prompt's state after the reply has gone out.
    HostSnapshot save_host(int slot = -1, const std::vector<bool>& need_block = {}, int blk_tok = HostSnapshot::BLK_TOK) const;
    void restore_host(const HostSnapshot& snap, int skip_kv_blocks = 0);
    // Vision input hooks: override embed_tokens for IMAGE_TOKEN_ID (248056) and supply 3D mRoPE positions.
    static constexpr int IMAGE_TOKEN_ID = 248056;
    void set_vision_input(const float* img_embeds, int n_img_tokens, const int* pos3, int n_pos3, int rope_delta);
    void clear_vision_input();
    // 5060M prefill offload dynamic-swap controls (no-op if SCORIA_5060M_LAYERS is not set)
    void suspend_5060m(int k = 3);
    void resume_5060m();
    void seek(int pos);   // timing only: jump ahead, filling the attention caches with pseudo-random values
    void print_profile() const;   // SCORIA_PROFILE=1: per-stage GPU time from events captured into the graph
    // Run M (1..MMAX) tokens at positions pos0 .. pos0+M-1 in one step (weights read once for all M). Writes the
    // argmax of every position to out[M]; batch_logits(m) gives position m's logits. Bit-identical to M step() calls.
    static constexpr int MMAX = 8;
    static constexpr int PMAX = 1024;
    void step_batch(const int* tokens, int M, int pos0, int* out);
    const std::vector<float>& batch_logits(int m);
    // Chunked prefill for n (1..prefill_max()) tokens at pos0..pos0+n-1 using WMMA GEMMs, grouped MoE, and chunked GDN.
    // Copies the last token's residual into b_.res[0] (for MTP). If want_logits, computes lm_head on the last token
    // into logits_d_ (readable via logits() / topk(false, 1, ...)) and returns its argmax; else returns -1.
    // prompt_len / from: the whole prompt's length and where this prefill starts (cold 5060M-offloaded prompts take
    // sub-chunk-sized calls; 0 = unknown)
    int prefill_max(int prompt_len = 0, int from = 0);
    int prefill_chunk(const int* tokens, int n, int pos0, bool want_logits = true, int prompt_len = 0);
    // Feed M (1..MMAX) pairs (pf_.res[row0..row0+M-1], tokens[0..M-1]) into MTP at positions pos0..pos0+M-1.
    int mtp_prefill_from_pf(int row0, const int* tokens, int M, int pos0);
    // Chunked MTP KV-cache prefill for n (1..prefill_max()) pairs (pf_.res[row0..row0+n-1], tokens[0..n-1])
    // at MTP positions pos0..pos0+n-1. Populates mtp_->qc (K, V, Ik, tail) using WMMA GEMMs without syncing;
    // skips unused QSA attention, MoE, and draft head. Overwrites pf_->res (caller must have finished reading it).
    void mtp_prefill_chunk(int row0, const int* tokens, int n, int pos0);
    // Speculative verify: step_batch that also keeps every token's recurrent state (M <= spec_max); commit(a) then
    // keeps tokens 0..a of the window (state and history), dropping the rest.
    void step_verify(const int* tokens, int M, int pos0, int* out);
    void commit(int a);
    // MTP draft over M (hidden row, next token) pairs at MTP positions pos0 .. pos0+M-1 (a pair (h_p, x_{p+1}) sits
    // at p+1). Hidden rows: from_main = rows row0.. of the last step_batch / step_verify, else the last MTP output
    // row (chaining). Returns the draft token for the position after the last pair.
    int mtp_draft(bool from_main, int row0, const int* tokens, int M, int pos0, bool want_topk = false);
    // greedy drafts for a verify round in one graph: the catch-up over M committed tokens (pairs with the main
    // model's rows 0..M-1, positions pos0..) and then k - 1 chained drafts fed on the device. drafts[0..k-1].
    void mtp_chain(const int* tokens, int M, int pos0, int k, int* drafts);
    // after mtp_draft(..., want_topk = true): the draft head's top 64 (values desc, vocabulary ids) for the last pair
    void mtp_topk(const float** vals, const int** ids) const { *vals = mtk_hv_; *ids = mtk_id_.data(); }
    bool has_mtp() const { return mtp_ != nullptr; }
    bool has_dflash() const { return dflash_ != nullptr; }
    void dflash_reset();
    void dflash_feed_prefill();
    void dflash_draft(int n_ctx, int ctx_pos0, int anchor_tok, int anchor_pos, int* out_tok, float* out_prob);
    void warmup();   // capture the batch / verify / MTP graphs now (leaves the model reset)
    int draft_vocab_size() const { return (int)dvocab_.size(); }

private:
    struct Mat { const int8_t* codes; const __half* scales; int N, K; };
    struct Q6Mat { const uint8_t* codes; const uint8_t* hbits; const __half* scales; int N, K; };
    struct LayerW;
    void gemv(const Mat& m, const float* x, float* y);
    void gemv_q6(const Q6Mat& m, const float* x, float* y);
    void gemv_head(const float* x, float* y);
    Mat mat(const std::string& name) const;
    Mat hcup(const std::string& name) const;   // i8g64 or f16 (scales == nullptr)
    _Float16* hc_f16_t(const Tensor& t) const;   // f16 hc down weights -> device [8192][272]
    Mat fmat(const std::vector<std::string>& names) const;   // fused upload group as one matrix
    const float* f32(const std::string& name) const;
    const void* raw(const std::string& name) const;
    void ple_embed(int pos);
    void enqueue(int parity);   // the whole decode step on st_ (graph-capturable)
    struct Batch;
    void alloc_batch(Batch& B);
    struct PrefillBuf;
    struct KVBitsState;
    void alloc_prefill();
    void gemm_pf(const Mat& m, const float* x, int xs, float* y, int ys, int M);
    void hc_mix_pf(int M, bool& pending, const int8_t* dc, const __half* ds, const Mat& up, const float* g, int r0 = 0);
    void enqueue_batch(int M, int parity0, bool keep);   // M-token step on st_ (graph-capturable)
    void enqueue_mtp(int M, bool topk, bool staged = true);
    void hc_mix_b(Batch& B, int M, int n_mix, int& mix_i, bool& pending, const int8_t* dc, const __half* ds,
                  const Mat& up, const float* g);
    void layer_b(LayerW* w, Batch& B, int M, int parity0, int n_mix, int& mix_i, bool& pending, bool keep, int gi, int tap_idx = -1);
    void run_graph(std::map<int, hipGraphExec_t>& cache, int key, const std::function<void()>& fn);
    void load_mtp();
    void gemv_m(const Mat& m, const float* x, int xs, float* y, int ys, int M);
    void gemv_m_q6(const Q6Mat& m, const float* x, int xs, float* y, int ys, int M);
    void gemv_m_head(const float* x, int xs, float* y, int ys, int M);
    void ple_embed_to(int pos, float* dst, int seg = -1);

    Pack pack_;
    ModelOptions opt_;
    hipStream_t st_ = nullptr;
    // commit() copies the kept token's recurrent state on cst_ (lowest priority, 1 block per buffer), overlapping the
    // MTP drafts that follow on st_ (they never touch that state); every other entry point waits for it first
    // (join_commit; by then the copy has normally finished). Code round, k=3: chain 1.23 -> 1.16 ms, ~+0.8% tok/s.
    hipStream_t cst_ = nullptr;
    hipEvent_t ev_vdone_ = nullptr, ev_commit_ = nullptr;
    mutable bool commit_pending_ = false;
    bool commit_async_ = true;   // SCORIA_COMMIT_SYNC=1: copy on st_ as before (A/B)
    int commit_g_ = 1;           // blocks per state buffer for the async copy (SCORIA_COMMIT_G); more blocks crowd out the drafts
    void join_commit() const;
    double upload_s_ = 0;
    int vocab_ = 0, n_layers_ = 0;
    std::vector<std::string> layer_types_;
    std::vector<LayerW*> L_;
    // host-side PLE
    std::vector<int64_t> ple_mult_, ple_off_, ple_size_;
    std::vector<int> tokens_;
    int eos_ = 0;
    // device buffers
    float *res_ = nullptr, *mixed_ = nullptr, *inject_ = nullptr, *blk_ = nullptr, *tmp_ = nullptr, *tmp2_ = nullptr;
    float *logits_d_ = nullptr, *gam_all_ = nullptr;
    void* hc_acc_ = nullptr;
    float *emb_h_ = nullptr, *emb_d_ = nullptr;  // pinned host staging + device (token embedding / PLE rows)
    float *ple_key_ = nullptr, *ple_val_ = nullptr, *ple_state_ = nullptr;
    int *ids_ = nullptr, *argmax_d_ = nullptr;
    float *w_ = nullptr, *sgate_ = nullptr, *rlogits_ = nullptr, *ey_ = nullptr;
    __half *xh_ = nullptr, *eh_ = nullptr;
    float* inv_freq_ = nullptr;
    // qsa scratch
    float *qf_ = nullptr, *qgate_ = nullptr, *iq_ = nullptr, *score_ = nullptr, *pm_ = nullptr, *pl_ = nullptr,
          *pacc_ = nullptr;
    int *selg_ = nullptr, *nsel_ = nullptr;
    // final mixer (padded copy of the down matrix to the 272-wide layout)
    int8_t* fin_codes_ = nullptr;
    __half* fin_scales_ = nullptr;
    float *emb_pin_ = nullptr, *ple_pin_ = nullptr, *ple_dev_ = nullptr;   // pinned host staging, read by the graph's first copies
    int *pos_pin_ = nullptr, *out_pin_ = nullptr, *pos_d_ = nullptr;
    int rope_delta_ = 0;
    int* rope_delta_d_ = nullptr;
    std::vector<float> vis_embeds_;
    std::vector<int> vis_pos3_;
    int vis_cursor_ = 0;
    bool use_graph_ = true;
    hipGraphExec_t graph_[2] = {nullptr, nullptr};
    bool has_ple_ = false;
    bool moe_old_ = false;
    bool moe_per_token_ = false;   // SCORIA_MOE_PER_TOKEN=1: batch step runs the MoE per token (A/B)
    FILE* ids_dump_ = nullptr;
    int* ids_pin_ = nullptr;
    bool kv8_ = true;
    bool kvbits_active_ = false;
    std::unique_ptr<KVBitsState> kb_;
    bool kv_stream_ = false;
    int kv_cache_g_ = 8192;   // GPU hot-group cache per QSA layer (power of 2; 8192 = 32K tokens)
    int* route_cnt_ = nullptr;
    float* gdn_ssq_ = nullptr;
    int* gdn_cnt_ = nullptr;
    // profiling
    bool prof_ = false;
    std::vector<hipEvent_t> pev_;
    std::vector<const char*> plab_;
    int pn_ = 0, psteps_ = 0;
    std::map<std::string, double> psum_;
    std::map<std::string, int> pcnt_;
    void mark(const char* label);
    volatile int* pflag_ = nullptr;   // host-released gate so each profiled layer runs without launch gaps
    int pgate_ = 0;
    std::vector<float> logits_h_;
    bool logits_valid_ = false;
    bool dump_q_enabled_ = false;
    int dump_q_cap_ = 1024;
    int dump_q_pos0_ = 0;
    int dump_q_n_ = 0;
    std::vector<__half> dump_q_buf_; // [dump_q_cap_][10][16][256] when SCORIA_DUMP_KV_Q=1
    // batch step state (per-token slices; token m at base + m * stride)
    struct Batch {
        bool ok = false;
        float *res, *mixed, *inject, *blk, *tmp, *tmp2, *logits, *emb, *ple_dev, *ple_key, *ple_val, *w, *sgate,
              *rlogits;
        void* acc;          // 3 hc::Acc per token
        int *ids, *pos, *argmax;
        __half* eh;
        float *emb_pin, *ple_pin;
        int *pos_pin, *out_pin;
    } b_{}, mb_{};
    PrefillBuf* pf_ = nullptr;
    // the MTP routed experts' VRAM, lent to long prefills (never read by the prefill): saved copy, dirty flag
    uint8_t* bor_ = nullptr;
    size_t bor_bytes_ = 0;
    size_t bor_used_ = 0;   // bytes of the region the borrowed set covers (the copy-back restores only these)
    void* bor_host_ = nullptr;
    bool bor_dirty_ = false;
    bool bor_full_ = false;        // the whole borrowed set was used (else only rows of its KV staging buffer)
    int bor_lo_ = 0, bor_hi_ = 0;  // staging rows [lo, hi) written since the last bor_restore()
    void bor_mark_stage(int r0, int r1);
    void bor_restore_async();   // enqueue MTP expert/stage restore on cst_ (overlapping subsequent work on st_)
    void bor_wait() const;      // wait on st_ for any in-flight cst_ restore before touching bor_
    void bor_restore();         // synchronous-on-st_ restore (bor_restore_async + bor_wait)
    hipEvent_t ev_bor_rel_ = nullptr, ev_bor_done_ = nullptr;
    mutable bool bor_restoring_ = false;
    int moe_t128_ = 2048;   // prefill calls of at least this many tokens use the BM=128 MoE kernels (SCORIA_PF_T128)
    std::unique_ptr<CudaStage> cuda_;
    std::unique_ptr<DFlash5060M> dflash_;
    uint16_t* df_taps_dev_ = nullptr;   // [MMAX * 5 * 2048] fp16 on XTX
    uint16_t* df_taps_pin_ = nullptr;   // [MMAX * 5 * 2048] fp16 pinned host (async D2H after layer 35)
    uint16_t* df_pf_dev_ = nullptr;     // [PMAX * 2048] fp16 scratch for prefill tap capture
    std::vector<uint16_t> df_pf_taps_;  // rolling last <= 2048 prompt tap rows [n * 5 * 2048] fp16
    int df_pf_pos0_ = 0, df_pf_count_ = 0;
    int df_tap_map_[64] = {};           // layer -> tap_idx (0..4) or -1
    int cuda_max_ctx_ = 32768;
    bool cuda_pipe_active_ = false;
    // speculative verify: per-token GDN state / conv slots per GDN layer (gi * spec_m_ + t) and PLE state slots
    int spec_m_ = 0, vpos0_ = -1, vM_ = 0;
    std::vector<uint16_t*> rslot_;
    std::vector<float*> cslot_, pslot_;
    uint16_t* rslot_arena_ = nullptr;
    size_t rslot_bytes_ = 0;
    std::vector<int> gdn_index_;   // layer -> GDN ordinal (or -1)
    // lm_head (i8g64 or q6g32)
    bool head_q6_ = false;
    Mat lm_head_{};
    Q6Mat lm_head_q6_{};
    // MTP
    LayerW* mtp_ = nullptr;
    Mat mtp_fe_{}, mtp_fh_{}, mtp_hc_up_{}, dhead_{};
    Q6Mat dhead_q6_{};
    float *mtp_we_ = nullptr, *mtp_wh_ = nullptr, *mtp_hc_gam_ = nullptr;
    int8_t* mtp_hc_codes_ = nullptr;
    __half* mtp_hc_scales_ = nullptr;
    std::vector<int> dvocab_;
    float *mtp_hin_ = nullptr, *mtp_en_ = nullptr, *mtp_hn_ = nullptr, *mtp_ye_ = nullptr, *mtp_yh_ = nullptr;
    int mtp_last_ = 0;
    std::map<int, hipGraphExec_t> mgraph_;
    float *mtk_pv_ = nullptr, *mtk_ov_ = nullptr, *mtk_hv_ = nullptr;
    int *mtk_pi_ = nullptr, *mtk_oi_ = nullptr, *mtk_hi_ = nullptr;
    std::vector<int> mtk_id_;
    uint16_t* dvemb_ = nullptr;          // bf16 input embeddings of the draft vocabulary (device)
    uint16_t* dvemb_host_ = nullptr;     // pinned mapped host backing when KVBits is active
    int *chain_pos_ = nullptr, *chain_pos_pin_ = nullptr, *chain_out_ = nullptr, *chain_out_pin_ = nullptr;
    float *tk_pv_ = nullptr, *tk_ov_ = nullptr, *tk_hv_ = nullptr;
    int *tk_pi_ = nullptr, *tk_oi_ = nullptr, *tk_hi_ = nullptr;
    struct Snap {
        int pos = -1, rope_delta = 0;
        bool host = false;
        std::vector<float*> bufs, tails;   // recurrent state; QSA/MTP tail per attention layer
        float* res = nullptr;              // b_.res[0] (hc::HD floats), when b_ is allocated
        bool has_res = false;
        __half *exact_k = nullptr, *exact_v = nullptr; // KVBits exact sink/window ring backup (~3.2 MiB)
    };
    std::vector<Snap> snaps_;
    std::vector<std::pair<float*, size_t>> state_bufs() const;   // every recurrent buffer and its float count
    std::map<int, hipGraphExec_t> bgraph_;   // key M * 2 + parity0
    std::vector<float> blogits_h_;
    int blogits_m_ = -1;
};

}  // namespace scoria
