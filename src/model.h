// Qwen4-35B-A3B decode engine, first assembly: one token per step, plain kernel launches on one stream
// (no persistent kernel yet). Correctness first: this is the baseline the fused megakernel must match.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "pack.h"

namespace scoria {

struct ModelOptions {
    int max_ctx = 8192;
    int kv_bits = 0;   // QSA K/V cache: 16 (fp16), 8 (int8, fp16 scale per 32 dims) or 0 = auto (fp16 when it fits
                       // in free VRAM after the weights, else int8). env SCORIA_KV overrides
    bool mtp = false;          // load the MTP layer and a draft head (speculative decoding)
    int spec_max = 0;          // largest verify window (1 + drafts) that keeps per-token states, <= MMAX
    std::string draft_vocab;   // MTP draft vocabulary file (Basalt format); empty = whole head
    bool lock_ple = false;     // after upload: page out the gpu-resident parts of the mmap and mlock the PLE table
                               // (decode looks up 16 random table rows per token; a page fault there costs ms)
    int n_slots = 1;           // concurrent decode slots (1..MMAX); > 1 enables step_concurrent()
};

struct HostSnapshot {
    int pos = 0;
    bool kv8 = false;
    bool has_mtp = false;
    std::vector<int> tokens;
    std::vector<float> state;       // GDN conv[0], conv[1], rec + PLE state (~66 MB)
    std::vector<float> last_res;    // b_.res[0] (8192 floats = 32 KB)
    std::vector<uint8_t> kv_blob;   // QSA (+ optional MTP) K/V/(Ks/Vs)/Ik/tail for [0 .. pos)
    size_t bytes() const {
        return state.size() * 4 + last_res.size() * 4 + kv_blob.size() + tokens.size() * 4;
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
    void reset();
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
    HostSnapshot save_host() const;
    void restore_host(const HostSnapshot& snap);
    void seek(int pos);   // timing only: jump ahead, filling the attention caches with pseudo-random values
    void print_profile() const;   // SCORIA_PROFILE=1: per-stage GPU time from events captured into the graph
    // Run M (1..MMAX) tokens at positions pos0 .. pos0+M-1 in one step (weights read once for all M). Writes the
    // argmax of every position to out[M]; batch_logits(m) gives position m's logits. Bit-identical to M step() calls.
    static constexpr int MMAX = 8;
    static constexpr int PMAX = 1024;
    void step_batch(const int* tokens, int M, int pos0, int* out);
    const std::vector<float>& batch_logits(int m);
    // Multi-slot concurrent decode: step B (1..MMAX) independent active slots in one batched forward pass.
    // Reads dense, MoE, and lm_head weights ONCE for all B slots. topk(true, B, ...) samples each slot independently.
    int n_slots() const { return (int)slots_.size(); }
    int cur_slot() const { return cur_slot_; }
    void select_slot(int s);
    void step_concurrent(const int* slot_ids, const int* tokens, int B, int* out_argmax);
    // Chunked prefill for n (1..prefill_max()) tokens at pos0..pos0+n-1 using WMMA GEMMs, grouped MoE, and chunked GDN.
    // Copies the last token's residual into b_.res[0] (for MTP). If want_logits, computes lm_head on the last token
    // into logits_d_ (readable via logits() / topk(false, 1, ...)) and returns its argmax; else returns -1.
    int prefill_max();
    int prefill_chunk(const int* tokens, int n, int pos0, bool want_logits = true);
    // Feed M (1..MMAX) pairs (pf_.res[row0..row0+M-1], tokens[0..M-1]) into MTP at positions pos0..pos0+M-1.
    int mtp_prefill_from_pf(int row0, const int* tokens, int M, int pos0);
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
    void warmup();   // capture the batch / verify / MTP graphs now (leaves the model reset)
    int draft_vocab_size() const { return (int)dvocab_.size(); }

private:
    struct Mat { const int8_t* codes; const __half* scales; int N, K; };
    struct LayerW;
    void gemv(const Mat& m, const float* x, float* y);
    Mat mat(const std::string& name) const;
    Mat fmat(const std::vector<std::string>& names) const;   // fused upload group as one matrix
    const float* f32(const std::string& name) const;
    const void* raw(const std::string& name) const;
    void ple_embed(int pos);
    void enqueue(int parity);   // the whole decode step on st_ (graph-capturable)
    struct Batch;
    void alloc_batch(Batch& B);
    struct PrefillBuf;
    void alloc_prefill();
    void gemm_pf(const Mat& m, const float* x, int xs, float* y, int ys, int M);
    void hc_mix_pf(int M, bool& pending, const int8_t* dc, const __half* ds, const Mat& up, const float* g);
    void enqueue_batch(int M, int parity0, bool keep);   // M-token step on st_ (graph-capturable)
    void enqueue_mtp(int M, bool topk, bool staged = true);
    void hc_mix_b(Batch& B, int M, int n_mix, int& mix_i, bool& pending, const int8_t* dc, const __half* ds,
                  const Mat& up, const float* g);
    void layer_b(LayerW* w, Batch& B, int M, int parity0, int n_mix, int& mix_i, bool& pending, bool keep, int gi,
                 const int* slot_ids = nullptr, const int* parities = nullptr, int qi = -1);
    void run_graph(std::map<int, hipGraphExec_t>& cache, int key, const std::function<void()>& fn);
    void load_mtp();
    void gemv_m(const Mat& m, const float* x, int xs, float* y, int ys, int M);
    void ple_embed_to(int pos, float* dst, int seg = -1, const std::vector<int>* toks = nullptr);

    Pack pack_;
    ModelOptions opt_;
    hipStream_t st_ = nullptr;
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
    bool use_graph_ = true;
    hipGraphExec_t graph_[2] = {nullptr, nullptr};
    bool has_ple_ = false;
    bool moe_old_ = false;
    bool moe_per_token_ = false;   // SCORIA_MOE_PER_TOKEN=1: batch step runs the MoE per token (A/B)
    FILE* ids_dump_ = nullptr;
    int* ids_pin_ = nullptr;
    bool kv8_ = true;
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
    // speculative verify: per-token GDN state / conv slots per GDN layer (gi * spec_m_ + t) and PLE state slots
    int spec_m_ = 0, vpos0_ = -1, vM_ = 0;
    std::vector<float*> rslot_, cslot_, pslot_;
    std::vector<int> gdn_index_;   // layer -> GDN ordinal (or -1)
    std::vector<int> qsa_index_;   // layer -> QSA ordinal (or -1)
    struct SlotState;
    std::vector<SlotState*> slots_;
    int cur_slot_ = 0;
    // MTP
    LayerW* mtp_ = nullptr;
    Mat mtp_fe_{}, mtp_fh_{}, mtp_hc_up_{}, dhead_{};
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
    int *chain_pos_ = nullptr, *chain_pos_pin_ = nullptr, *chain_out_ = nullptr, *chain_out_pin_ = nullptr;
    float *tk_pv_ = nullptr, *tk_ov_ = nullptr, *tk_hv_ = nullptr;
    int *tk_pi_ = nullptr, *tk_oi_ = nullptr, *tk_hi_ = nullptr;
    struct Snap { int pos = -1; std::vector<float*> bufs; };
    std::vector<Snap> snaps_;
    std::vector<std::pair<float*, size_t>> state_bufs() const;   // every recurrent buffer and its float count
    std::map<int, hipGraphExec_t> bgraph_;   // key M * 2 + parity0
    std::vector<float> blogits_h_;
    int blogits_m_ = -1;
};

}  // namespace scoria
