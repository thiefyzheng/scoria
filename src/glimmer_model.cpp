#include "glimmer_graph.h"
#include "glimmer_model.h"
#include "gguf_loader.h"
#include "kernels/gemv.h"
#include "kernels/gemv_m.h"
#include "kernels/glimmer.h"
#include "kernels/sample.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "nlohmann/json.hpp"

namespace scoria {

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

void glimmer_top64(float* logits, int rows, int vocab, float* scratch, int ff,
                   float* values, int* ids, hipStream_t stream) {
    using namespace sample;
    if (vocab > TK_PARTS * TK_SORT || vocab < 2 * TK || ff < TK_SORT || !values)
        throw std::runtime_error("invalid Glimmer top-64 dimensions");
    int* partial_ids = reinterpret_cast<int*>(scratch + (size_t)rows * TK_SORT);
    int* final_ids = reinterpret_cast<int*>(logits + (size_t)rows * TK);
    topk_part<<<dim3(TK_PARTS, rows), 1024, 0, stream>>>(logits, vocab, vocab, scratch, partial_ids);
    topk_merge<<<rows, 1024, 0, stream>>>(scratch, partial_ids, logits, final_ids);
    HIPCHECK(hipMemcpyAsync(values, logits, rows * TK * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIPCHECK(hipMemcpyAsync(ids, final_ids, rows * TK * sizeof(int), hipMemcpyDeviceToHost, stream));
}

namespace {

glimmer::Mat make_mat(const Pack& pk, const std::string& name) {
    const Tensor& t = pk.t(name);
    glimmer::Mat m;
    m.N = (int)t.shape[0];
    m.K = (int)t.shape[1];
    m.c = static_cast<const uint8_t*>(t.part("codes").dev);
    if (t.enc == "q4k") {
        m.fmt = glimmer::MF_Q4K;
        m.hd = static_cast<const uint8_t*>(t.part("hdr").dev);
    } else if (t.enc == "q5k") {
        m.fmt = glimmer::MF_Q5K;
        m.hd = static_cast<const uint8_t*>(t.part("hdr").dev);
        m.hb = static_cast<const uint8_t*>(t.part("hbits").dev);
    } else if (t.enc == "q6k") {
        m.fmt = glimmer::MF_Q6K;
        m.hd = static_cast<const uint8_t*>(t.part("hdr").dev);
        m.hb = static_cast<const uint8_t*>(t.part("hbits").dev);
        m.d  = static_cast<const __half*>(t.part("d").dev);
    } else if (t.enc == "i8g64") {
        m.fmt = glimmer::MF_I8G64;
        m.d  = static_cast<const __half*>(t.part("scales").dev);
    } else {
        throw std::runtime_error("GlimmerModel: unsupported matrix enc " + t.enc + " for " + name);
    }
    return m;
}

glimmer::Mat make_fused_mat(const Pack& pk, const std::vector<std::string>& names) {
    glimmer::Mat m = make_mat(pk, names[0]);
    for (size_t i = 1; i < names.size(); ++i) {
        const Tensor& t = pk.t(names[i]);
        m.N += (int)t.shape[0];
    }
    return m;
}

}  // namespace

struct GlimmerModel::Impl {
    Pack pack;
    GlimmerOptions opt;
    hipStream_t st = nullptr;
    hipEvent_t emb_uploaded = nullptr;
    bool upload_pending = false;

    enum ProfStage : int {
        PS_EMB = 0, PS_CAPTURE, PS_QKVG, PS_QK_ROPE_KV,
        PS_ATTN_SWA, PS_ATTN_GLOBAL, PS_O_POST,
        PS_FFN_GU, PS_SWIGLU, PS_FFN_DOWN_POST,
        PS_COUNT
    };
    struct ProfRec { hipEvent_t a, b; int stage; };
    struct ProfChunk { int pos0 = 0, M = 0; double host_deq_ms = 0.0; double ms[PS_COUNT] = {}; };
    bool prof_enabled = false;
    bool prof_verify = false;
    std::vector<hipEvent_t> prof_pool;
    std::vector<ProfRec> prof_recs;
    std::vector<ProfChunk> prof_chunks;
    size_t prof_ev_idx = 0;

    hipEvent_t prof_next_event() {
        if (prof_ev_idx >= prof_pool.size()) {
            hipEvent_t ev = nullptr;
            HIPCHECK(hipEventCreate(&ev));
            prof_pool.push_back(ev);
        }
        return prof_pool[prof_ev_idx++];
    }
    hipEvent_t prof_begin(int stage, bool active) {
        if (!active) return nullptr;
        hipEvent_t a = prof_next_event();
        HIPCHECK(hipEventRecord(a, st));
        return a;
    }
    void prof_end(hipEvent_t a, int stage, bool active) {
        if (!active) return;
        hipEvent_t b = prof_next_event();
        HIPCHECK(hipEventRecord(b, st));
        prof_recs.push_back({a, b, stage});
    }
    void prof_report() const {
        if (prof_chunks.empty()) return;
        static const char* names[PS_COUNT] = {
            "emb_h2d_norm", "capture", "qkvg", "qk_rope_kv",
            "attn_swa", "attn_global", "o_post",
            "ffn_gu", "swiglu", "ffn_down_post"
        };
        double tot[PS_COUNT] = {}, early[PS_COUNT] = {}, late[PS_COUNT] = {};
        double tot_deq = 0.0, early_deq = 0.0, late_deq = 0.0;
        const size_t nc = prof_chunks.size();
        const size_t k = std::min<size_t>(4, nc);
        for (size_t i = 0; i < nc; ++i) {
            tot_deq += prof_chunks[i].host_deq_ms;
            if (i < k) early_deq += prof_chunks[i].host_deq_ms;
            if (i + k >= nc) late_deq += prof_chunks[i].host_deq_ms;
            for (int s = 0; s < PS_COUNT; ++s) {
                tot[s] += prof_chunks[i].ms[s];
                if (i < k) early[s] += prof_chunks[i].ms[s];
                if (i + k >= nc) late[s] += prof_chunks[i].ms[s];
            }
        }
        double sum_all = 0.0, sum_early = 0.0, sum_late = 0.0;
        for (int s = 0; s < PS_COUNT; ++s) {
            sum_all += tot[s]; sum_early += early[s]; sum_late += late[s];
        }
        fprintf(stderr, "\n=== Glimmer %s profile (%zu chunks, GPU total %.2f ms, host dequant %.2f ms) ===\n",
                prof_verify ? "verify" : "prefill", nc, sum_all, tot_deq);
        fprintf(stderr, "%-14s %10s %7s | %10s %10s\n", "stage", "total_ms", "pct", "early4_ms", "late4_ms");
        for (int s = 0; s < PS_COUNT; ++s) {
            fprintf(stderr, "%-14s %10.2f %6.2f%% | %10.2f %10.2f\n",
                    names[s], tot[s], sum_all > 0.0 ? (100.0 * tot[s] / sum_all) : 0.0,
                    early[s] / k, late[s] / k);
        }
        fprintf(stderr, "%-14s %10.2f %6.2f%% | %10.2f %10.2f\n",
                "TOTAL_GPU", sum_all, 100.0, sum_early / k, sum_late / k);
        fprintf(stderr, "%-14s %10.2f         | %10.2f %10.2f\n",
                "host_dequant", tot_deq, early_deq / k, late_deq / k);
    }

    int n_layers = 52, H = 6656, FF = 19968, n_head = 32, n_kv = 2, hd = 128;
    int swa = 2048, vocab = 202048, emb_ggml_type = 12;
    float rope_theta = 500000.f, rms_eps = 1e-5f, post_norm_eps = 1e-8f;
    float logit_scale = 1.f, softcap = 20.f;
    std::vector<bool> is_swa;

    const uint8_t* emb_host = nullptr;
    size_t emb_row_bytes = 0;

    struct Layer {
        const float* attn_norm = nullptr;
        const float* attn_post_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* ffn_norm = nullptr;
        const float* ffn_post_norm = nullptr;

        bool fused_qkvg = false;
        glimmer::Mat qkvg;
        glimmer::Mat q, k, v, gate;
        glimmer::Mat o;

        bool fused_gu = false;
        glimmer::Mat gu;
        glimmer::Mat ffn_gate, ffn_up;
        glimmer::Mat ffn_down;

        __half* k_cache = nullptr;
        __half* v_cache = nullptr;
        int8_t* k_cache8 = nullptr;
        int8_t* v_cache8 = nullptr;
        __half* k_scale = nullptr;
        __half* v_scale = nullptr;
        int kv_slots = 0;
        size_t slot_kv_stride = 0;
        size_t slot_sc_stride = 0;
    };
    std::vector<Layer> layers;
    const float* output_norm = nullptr;
    glimmer::Mat lm_head;

    // Device scratch buffers (sized for max_batch = max(opt.prefill_chunk, 16))
    int max_M = 256;
    bool use_arena = false;
    void* work_d = nullptr;
    size_t work_bytes = 0;
    _Float16* norm_h_d = nullptr;
    _Float16* ffn_norm_h_d = nullptr;
    _Float16* ffn_mid_h_d = nullptr;
    _Float16* packed_d = nullptr;
    float* h_emb_pinned = nullptr;
    float* res_d = nullptr;        // [max_M, H]
    float* norm_d = nullptr;       // [max_M, H]
    float* qkvg_d = nullptr;       // [max_M, 2*n_head*hd + 2*n_kv*hd]
    float* q_rot_d = nullptr;      // [max_M, n_head*hd]
    float* attn_out_d = nullptr;   // [max_M, n_head*hd]
    float* o_out_d = nullptr;      // [max_M, H]
    float* ffn_gu_d = nullptr;     // [max_M, 2*FF] (or [legacy_ff_rows, 2*FF] in arena)
    float* ffn_mid_d = nullptr;    // [max_M, FF]   (or [legacy_ff_rows, FF] in arena)
    float* logits_d = nullptr;     // [16, vocab] (1 for decode/prefill, up to 16 for verify)
    glimmer::h2_t* xh_d = nullptr; // [max(H, FF)/2]
    float* xs_d = nullptr;         // [max(H, FF)/32]
    static constexpr int P3_MAX_PARTS = 96;
    static constexpr int verify_splits = P3_MAX_PARTS;
    static constexpr int pf_part_rows = 4096;
    static constexpr int legacy_ff_rows = 256;
    bool verify_shared = true;
    int global_verify_splits = verify_splits;
    int pf_bqt = 8;
    bool pf_split = true;
    int pf_group = 8;
    float* part_m_d = nullptr;     // [part_cap * n_head]
    float* part_l_d = nullptr;     // [part_cap * n_head]
    float* part_o_d = nullptr;     // [part_cap * n_head * hd]
    int* argmax_d = nullptr;       // [max_M]
    int* slot_ids_d = nullptr;     // [max_M]
    int* positions_d = nullptr;    // [max_M]
    bool kv_int8 = false;
    __half* kv_pool_d = nullptr;
    int8_t* kv_pool8_d = nullptr;
    __half* kv_scale_d = nullptr;

    static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

    int choose_pf_splits(int M, int bqt, int kv_len, bool sliding) const {
        if (sliding || !pf_split || kv_len < 4096) return 1;
        const int qblocks = (M + bqt - 1) / bqt;
        const int base_ctas = n_kv * qblocks;
        const int part_cap = use_arena ? pf_part_rows : (16 * verify_splits);
        const int scratch_limit = std::max(1, part_cap / M);
        const int work_limit = std::max(1, kv_len / 2048);
        int target_ctas = 192;
        if (kv_len >= 65536)  target_ctas = 384;
        if (kv_len >= 131072) target_ctas = 512;
        if (kv_len >= 245760) target_ctas = 1024;
        const int parallel_limit = (target_ctas + base_ctas - 1) / base_ctas;
        return std::max(1, std::min({P3_MAX_PARTS, scratch_limit, work_limit, parallel_limit}));
    }

    Impl(const std::string& path, const GlimmerOptions& o) : pack(path), opt(o) {
        HIPCHECK(hipStreamCreate(&st));
        HIPCHECK(hipEventCreateWithFlags(&emb_uploaded, hipEventDisableTiming));
        if (const char* pe = std::getenv("SCORIA_GLIMMER_PROFILE")) {
            prof_verify = std::string(pe) == "verify";
            prof_enabled = !prof_verify && (pe[0] != '\0' && pe[0] != '0');
        }
        if (const char* e = std::getenv("SCORIA_GLIMMER_VERIFY_SHARED"))
            verify_shared = (std::atoi(e) != 0);
        if (const char* e = std::getenv("SCORIA_GLIMMER_VERIFY_SPLITS"))
            global_verify_splits = std::max(1, std::min(verify_splits, std::atoi(e)));
        if (const char* e = std::getenv("SCORIA_GLIMMER_PF_BQT")) {
            const int v = std::atoi(e);
            if (v == 2 || v == 4 || v == 8 || v == 16) pf_bqt = v;
        }
        if (const char* e = std::getenv("SCORIA_GLIMMER_PF_SPLIT"))
            pf_split = (std::atoi(e) != 0);
        if (const char* e = std::getenv("SCORIA_GLIMMER_PF_GROUP")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 64) pf_group = v;
        }
        auto cfg = nlohmann::json::parse(pack.config_json());
        auto tc = cfg.at("text_config");
        n_layers      = tc.at("num_hidden_layers").get<int>();
        H             = tc.at("hidden_size").get<int>();
        FF            = tc.at("intermediate_size").get<int>();
        n_head        = tc.at("num_attention_heads").get<int>();
        n_kv          = tc.at("num_key_value_heads").get<int>();
        hd            = tc.at("head_dim").get<int>();
        swa           = tc.at("sliding_window").get<int>();
        vocab         = tc.at("vocab_size").get<int>();
        rope_theta    = (float)tc.at("rope_theta").get<double>();
        rms_eps       = (float)tc.at("rms_norm_eps").get<double>();
        logit_scale   = (float)tc.at("logit_scale").get<double>();
        softcap       = (float)tc.at("final_logit_softcapping").get<double>();
        emb_ggml_type = tc.at("emb_ggml_type").get<int>();
        is_swa        = tc.at("swa_pattern").get<std::vector<bool>>();

        // Build fuse groups for layers where Q/K/V/gate or ffn_gate/ffn_up share the same enc
        std::vector<std::vector<std::string>> fuse;
        layers.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            const std::string e_q = pack.t(P + "q_proj").enc;
            if (e_q == pack.t(P + "k_proj").enc && e_q == pack.t(P + "v_proj").enc && e_q == pack.t(P + "gate_proj").enc) {
                layers[l].fused_qkvg = true;
                fuse.push_back({P + "q_proj", P + "k_proj", P + "v_proj", P + "gate_proj"});
            }
            if (pack.t(P + "ffn_gate").enc == pack.t(P + "ffn_up").enc) {
                layers[l].fused_gu = true;
                fuse.push_back({P + "ffn_gate", P + "ffn_up"});
            }
        }

        upload_s = pack.upload(nullptr, fuse);
        size_t dropped = pack.pageout_gpu_files();
        fprintf(stderr, "Glimmer 1.5: %d layers (H=%d, FF=%d, %dQ/%dKV, SWA=%d), token_embd on host RAM (paged out %.1f GiB)\n",
                n_layers, H, FF, n_head, n_kv, swa, dropped / 1073741824.0);

        emb_host = pack.t("embed_tokens.weight").part("data").host;
        emb_row_bytes = gguf_row_bytes(emb_ggml_type, H);

        // The entire batch writes KV before the first query reads its window.
        use_arena = (opt.max_slots == 1);
        int chunk_cfg = opt.prefill_chunk;
        if (chunk_cfg == 256 && opt.max_slots == 1 && opt.max_ctx <= 262144) {
            chunk_cfg = 1024;
        } else if (chunk_cfg == 256 && opt.max_ctx <= 524288) {
            chunk_cfg = 512;
        }
        if (const char* e = std::getenv("SCORIA_GLIMMER_CHUNK")) {
            const int v = std::atoi(e);
            if (v >= 16 && v <= 1024) chunk_cfg = v;
        }
        max_M = std::max({chunk_cfg, opt.max_slots, 16});
        const int capacity = swa + max_M + (opt.max_slots == 1 ? glimmer::rewind_guard : 0);
        // Bind layer pointers
        size_t swa_kv_elems = 0;
        size_t glob_kv_elems = 0;
        for (int l = 0; l < n_layers; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.attn_norm      = static_cast<const float*>(pack.t(P + "attn_norm").part("data").dev);
            L.attn_post_norm = static_cast<const float*>(pack.t(P + "attn_post_norm").part("data").dev);
            L.q_norm         = static_cast<const float*>(pack.t(P + "q_norm").part("data").dev);
            L.k_norm         = static_cast<const float*>(pack.t(P + "k_norm").part("data").dev);
            L.ffn_norm       = static_cast<const float*>(pack.t(P + "ffn_norm").part("data").dev);
            L.ffn_post_norm  = static_cast<const float*>(pack.t(P + "ffn_post_norm").part("data").dev);
            if (L.fused_qkvg) {
                L.qkvg = make_fused_mat(pack, {P + "q_proj", P + "k_proj", P + "v_proj", P + "gate_proj"});
            } else {
                L.q    = make_mat(pack, P + "q_proj");
                L.k    = make_mat(pack, P + "k_proj");
                L.v    = make_mat(pack, P + "v_proj");
                L.gate = make_mat(pack, P + "gate_proj");
            }
            L.o = make_mat(pack, P + "o_proj");
            if (L.fused_gu) {
                L.gu = make_fused_mat(pack, {P + "ffn_gate", P + "ffn_up"});
            } else {
                L.ffn_gate = make_mat(pack, P + "ffn_gate");
                L.ffn_up   = make_mat(pack, P + "ffn_up");
            }
            L.ffn_down = make_mat(pack, P + "ffn_down");
            L.kv_slots = is_swa[l] ? capacity : opt.max_ctx;
            L.slot_kv_stride = (size_t)L.kv_slots * n_kv * hd;
            L.slot_sc_stride = L.slot_kv_stride >> 5;
            const size_t layer_elems = (size_t)opt.max_slots * L.slot_kv_stride * 2;
            if (is_swa[l]) swa_kv_elems += layer_elems;
            else           glob_kv_elems += layer_elems;
        }
        output_norm = static_cast<const float*>(pack.t("output_norm").part("data").dev);
        lm_head     = make_mat(pack, "lm_head");

        int kv_bits = opt.kv_bits;
        if (const char* ekv = std::getenv("SCORIA_KV")) kv_bits = std::atoi(ekv);
        if (kv_bits != 0 && kv_bits != 8 && kv_bits != 16)
            throw std::runtime_error("GlimmerOptions::kv_bits must be 0, 8, or 16");
        if (kv_bits == 0) {
            size_t vfree = 0, vtot = 0;
            HIPCHECK(hipMemGetInfo(&vfree, &vtot));
            const size_t fp16_bytes = (swa_kv_elems + glob_kv_elems) * sizeof(__half);
            // Reserve space for scratch buffers, optional DFlash-2 (~1.57 GiB), and runtime headroom.
            constexpr size_t kReserve = 2250ull << 20;
            kv_int8 = (fp16_bytes + kReserve > vfree);
        } else {
            kv_int8 = (kv_bits == 8);
        }
        if (kv_int8 && (hd % 32 != 0))
            throw std::runtime_error("Glimmer INT8 global KV requires head_dim divisible by 32");

        const bool zero_kv = [] {
            const char* e = std::getenv("SCORIA_GLIMMER_ZERO_KV");
            return e && std::atoi(e) != 0;
        }();
        // Allocate unified KV pools (SWA always FP16; global layers FP16 or per-32 INT8)
        if (!kv_int8) {
            const size_t total_kv_elems = swa_kv_elems + glob_kv_elems;
            HIPCHECK(hipMalloc(&kv_pool_d, total_kv_elems * sizeof(__half)));
            if (zero_kv) HIPCHECK(hipMemsetAsync(kv_pool_d, 0, total_kv_elems * sizeof(__half), st));
            __half* p = kv_pool_d;
            for (int l = 0; l < n_layers; ++l) {
                const size_t one = (size_t)opt.max_slots * layers[l].slot_kv_stride;
                layers[l].k_cache = p; p += one;
                layers[l].v_cache = p; p += one;
            }
        } else {
            if (swa_kv_elems > 0) {
                HIPCHECK(hipMalloc(&kv_pool_d, swa_kv_elems * sizeof(__half)));
                if (zero_kv) HIPCHECK(hipMemsetAsync(kv_pool_d, 0, swa_kv_elems * sizeof(__half), st));
            }
            if (glob_kv_elems > 0) {
                HIPCHECK(hipMalloc(&kv_pool8_d, glob_kv_elems * sizeof(int8_t)));
                if (zero_kv) HIPCHECK(hipMemsetAsync(kv_pool8_d, 0, glob_kv_elems * sizeof(int8_t), st));
                const size_t scale_elems = glob_kv_elems >> 5;
                HIPCHECK(hipMalloc(&kv_scale_d, scale_elems * sizeof(__half)));
                if (zero_kv) HIPCHECK(hipMemsetAsync(kv_scale_d, 0, scale_elems * sizeof(__half), st));
            }
            __half* p16 = kv_pool_d;
            int8_t* p8  = kv_pool8_d;
            __half* ps  = kv_scale_d;
            for (int l = 0; l < n_layers; ++l) {
                const size_t one = (size_t)opt.max_slots * layers[l].slot_kv_stride;
                if (is_swa[l]) {
                    layers[l].k_cache = p16; p16 += one;
                    layers[l].v_cache = p16; p16 += one;
                } else {
                    const size_t one_s = one >> 5;
                    layers[l].k_cache8 = p8; p8 += one;
                    layers[l].v_cache8 = p8; p8 += one;
                    layers[l].k_scale  = ps; ps += one_s;
                    layers[l].v_scale  = ps; ps += one_s;
                }
            }
        }
        fprintf(stderr, "Glimmer 1.5: K/V cache %s (ctx=%d)\n",
                kv_int8 ? "int8 (global, fp16 SWA)" : "fp16", opt.max_ctx);

        // Scratch buffers
        const int q_dim = n_head * hd;
        const int kv_dim = n_kv * hd;
        const int qkvg_dim = 2 * q_dim + 2 * kv_dim;
        const int maxK = std::max({H, FF, q_dim});
        HIPCHECK(hipHostMalloc(&h_emb_pinned, (size_t)max_M * H * sizeof(float)));
        HIPCHECK(hipMalloc(&res_d, (size_t)max_M * H * sizeof(float)));
        if (use_arena) {
            const size_t R = (size_t)max_M;
            const size_t qkvg_bytes = align256(R * qkvg_dim * sizeof(float));
            const size_t qrot_bytes = align256(R * q_dim * sizeof(float));
            const size_t attn_bytes = align256(R * q_dim * sizeof(float));
            const size_t norm_bytes = align256(R * H * sizeof(float));
            const size_t norm_h_bytes = align256(R * H * sizeof(_Float16));
            const size_t mid_h_bytes = align256(R * FF * sizeof(_Float16));
            const size_t part_count = (size_t)pf_part_rows * n_head;
            const size_t pm_bytes = align256(part_count * sizeof(float));
            const size_t pl_bytes = align256(part_count * sizeof(float));
            const size_t po_bytes = align256(part_count * hd * sizeof(float));

            const size_t qrot_off = qkvg_bytes;
            const size_t attn_off = qrot_off + qrot_bytes;
            const size_t pm_off   = attn_off + attn_bytes;
            const size_t pl_off   = pm_off + pm_bytes;
            const size_t po_off   = pl_off + pl_bytes;
            const size_t attention_peak = po_off + po_bytes;
            const size_t qproj_peak     = qkvg_bytes + std::max(norm_bytes, norm_h_bytes);
            const size_t fast_ff_peak   = norm_bytes + mid_h_bytes;

            const size_t legacy_rows = std::max<size_t>(std::min<size_t>(R, legacy_ff_rows), opt.max_slots);
            const size_t legacy_norm_bytes = align256(legacy_rows * H * sizeof(float));
            const size_t legacy_gu_bytes   = align256(legacy_rows * 2 * FF * sizeof(float));
            const size_t legacy_mid_bytes  = align256(legacy_rows * FF * sizeof(float));
            const size_t legacy_peak       = legacy_norm_bytes + legacy_gu_bytes + legacy_mid_bytes;

            work_bytes = std::max({attention_peak, qproj_peak, fast_ff_peak, legacy_peak});
            HIPCHECK(hipMalloc(&work_d, work_bytes));
            auto* base = static_cast<uint8_t*>(work_d);

            qkvg_d       = reinterpret_cast<float*>(base);
            q_rot_d      = reinterpret_cast<float*>(base + qrot_off);
            attn_out_d   = reinterpret_cast<float*>(base + attn_off);
            norm_d       = reinterpret_cast<float*>(base + qkvg_bytes);
            norm_h_d     = reinterpret_cast<_Float16*>(base + qkvg_bytes);
            o_out_d      = reinterpret_cast<float*>(base);
            part_m_d     = reinterpret_cast<float*>(base + pm_off);
            part_l_d     = reinterpret_cast<float*>(base + pl_off);
            part_o_d     = reinterpret_cast<float*>(base + po_off);
            ffn_norm_h_d = reinterpret_cast<_Float16*>(base);
            ffn_mid_h_d  = reinterpret_cast<_Float16*>(base + norm_bytes);
            ffn_gu_d     = reinterpret_cast<float*>(base + legacy_norm_bytes);
            ffn_mid_d    = reinterpret_cast<float*>(base + legacy_norm_bytes + legacy_gu_bytes);
            HIPCHECK(hipMalloc(&packed_d, (size_t)16 * maxK * sizeof(_Float16)));
            fprintf(stderr, "Glimmer 1.5: arena %.1f MiB (chunk=%d, pf_part_rows=%d, verify_splits=%d)\n",
                    work_bytes / 1048576.0, max_M, pf_part_rows, verify_splits);
        } else {
            HIPCHECK(hipMalloc(&norm_d,     (size_t)max_M * H * sizeof(float)));
            HIPCHECK(hipMalloc(&qkvg_d,     (size_t)max_M * qkvg_dim * sizeof(float)));
            HIPCHECK(hipMalloc(&q_rot_d,    (size_t)max_M * q_dim * sizeof(float)));
            HIPCHECK(hipMalloc(&attn_out_d, (size_t)max_M * q_dim * sizeof(float)));
            HIPCHECK(hipMalloc(&o_out_d,    (size_t)max_M * H * sizeof(float)));
            HIPCHECK(hipMalloc(&ffn_gu_d,   (size_t)max_M * 2 * FF * sizeof(float)));
            HIPCHECK(hipMalloc(&ffn_mid_d,  (size_t)max_M * FF * sizeof(float)));
            if (max_M >= 64)
                HIPCHECK(hipMalloc(&packed_d, (size_t)max_M * maxK * sizeof(_Float16)));
            HIPCHECK(hipMalloc(&part_m_d,   (size_t)n_head * 16 * verify_splits * sizeof(float)));
            HIPCHECK(hipMalloc(&part_l_d,   (size_t)n_head * 16 * verify_splits * sizeof(float)));
            HIPCHECK(hipMalloc(&part_o_d,   (size_t)n_head * 16 * verify_splits * hd * sizeof(float)));
        }
        const int max_logits_M = std::max(opt.max_slots, 16);
        HIPCHECK(hipMalloc(&logits_d,   (size_t)max_logits_M * vocab * sizeof(float)));
        HIPCHECK(hipMalloc(&xh_d,       (size_t)(maxK / 2) * sizeof(glimmer::h2_t)));
        HIPCHECK(hipMalloc(&xs_d,       (size_t)(maxK / 32) * sizeof(float)));
        HIPCHECK(hipMalloc(&argmax_d,   (size_t)max_logits_M * sizeof(int)));
        HIPCHECK(hipMalloc(&slot_ids_d, (size_t)max_M * sizeof(int)));
        HIPCHECK(hipMalloc(&positions_d,(size_t)max_M * sizeof(int)));
    }

    glimmer::StepGraph graph{"verify"};
    int graph_splits = 0;
    float* graph_out = nullptr;
    std::vector<int> graph_layers;
    ~Impl() {
        if (prof_verify) prof_report();
        if (st) (void)hipStreamSynchronize(st);
        graph.clear();
        if (kv_pool_d) (void)hipFree(kv_pool_d);
        if (kv_pool8_d) (void)hipFree(kv_pool8_d);
        if (kv_scale_d) (void)hipFree(kv_scale_d);
        if (h_emb_pinned) (void)hipHostFree(h_emb_pinned);
        if (packed_d) (void)hipFree(packed_d);
        if (res_d) (void)hipFree(res_d);
        if (use_arena) {
            if (work_d) (void)hipFree(work_d);
        } else {
            if (norm_d) (void)hipFree(norm_d);
            if (qkvg_d) (void)hipFree(qkvg_d);
            if (q_rot_d) (void)hipFree(q_rot_d);
            if (attn_out_d) (void)hipFree(attn_out_d);
            if (o_out_d) (void)hipFree(o_out_d);
            if (ffn_gu_d) (void)hipFree(ffn_gu_d);
            if (ffn_mid_d) (void)hipFree(ffn_mid_d);
            if (part_m_d) (void)hipFree(part_m_d);
            if (part_l_d) (void)hipFree(part_l_d);
            if (part_o_d) (void)hipFree(part_o_d);
        }
        if (logits_d) (void)hipFree(logits_d);
        if (xh_d) (void)hipFree(xh_d);
        if (xs_d) (void)hipFree(xs_d);
        if (argmax_d) (void)hipFree(argmax_d);
        if (slot_ids_d) (void)hipFree(slot_ids_d);
        if (positions_d) (void)hipFree(positions_d);
        if (emb_uploaded) (void)hipEventDestroy(emb_uploaded);
        for (hipEvent_t ev : prof_pool) (void)hipEventDestroy(ev);
        if (st) (void)hipStreamDestroy(st);
    }

    double upload_s = 0.0;

    void gemv_f32(const glimmer::Mat& m, const float* x, float* y) {
        const int ng = m.K >> 5;
        glimmer::prep_x_h2<<<(ng + 7) / 8, 256, 0, st>>>(x, xh_d, xs_d, m.K);
        glimmer::launch_gemv(m, xh_d, xs_d, y, st);
    }

    void forward_layers(const int* tokens, int M, int pos0,
                        const int* capture_layers, int n_capture, float* capture_out,
                        const float* image_rows = nullptr, int n_rows = 0, bool more_chunks = false, bool verify = false, glimmer::VerifyTree tree = {}) {
        const bool prof = verify ? prof_verify : prof_enabled && M > 16;
        if (prof) { prof_ev_idx = 0; prof_recs.clear(); }
        // Only intermediate prefill chunks return before compute_head drains
        // the stream. Prepare the next chunk while the previous layers run.
        if (upload_pending) {
            HIPCHECK(hipEventSynchronize(emb_uploaded));
            upload_pending = false;
        }
        // 1. Host-RAM token_embd lookup -> pinned -> GPU
        auto deq_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int t = 0; t < M; ++t) {
            const int id = tokens[t];
            if (id < 0 && image_rows && id >= -n_rows) {
                std::copy_n(image_rows + (size_t)(-1 - id) * H, H, h_emb_pinned + (size_t)t * H);
                continue;
            }
            if (id < 0 || id >= vocab) throw std::runtime_error("token id out of range");
            gguf_dequant_row(emb_host + (size_t)id * emb_row_bytes, emb_ggml_type, H, h_emb_pinned + (size_t)t * H);
        }
        const double host_deq_ms = prof
            ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - deq_t0).count()
            : 0.0;
        hipEvent_t ev_emb = prof_begin(PS_EMB, prof);
        HIPCHECK(hipMemcpyAsync(res_d, h_emb_pinned, (size_t)M * H * sizeof(float), hipMemcpyHostToDevice, st));

        if (more_chunks && !prof) {
            HIPCHECK(hipEventRecord(emb_uploaded, st));
            upload_pending = true;
        }

        // 2. Unweighted embedding RMSNorm (muse-glimmer.cpp:66)
        glimmer::rms_norm_f32<<<M, 256, 0, st>>>(res_d, res_d, nullptr, H, rms_eps);
        prof_end(ev_emb, PS_EMB, prof);

        if (graph.active() && verify && !prof && M == 16 && pos0 >= 511 &&
            hd == 128 && n_head == n_kv * 16 && swa >= 512 &&
            capture_out && capture_layers && n_capture > 0) {
            // Global and SWA grid sizes are both fixed by this split count.
            const int splits = std::min(verify_splits, (pos0 + 64) / 64);
            if (graph_splits != splits || graph_out != capture_out ||
                (int)graph_layers.size() != n_capture ||
                !std::equal(graph_layers.begin(), graph_layers.end(), capture_layers)) {
                graph.invalidate();
                graph_splits = splits;
                graph_out = capture_out;
                graph_layers.assign(capture_layers, capture_layers + n_capture);
            }
            graph.run(st, {pos0, tree}, [&](const glimmer::GraphStep* step) {
                run_layers(M, pos0, capture_layers, n_capture, capture_out, tree, false, step, false);
            });
        } else {
            run_layers(M, pos0, capture_layers, n_capture, capture_out, tree, prof, nullptr, more_chunks);
        }
        if (prof) {
            HIPCHECK(hipStreamSynchronize(st));
            ProfChunk pc;
            pc.pos0 = pos0;
            pc.M = M;
            pc.host_deq_ms = host_deq_ms;
            for (const auto& r : prof_recs) {
                float dt = 0.f;
                HIPCHECK(hipEventElapsedTime(&dt, r.a, r.b));
                pc.ms[r.stage] += dt;
            }
            prof_chunks.push_back(pc);
        }
    }

    void run_layers(int M, int pos0, const int* capture_layers, int n_capture, float* capture_out,
                    glimmer::VerifyTree tree, bool prof, const glimmer::GraphStep* step,
                    bool more_chunks = false) {
        const int q_dim = n_head * hd;
        const int kv_dim = n_kv * hd;
        const int qkvg_dim = 2 * q_dim + 2 * kv_dim;
        const float kq_scale = 1.f / std::sqrt((float)hd);
        const bool fast_pf = use_arena && (M >= 64);
        _Float16* small_pack = (!use_arena || M <= 16) ? packed_d : nullptr;

        // 3. 52 transformer layers
        for (int l = 0; l < n_layers; ++l) {
            // Optional capture of layer input residual (res->t_layer_inp[il] for DFlash-2)
            // Laid out token-major as [M, n_capture * H] for direct fc @ capture_out!
            if (capture_layers && n_capture > 0 && capture_out) {
                hipEvent_t ev_cap = nullptr;
                bool any_cap = false;
                for (int ci = 0; ci < n_capture; ++ci) {
                    if (capture_layers[ci] == l) {
                        if (!any_cap) { ev_cap = prof_begin(PS_CAPTURE, prof); any_cap = true; }
                        HIPCHECK(hipMemcpy2DAsync(
                            capture_out + (size_t)ci * H, (size_t)n_capture * H * sizeof(float),
                            res_d,                        (size_t)H * sizeof(float),
                            (size_t)H * sizeof(float),    (size_t)M,
                            hipMemcpyDeviceToDevice, st));
                    }
                }
                if (any_cap) prof_end(ev_cap, PS_CAPTURE, prof);
            }

            const bool kv_only = more_chunks && step == nullptr && !tree.path[0] && l == n_layers - 1;
            const auto& L = layers[l];
            hipEvent_t ev = prof_begin(PS_QKVG, prof);
            // Pre-attention RMSNorm + Q, K, V, gate projections
            if (fast_pf) {
                glimmer::rms_norm_f16<<<M, 256, 0, st>>>(norm_h_d, res_d, L.attn_norm, H, rms_eps);
                if (kv_only) {
                    if (L.fused_qkvg) {
                        const auto kv_mat = glimmer::mat_rows(L.qkvg, q_dim, 2 * kv_dim);
                        glimmer::launch_gemm_h(kv_mat, norm_h_d, H, qkvg_d + q_dim, qkvg_dim, M, st, pf_group);
                    } else {
                        glimmer::launch_gemm_h(L.k, norm_h_d, H, qkvg_d + q_dim, qkvg_dim, M, st, pf_group);
                        glimmer::launch_gemm_h(L.v, norm_h_d, H, qkvg_d + q_dim + kv_dim, qkvg_dim, M, st, pf_group);
                    }
                } else if (L.fused_qkvg) {
                    glimmer::launch_gemm_h(L.qkvg, norm_h_d, H, qkvg_d, qkvg_dim, M, st, pf_group);
                } else {
                    glimmer::launch_gemm_h(L.q,    norm_h_d, H, qkvg_d, qkvg_dim, M, st, pf_group);
                    glimmer::launch_gemm_h(L.k,    norm_h_d, H, qkvg_d + q_dim, qkvg_dim, M, st, pf_group);
                    glimmer::launch_gemm_h(L.v,    norm_h_d, H, qkvg_d + q_dim + kv_dim, qkvg_dim, M, st, pf_group);
                    glimmer::launch_gemm_h(L.gate, norm_h_d, H, qkvg_d + q_dim + 2 * kv_dim, qkvg_dim, M, st, pf_group);
                }
            } else {
                glimmer::rms_norm_f32<<<M, 256, 0, st>>>(norm_d, res_d, L.attn_norm, H, rms_eps);
                if (M == 1) {
                    if (kv_only) {
                        if (L.fused_qkvg) {
                            const auto kv_mat = glimmer::mat_rows(L.qkvg, q_dim, 2 * kv_dim);
                            gemv_f32(kv_mat, norm_d, qkvg_d + q_dim);
                        } else {
                            const int ng = H >> 5;
                            glimmer::prep_x_h2<<<(ng + 7) / 8, 256, 0, st>>>(norm_d, xh_d, xs_d, H);
                            glimmer::launch_gemv(L.k, xh_d, xs_d, qkvg_d + q_dim, st);
                            glimmer::launch_gemv(L.v, xh_d, xs_d, qkvg_d + q_dim + kv_dim, st);
                        }
                    } else if (L.fused_qkvg) {
                        gemv_f32(L.qkvg, norm_d, qkvg_d);
                    } else {
                        const int ng = H >> 5;
                        glimmer::prep_x_h2<<<(ng + 7) / 8, 256, 0, st>>>(norm_d, xh_d, xs_d, H);
                        glimmer::launch_gemv(L.q,    xh_d, xs_d, qkvg_d, st);
                        glimmer::launch_gemv(L.k,    xh_d, xs_d, qkvg_d + q_dim, st);
                        glimmer::launch_gemv(L.v,    xh_d, xs_d, qkvg_d + q_dim + kv_dim, st);
                        glimmer::launch_gemv(L.gate, xh_d, xs_d, qkvg_d + q_dim + 2 * kv_dim, st);
                    }
                } else {
                    if (kv_only) {
                        if (L.fused_qkvg) {
                            const auto kv_mat = glimmer::mat_rows(L.qkvg, q_dim, 2 * kv_dim);
                            glimmer::launch_gemm(kv_mat, norm_d, H, qkvg_d + q_dim, qkvg_dim, M, st, small_pack);
                        } else {
                            glimmer::launch_gemm(L.k, norm_d, H, qkvg_d + q_dim, qkvg_dim, M, st, small_pack);
                            glimmer::launch_gemm(L.v, norm_d, H, qkvg_d + q_dim + kv_dim, qkvg_dim, M, st, small_pack);
                        }
                    } else if (L.fused_qkvg) {
                        glimmer::launch_gemm(L.qkvg, norm_d, H, qkvg_d, qkvg_dim, M, st, small_pack);
                    } else {
                        glimmer::launch_gemm(L.q,    norm_d, H, qkvg_d, qkvg_dim, M, st, small_pack);
                        glimmer::launch_gemm(L.k,    norm_d, H, qkvg_d + q_dim, qkvg_dim, M, st, small_pack);
                        glimmer::launch_gemm(L.v,    norm_d, H, qkvg_d + q_dim + kv_dim, qkvg_dim, M, st, small_pack);
                        glimmer::launch_gemm(L.gate, norm_d, H, qkvg_d + q_dim + 2 * kv_dim, qkvg_dim, M, st, small_pack);
                    }
                }
            }
            prof_end(ev, PS_QKVG, prof);

            // QK-Norm + NORM RoPE + KV Cache write
            ev = prof_begin(PS_QK_ROPE_KV, prof);
            if (kv_only) {
                if (!is_swa[l] && kv_int8) {
                    glimmer::qk_norm_rope_kv_i8<true><<<dim3(M, n_kv), hd, 0, st>>>(
                        qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                        L.k_cache8, L.v_cache8, L.k_scale, L.v_scale, n_head, n_kv, hd, pos0, rms_eps, nullptr);
                } else {
                    glimmer::qk_norm_rope_kv<true><<<dim3(M, n_kv), hd, 0, st>>>(
                        qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                        L.k_cache, L.v_cache, n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], rope_theta, rms_eps);
                }
                prof_end(ev, PS_QK_ROPE_KV, prof);
                continue;
            }
            if (!is_swa[l] && kv_int8) {
                glimmer::qk_norm_rope_kv_i8<false><<<dim3(M, n_head + n_kv), hd, 0, st>>>(
                    qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                    L.k_cache8, L.v_cache8, L.k_scale, L.v_scale, n_head, n_kv, hd, pos0, rms_eps, step);
            } else {
                glimmer::qk_norm_rope_kv<false><<<dim3(M, n_head + n_kv), hd, 0, st>>>(
                    qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                    L.k_cache, L.v_cache, n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], rope_theta, rms_eps, tree, step);
            }
            prof_end(ev, PS_QK_ROPE_KV, prof);

            // GQA Attention + Fused Output Gate (sigmoid(gate) * attn_out)
            const int attn_stage = is_swa[l] ? PS_ATTN_SWA : PS_ATTN_GLOBAL;
            ev = prof_begin(attn_stage, prof);
            const int kv_len = is_swa[l] ? std::min(pos0 + 1, swa) : (pos0 + 1);
            bool attn_is_h = false;
            auto launch_pf_long = [&](bool use_i8, int bqt) {
                const int window = is_swa[l] ? swa : 0;
                const int cap    = is_swa[l] ? L.kv_slots : 0;
                const int q_blk  = (M + bqt - 1) / bqt;
                const int n_splits = choose_pf_splits(M, bqt, kv_len, is_swa[l]);
                const dim3 grid(n_kv, q_blk, n_splits);
                const void* kc = use_i8 ? (const void*)L.k_cache8 : (const void*)L.k_cache;
                const void* vc = use_i8 ? (const void*)L.v_cache8 : (const void*)L.v_cache;
                const __half* ks = use_i8 ? L.k_scale : nullptr;
                const __half* vs = use_i8 ? L.v_scale : nullptr;
                auto run = [&](auto i8_tag, auto sp_tag, auto h_tag) {
                    constexpr bool I8 = decltype(i8_tag)::value;
                    constexpr bool SP = decltype(sp_tag)::value;
                    constexpr bool HO = decltype(h_tag)::value;
                    if (bqt == 16)
                        glimmer::gqa_prefill_long_wmma<16, I8, SP, HO><<<grid, 512, 0, st>>>(
                            q_rot_d, kc, vc, ks, vs, qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, pos0, kq_scale, M,
                            SP ? part_m_d : nullptr, SP ? part_l_d : nullptr, SP ? part_o_d : nullptr, window, cap);
                    else if (bqt == 8)
                        glimmer::gqa_prefill_long_wmma<8, I8, SP, HO><<<grid, 256, 0, st>>>(
                            q_rot_d, kc, vc, ks, vs, qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, pos0, kq_scale, M,
                            SP ? part_m_d : nullptr, SP ? part_l_d : nullptr, SP ? part_o_d : nullptr, window, cap);
                    else
                        glimmer::gqa_prefill_long_wmma<4, I8, SP, HO><<<grid, 128, 0, st>>>(
                            q_rot_d, kc, vc, ks, vs, qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, pos0, kq_scale, M,
                            SP ? part_m_d : nullptr, SP ? part_l_d : nullptr, SP ? part_o_d : nullptr, window, cap);
                    if constexpr (SP) {
                        if constexpr (HO)
                            glimmer::gqa_decode_reduce_h<<<dim3(n_head, M), hd, 0, st>>>(
                                part_m_d, part_l_d, part_o_d, qkvg_d, reinterpret_cast<_Float16*>(attn_out_d), n_head, n_kv, hd, n_splits);
                        else
                            glimmer::gqa_decode_reduce<<<dim3(n_head, M), hd, 0, st>>>(
                                part_m_d, part_l_d, part_o_d, qkvg_d, attn_out_d, n_head, n_kv, hd, n_splits);
                    }
                    attn_is_h = HO;
                };
                if (use_i8) {
                    if (n_splits > 1) {
                        if (fast_pf) run(std::true_type{}, std::true_type{}, std::true_type{});
                        else         run(std::true_type{}, std::true_type{}, std::false_type{});
                    } else {
                        if (fast_pf) run(std::true_type{}, std::false_type{}, std::true_type{});
                        else         run(std::true_type{}, std::false_type{}, std::false_type{});
                    }
                } else {
                    if (n_splits > 1) {
                        if (fast_pf) run(std::false_type{}, std::true_type{}, std::true_type{});
                        else         run(std::false_type{}, std::true_type{}, std::false_type{});
                    } else {
                        if (fast_pf) run(std::false_type{}, std::false_type{}, std::true_type{});
                        else         run(std::false_type{}, std::false_type{}, std::false_type{});
                    }
                }
            };
            // Group the 16 query heads sharing a KV head. Split the key range
            // to keep verification parallel even for a short batch of rows.
            if (M > 1 && M <= 16 && kv_len >= 512 && hd == 128 && n_head == n_kv * 16) {
                const int n_splits = std::min(!is_swa[l] ? global_verify_splits : verify_splits, (kv_len + 63) / 64);
                if (!is_swa[l] && verify_shared) {
                    const dim3 grid(n_kv, 1, n_splits);
                    if (kv_int8) {
                        if (M > 8)
                            glimmer::gqa_verify_shared_wmma<16, true><<<grid, 512, 0, st>>>(
                                q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                                n_head, n_kv, pos0, kq_scale, M, part_m_d, part_l_d, part_o_d, tree, step);
                        else
                            glimmer::gqa_verify_shared_wmma<8, true><<<grid, 256, 0, st>>>(
                                q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                                n_head, n_kv, pos0, kq_scale, M, part_m_d, part_l_d, part_o_d, tree, step);
                    } else {
                        if (M > 8)
                            glimmer::gqa_verify_shared_wmma<16, false><<<grid, 512, 0, st>>>(
                                q_rot_d, L.k_cache, L.v_cache, nullptr, nullptr,
                                n_head, n_kv, pos0, kq_scale, M, part_m_d, part_l_d, part_o_d, tree, step);
                        else
                            glimmer::gqa_verify_shared_wmma<8, false><<<grid, 256, 0, st>>>(
                                q_rot_d, L.k_cache, L.v_cache, nullptr, nullptr,
                                n_head, n_kv, pos0, kq_scale, M, part_m_d, part_l_d, part_o_d, tree, step);
                    }
                } else {
                    const dim3 grid(n_kv, M, n_splits);
                    if (!is_swa[l] && kv_int8) {
                        glimmer::gqa_attn_pf_wmma_i8<1, true><<<grid, hd, 0, st>>>(
                            q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                            qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, hd, pos0, kq_scale, M,
                            part_m_d, part_l_d, part_o_d, tree, step);
                    } else {
                        glimmer::gqa_attn_pf_wmma<1, true, true><<<grid, hd, 0, st>>>(
                            q_rot_d, L.k_cache, L.v_cache, qkvg_d, qkvg_dim, attn_out_d,
                            n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], kq_scale, M,
                            part_m_d, part_l_d, part_o_d, tree, nullptr, nullptr, step);
                    }
                }
                glimmer::gqa_decode_reduce<<<dim3(n_head, M), hd, 0, st>>>(
                    part_m_d, part_l_d, part_o_d, qkvg_d, attn_out_d, n_head, n_kv, hd, n_splits);
            } else if (!is_swa[l] && kv_int8) {
                if ((M == 1 && kv_len > 1024) || (M > 1 && M <= 16 && kv_len >= 8192)) {
                    const int n_splits = std::min(32 / M, std::max(2, (kv_len + 255) / 256));
                    glimmer::gqa_decode_splitk_i8<<<dim3(n_head, n_splits, M), hd, 0, st>>>(
                        q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                        part_m_d, part_l_d, part_o_d, n_head, n_kv, hd, pos0, kq_scale, n_splits);
                    glimmer::gqa_decode_reduce<<<dim3(n_head, M), hd, 0, st>>>(
                        part_m_d, part_l_d, part_o_d, qkvg_d, attn_out_d, n_head, n_kv, hd, n_splits);
                } else if (M > 16 && hd == 128 && n_head == n_kv * 16) {
                    if (pf_bqt == 4 || pf_bqt == 8 || pf_bqt == 16) {
                        launch_pf_long(true, pf_bqt);
                    } else {
                        glimmer::gqa_attn_pf_wmma_i8<2><<<dim3(n_kv, (M + 1) / 2), hd, 0, st>>>(
                            q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                            qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, hd, pos0, kq_scale, M);
                    }
                } else {
                    glimmer::gqa_attn_gated_i8<<<dim3(n_head, M), hd, 0, st>>>(
                        q_rot_d, L.k_cache8, L.v_cache8, L.k_scale, L.v_scale,
                        qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, hd, pos0, kq_scale);
                }
            } else if ((M == 1 && kv_len > 1024) || (M > 1 && M <= 16 && kv_len >= 8192 && !is_swa[l])) {
                const int n_splits = std::min(32 / M, std::max(2, (kv_len + 255) / 256));
                glimmer::gqa_decode_splitk<<<dim3(n_head, n_splits, M), hd, 0, st>>>(
                    q_rot_d, L.k_cache, L.v_cache, part_m_d, part_l_d, part_o_d,
                    n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], kq_scale, n_splits);
                glimmer::gqa_decode_reduce<<<dim3(n_head, M), hd, 0, st>>>(
                    part_m_d, part_l_d, part_o_d, qkvg_d, attn_out_d, n_head, n_kv, hd, n_splits);
            } else if (M > 16 && hd == 128 && n_head == n_kv * 16) {
                if (pf_bqt == 4 || pf_bqt == 8 || pf_bqt == 16) {
                    launch_pf_long(false, pf_bqt);
                } else {
                    glimmer::gqa_attn_pf_wmma<2, true><<<dim3(n_kv, (M + 1) / 2), hd, 0, st>>>(
                        q_rot_d, L.k_cache, L.v_cache, qkvg_d, qkvg_dim, attn_out_d,
                        n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], kq_scale, M);
                }
            } else {
                glimmer::gqa_attn_gated<<<dim3(n_head, M), hd, 0, st>>>(
                    q_rot_d, L.k_cache, L.v_cache, qkvg_d, qkvg_dim, attn_out_d,
                    n_head, n_kv, hd, pos0, swa, L.kv_slots, is_swa[l], kq_scale);
            }
            prof_end(ev, attn_stage, prof);

            // O projection + Post-attention RMSNorm (eps = 1e-8) + residual add
            ev = prof_begin(PS_O_POST, prof);
            if (M == 1)          gemv_f32(L.o, attn_out_d, o_out_d);
            else if (attn_is_h)  glimmer::launch_gemm_h(L.o, reinterpret_cast<const _Float16*>(attn_out_d), q_dim, o_out_d, H, M, st, pf_group);
            else                 glimmer::launch_gemm(L.o, attn_out_d, q_dim, o_out_d, H, M, st, small_pack);
            glimmer::rms_norm_add_f32<<<M, 256, 0, st>>>(res_d, o_out_d, L.attn_post_norm, H, post_norm_eps);
            prof_end(ev, PS_O_POST, prof);

            // FFN: fused Q4_K Gate+Up+SwiGLU -> FP16 mid -> Down (for large prefill), or microbatched / legacy fallback
            const glimmer::Mat gate = L.fused_gu ? glimmer::mat_rows(L.gu, 0, FF) : L.ffn_gate;
            const glimmer::Mat up   = L.fused_gu ? glimmer::mat_rows(L.gu, FF, FF) : L.ffn_up;
            const bool fast_glu = use_arena && M >= 64 &&
                                  gate.fmt == glimmer::MF_Q4K && up.fmt == glimmer::MF_Q4K;
            if (fast_glu) {
                ev = prof_begin(PS_FFN_GU, prof);
                glimmer::rms_norm_f16<<<M, 256, 0, st>>>(ffn_norm_h_d, res_d, L.ffn_norm, H, rms_eps);
                glimmer::launch_glu_q4k_h(gate, up, ffn_norm_h_d, H, ffn_mid_h_d, FF, M, st, pf_group);
                prof_end(ev, PS_FFN_GU, prof);

                ev = prof_begin(PS_FFN_DOWN_POST, prof);
                glimmer::launch_gemm_h(L.ffn_down, ffn_mid_h_d, FF, o_out_d, H, M, st, pf_group);
                glimmer::rms_norm_add_f32<<<M, 256, 0, st>>>(res_d, o_out_d, L.ffn_post_norm, H, post_norm_eps);
                prof_end(ev, PS_FFN_DOWN_POST, prof);
            } else if (use_arena) {
                for (int off = 0; off < M; off += legacy_ff_rows) {
                    const int rows = std::min(legacy_ff_rows, M - off);
                    float* r  = res_d + (size_t)off * H;
                    float* fn = static_cast<float*>(work_d);
                    _Float16* pk = (rows <= 16) ? packed_d : nullptr;

                    ev = prof_begin(PS_FFN_GU, prof);
                    glimmer::rms_norm_f32<<<rows, 256, 0, st>>>(fn, r, L.ffn_norm, H, rms_eps);
                    if (rows == 1) {
                        if (L.fused_gu) {
                            gemv_f32(L.gu, fn, ffn_gu_d);
                        } else {
                            const int ng = H >> 5;
                            glimmer::prep_x_h2<<<(ng + 7) / 8, 256, 0, st>>>(fn, xh_d, xs_d, H);
                            glimmer::launch_gemv(L.ffn_gate, xh_d, xs_d, ffn_gu_d, st);
                            glimmer::launch_gemv(L.ffn_up,   xh_d, xs_d, ffn_gu_d + FF, st);
                        }
                    } else if (L.fused_gu) {
                        glimmer::launch_gemm(L.gu, fn, H, ffn_gu_d, 2 * FF, rows, st, pk);
                    } else {
                        glimmer::launch_gemm(L.ffn_gate, fn, H, ffn_gu_d, 2 * FF, rows, st, pk);
                        glimmer::launch_gemm(L.ffn_up,   fn, H, ffn_gu_d + FF, 2 * FF, rows, st, pk);
                    }
                    prof_end(ev, PS_FFN_GU, prof);

                    ev = prof_begin(PS_SWIGLU, prof);
                    const int total_ff = rows * FF;
                    glimmer::swiglu_fused<<<(total_ff + 255) / 256, 256, 0, st>>>(ffn_mid_d, ffn_gu_d, rows, FF);
                    prof_end(ev, PS_SWIGLU, prof);

                    ev = prof_begin(PS_FFN_DOWN_POST, prof);
                    if (rows == 1) gemv_f32(L.ffn_down, ffn_mid_d, o_out_d);
                    else           glimmer::launch_gemm(L.ffn_down, ffn_mid_d, FF, o_out_d, H, rows, st, pk);
                    glimmer::rms_norm_add_f32<<<rows, 256, 0, st>>>(r, o_out_d, L.ffn_post_norm, H, post_norm_eps);
                    prof_end(ev, PS_FFN_DOWN_POST, prof);
                }
            } else {
                ev = prof_begin(PS_FFN_GU, prof);
                glimmer::rms_norm_f32<<<M, 256, 0, st>>>(norm_d, res_d, L.ffn_norm, H, rms_eps);
                if (M == 1) {
                    if (L.fused_gu) {
                        gemv_f32(L.gu, norm_d, ffn_gu_d);
                    } else {
                        const int ng = H >> 5;
                        glimmer::prep_x_h2<<<(ng + 7) / 8, 256, 0, st>>>(norm_d, xh_d, xs_d, H);
                        glimmer::launch_gemv(L.ffn_gate, xh_d, xs_d, ffn_gu_d, st);
                        glimmer::launch_gemv(L.ffn_up,   xh_d, xs_d, ffn_gu_d + FF, st);
                    }
                } else {
                    if (L.fused_gu) {
                        glimmer::launch_gemm(L.gu, norm_d, H, ffn_gu_d, 2 * FF, M, st, packed_d);
                    } else {
                        glimmer::launch_gemm(L.ffn_gate, norm_d, H, ffn_gu_d, 2 * FF, M, st, packed_d);
                        glimmer::launch_gemm(L.ffn_up,   norm_d, H, ffn_gu_d + FF, 2 * FF, M, st, packed_d);
                    }
                }
                prof_end(ev, PS_FFN_GU, prof);

                ev = prof_begin(PS_SWIGLU, prof);
                const int total_ff = M * FF;
                glimmer::swiglu_fused<<<(total_ff + 255) / 256, 256, 0, st>>>(ffn_mid_d, ffn_gu_d, M, FF);
                prof_end(ev, PS_SWIGLU, prof);

                ev = prof_begin(PS_FFN_DOWN_POST, prof);
                if (M == 1) gemv_f32(L.ffn_down, ffn_mid_d, o_out_d);
                else        glimmer::launch_gemm(L.ffn_down, ffn_mid_d, FF, o_out_d, H, M, st, packed_d);
                glimmer::rms_norm_add_f32<<<M, 256, 0, st>>>(res_d, o_out_d, L.ffn_post_norm, H, post_norm_eps);
                prof_end(ev, PS_FFN_DOWN_POST, prof);
            }
        }
    }

    void forward_layers_slots(const int* slot_ids, const int* tokens, const int* positions, int M) {
        for (int t = 0; t < M; ++t) {
            const int id = tokens[t];
            if (id < 0 || id >= vocab) throw std::runtime_error("token id out of range");
            gguf_dequant_row(emb_host + (size_t)id * emb_row_bytes, emb_ggml_type, H, h_emb_pinned + (size_t)t * H);
        }
        HIPCHECK(hipMemcpyAsync(res_d,       h_emb_pinned, (size_t)M * H * sizeof(float), hipMemcpyHostToDevice, st));
        HIPCHECK(hipMemcpyAsync(slot_ids_d,  slot_ids,     (size_t)M * sizeof(int),       hipMemcpyHostToDevice, st));
        HIPCHECK(hipMemcpyAsync(positions_d, positions,    (size_t)M * sizeof(int),       hipMemcpyHostToDevice, st));
        glimmer::rms_norm_f32<<<M, 256, 0, st>>>(res_d, res_d, nullptr, H, rms_eps);

        const int q_dim = n_head * hd;
        const int kv_dim = n_kv * hd;
        const int qkvg_dim = 2 * q_dim + 2 * kv_dim;
        const float kq_scale = 1.f / std::sqrt((float)hd);

        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[l];
            glimmer::rms_norm_f32<<<M, 256, 0, st>>>(norm_d, res_d, L.attn_norm, H, rms_eps);
            if (M == 1) {
                if (L.fused_qkvg) gemv_f32(L.qkvg, norm_d, qkvg_d);
                else {
                    glimmer::prep_x_h2<<<((H >> 5) + 7) / 8, 256, 0, st>>>(norm_d, xh_d, xs_d, H);
                    glimmer::launch_gemv(L.q, xh_d, xs_d, qkvg_d, st);
                    glimmer::launch_gemv(L.k, xh_d, xs_d, qkvg_d + q_dim, st);
                    glimmer::launch_gemv(L.v, xh_d, xs_d, qkvg_d + q_dim + kv_dim, st);
                    glimmer::launch_gemv(L.gate, xh_d, xs_d, qkvg_d + q_dim + 2 * kv_dim, st);
                }
            } else {
                if (L.fused_qkvg) glimmer::launch_gemm(L.qkvg, norm_d, H, qkvg_d, qkvg_dim, M, st);
                else {
                    glimmer::launch_gemm(L.q, norm_d, H, qkvg_d, qkvg_dim, M, st);
                    glimmer::launch_gemm(L.k, norm_d, H, qkvg_d + q_dim, qkvg_dim, M, st);
                    glimmer::launch_gemm(L.v, norm_d, H, qkvg_d + q_dim + kv_dim, qkvg_dim, M, st);
                    glimmer::launch_gemm(L.gate, norm_d, H, qkvg_d + q_dim + 2 * kv_dim, qkvg_dim, M, st);
                }
            }
            if (!is_swa[l] && kv_int8) {
                glimmer::qk_norm_rope_kv_slots_i8<<<dim3(M, n_head + n_kv), hd, 0, st>>>(
                    qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                    L.k_cache8, L.v_cache8, L.slot_kv_stride,
                    L.k_scale, L.v_scale, L.slot_sc_stride, slot_ids_d, positions_d,
                    n_head, n_kv, hd, rms_eps);
                glimmer::gqa_attn_gated_slots_i8<<<dim3(n_head, M), hd, 0, st>>>(
                    q_rot_d, L.k_cache8, L.v_cache8, L.slot_kv_stride,
                    L.k_scale, L.v_scale, L.slot_sc_stride, slot_ids_d, positions_d,
                    qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, hd, kq_scale);
            } else {
                glimmer::qk_norm_rope_kv_slots<<<dim3(M, n_head + n_kv), hd, 0, st>>>(
                    qkvg_d, qkvg_dim, L.q_norm, L.k_norm, q_rot_d,
                    L.k_cache, L.v_cache, L.slot_kv_stride, slot_ids_d, positions_d,
                    n_head, n_kv, hd, swa, L.kv_slots, is_swa[l], rope_theta, rms_eps);
                glimmer::gqa_attn_gated_slots<<<dim3(n_head, M), hd, 0, st>>>(
                    q_rot_d, L.k_cache, L.v_cache, L.slot_kv_stride, slot_ids_d, positions_d,
                    qkvg_d, qkvg_dim, attn_out_d, n_head, n_kv, hd, swa, L.kv_slots, is_swa[l], kq_scale);
            }
            if (M == 1) gemv_f32(L.o, attn_out_d, o_out_d);
            else        glimmer::launch_gemm(L.o, attn_out_d, q_dim, o_out_d, H, M, st);
            glimmer::rms_norm_add_f32<<<M, 256, 0, st>>>(res_d, o_out_d, L.attn_post_norm, H, post_norm_eps);
            glimmer::rms_norm_f32<<<M, 256, 0, st>>>(norm_d, res_d, L.ffn_norm, H, rms_eps);
            if (M == 1) {
                if (L.fused_gu) gemv_f32(L.gu, norm_d, ffn_gu_d);
                else {
                    glimmer::prep_x_h2<<<((H >> 5) + 7) / 8, 256, 0, st>>>(norm_d, xh_d, xs_d, H);
                    glimmer::launch_gemv(L.ffn_gate, xh_d, xs_d, ffn_gu_d, st);
                    glimmer::launch_gemv(L.ffn_up, xh_d, xs_d, ffn_gu_d + FF, st);
                }
            } else {
                if (L.fused_gu) glimmer::launch_gemm(L.gu, norm_d, H, ffn_gu_d, 2 * FF, M, st);
                else {
                    glimmer::launch_gemm(L.ffn_gate, norm_d, H, ffn_gu_d, 2 * FF, M, st);
                    glimmer::launch_gemm(L.ffn_up, norm_d, H, ffn_gu_d + FF, 2 * FF, M, st);
                }
            }
            const int total_ff = M * FF;
            glimmer::swiglu_fused<<<(total_ff + 255) / 256, 256, 0, st>>>(ffn_mid_d, ffn_gu_d, M, FF);
            if (M == 1) gemv_f32(L.ffn_down, ffn_mid_d, o_out_d);
            else        glimmer::launch_gemm(L.ffn_down, ffn_mid_d, FF, o_out_d, H, M, st);
            glimmer::rms_norm_add_f32<<<M, 256, 0, st>>>(res_d, o_out_d, L.ffn_post_norm, H, post_norm_eps);
        }
    }

    void compute_head(const float* h_in, int M_logits, float* logits_out, int* argmax_out, int* top64_ids = nullptr) {
        glimmer::rms_norm_f32<<<M_logits, 256, 0, st>>>(norm_d, h_in, output_norm, H, rms_eps);
        if (M_logits == 1) {
            gemv_f32(lm_head, norm_d, logits_d);
        } else {
            glimmer::launch_gemm(lm_head, norm_d, H, logits_d, vocab, M_logits, st, packed_d);
        }
        const int total = M_logits * vocab;
        const bool greedy_only = argmax_out && !logits_out && !top64_ids && logit_scale > 0.f && softcap > 0.f;
        if (!greedy_only)
            glimmer::logit_scale_softcap<<<(total + 255) / 256, 256, 0, st>>>(logits_d, total, logit_scale, softcap);
        if (argmax_out) {
            if (M_logits == 1) {
                gemv::argmax<<<1, 1024, 0, st>>>(logits_d, vocab, argmax_d, nullptr);
            } else {
                gemv::argmax_m<<<M_logits, 1024, 0, st>>>(logits_d, (size_t)vocab, vocab, argmax_d);
            }
            HIPCHECK(hipMemcpyAsync(argmax_out, argmax_d, M_logits * sizeof(int), hipMemcpyDeviceToHost, st));
        }
        if (top64_ids) {
            glimmer_top64(logits_d, M_logits, vocab, ffn_gu_d, FF, logits_out, top64_ids, st);
        } else if (logits_out) {
            HIPCHECK(hipMemcpyAsync(logits_out, logits_d, (size_t)M_logits * vocab * sizeof(float), hipMemcpyDeviceToHost, st));
        }
        HIPCHECK(hipStreamSynchronize(st));
    }
};

GlimmerModel::GlimmerModel(const std::string& path, const GlimmerOptions& opt)
    : impl_(std::make_unique<Impl>(path, opt)) {
    vocab_    = impl_->vocab;
    n_layers_ = impl_->n_layers;
    H_        = impl_->H;
    max_ctx_  = opt.max_ctx;
    kv_int8_  = impl_->kv_int8;
    upload_s_ = impl_->upload_s;
    auto cfg = nlohmann::json::parse(impl_->pack.config_json());
    bos_id_ = cfg["text_config"].value("bos_token_id", 200000);
    eos_id_ = cfg["text_config"].value("eos_token_id", 200001);
}

GlimmerModel::~GlimmerModel() = default;

int GlimmerModel::step(int token, int pos, float* logits_out) {
    impl_->forward_layers(&token, 1, pos, nullptr, 0, nullptr);
    int tok = -1;
    impl_->compute_head(impl_->res_d, 1, logits_out, &tok);
    return tok;
}

int GlimmerModel::prefill(const int* tokens, int n, int pos0, float* last_logits_out,
                          const int* capture_layers, int n_capture,
                          float* capture_out, int max_tail,
                          const float* image_rows, int n_rows) {
    const int cap_start = (capture_layers && n_capture > 0 && capture_out && max_tail > 0)
                              ? std::max(0, n - max_tail) : n;
    if (impl_->prof_enabled) impl_->prof_chunks.clear();
    int done = 0;
    while (done < n) {
        int c = std::min(impl_->max_M, n - done);
        // Split chunk cleanly at cap_start so we only capture [cap_start .. n)
        if (done < cap_start && done + c > cap_start) c = cap_start - done;
        float* cap_ptr = (done >= cap_start)
                             ? (capture_out + (size_t)(done - cap_start) * n_capture * impl_->H)
                             : nullptr;
        impl_->forward_layers(tokens + done, c, pos0 + done,
                              cap_ptr ? capture_layers : nullptr, cap_ptr ? n_capture : 0, cap_ptr, image_rows, n_rows, done + c < n);
        done += c;
    }
    const int last_len = (done > 0) ? ((n - cap_start > 0 && cap_start > 0)
                                           ? (((n - cap_start) % impl_->max_M == 0) ? impl_->max_M : (n - cap_start) % impl_->max_M)
                                           : ((n % impl_->max_M == 0) ? impl_->max_M : n % impl_->max_M))
                                    : 1;
    int tok = -1;
    impl_->compute_head(impl_->res_d + (size_t)(last_len - 1) * impl_->H, 1, last_logits_out, &tok);
    if (impl_->prof_enabled) impl_->prof_report();
    return tok;
}

void GlimmerModel::step_batch(const int* tokens, int M, int pos0,
                              float* logits_out, int* argmax_out,
                              const int* capture_layers, int n_capture,
                              float* capture_out, int* top64_ids, glimmer::VerifyTree tree) {
    if (M > 16) throw std::runtime_error("GlimmerModel::step_batch supports M <= 16");
    if (tree.path[0] && (M < 2 || impl_->hd != 128 || impl_->n_head != impl_->n_kv * 16 ||
                        pos0 < 511 || impl_->swa < 512))
        throw std::runtime_error("Tree verification requires grouped attention");
    impl_->forward_layers(tokens, M, pos0, capture_layers, n_capture, capture_out, nullptr, 0, false, true, tree);
    impl_->compute_head(impl_->res_d, M, logits_out, argmax_out, top64_ids);
}

void GlimmerModel::commit_path(int pos, unsigned mask, float* capture, int n_capture) {
    if (!(mask & (mask + 1))) return; // already a contiguous prefix
    const int kv = impl_->n_kv * impl_->hd;
    for (const auto& layer : impl_->layers) {
        if (layer.k_cache8) {
            glimmer::compact_path<<<(kv + 255) / 256, 256, 0, impl_->st>>>(
                layer.k_cache8, layer.v_cache8, kv, layer.kv_slots, pos, mask, layer.k_scale, layer.v_scale);
        } else {
            glimmer::compact_path<<<(kv + 255) / 256, 256, 0, impl_->st>>>(
                layer.k_cache, layer.v_cache, kv, layer.kv_slots, pos, mask);
        }
    }
    const int stride = n_capture * impl_->H;
    glimmer::compact_path<float><<<(stride + 255) / 256, 256, 0, impl_->st>>>(
        capture, nullptr, stride, 16, 0, mask);
    HIPCHECK(hipGetLastError());
}

void GlimmerModel::step_slots(const int* slot_ids, const int* tokens, const int* positions, int M, int* argmax_out) {
    impl_->forward_layers_slots(slot_ids, tokens, positions, M);
    impl_->compute_head(impl_->res_d, M, nullptr, argmax_out);
}

void GlimmerModel::reset() {
    // Nothing persistent besides KV cache which is overwritten as pos advances from 0
}

glimmer::Mat GlimmerModel::lm_head_mat() const { return impl_->lm_head; }
const uint8_t* GlimmerModel::emb_host() const { return impl_->emb_host; }
int GlimmerModel::emb_ggml_type() const { return impl_->emb_ggml_type; }
size_t GlimmerModel::emb_row_bytes() const { return impl_->emb_row_bytes; }
float GlimmerModel::logit_scale() const { return impl_->logit_scale; }
float GlimmerModel::softcap() const { return impl_->softcap; }
hipStream_t GlimmerModel::stream() const { return impl_->st; }

}  // namespace scoria
