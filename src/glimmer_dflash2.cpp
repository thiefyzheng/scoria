#include "glimmer_graph.h"
#include "glimmer_dflash2.h"
#include "gguf_loader.h"
#include "kernels/glimmer.h"
#include "kernels/glimmer_top16.h"

#include <algorithm>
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

namespace {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

glimmer::Mat df_make_mat(const Pack& pk, const std::string& name) {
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
        throw std::runtime_error("GlimmerDFlash2: unsupported enc " + t.enc + " for " + name);
    }
    return m;
}

glimmer::Mat df_make_fused(const Pack& pk, const std::vector<std::string>& names) {
    glimmer::Mat m = df_make_mat(pk, names[0]);
    for (size_t i = 1; i < names.size(); ++i) m.N += (int)pk.t(names[i]).shape[0];
    return m;
}

}  // namespace

struct GlimmerDFlash2::Impl {
    Pack pack;
    GlimmerModel& target;
    hipStream_t st = nullptr;

    int n_layers = 5, H = 6656, FF = 19968, n_head = 32, n_kv = 8, hd = 128;
    int swa = 2048, B = 16, conv_k = 2, conv_g = 16, sel_rank = 256, sel_topk = 16;
    int mask_id = 201818, vocab = 202048;
    float rope_theta = 500000.f, rms_eps = 1e-5f;
    std::vector<int> target_layers;
    double upload_s = 0.0;

    glimmer::Mat fc;
    const float* enc_output_norm = nullptr;
    const float* output_norm = nullptr;
    glimmer::Mat sel_hidden;
    const uint16_t* sel_prev_host = nullptr; // [vocab, sel_rank] bf16 on host mmap
    const uint16_t* sel_next_host = nullptr; // [vocab, sel_rank] bf16 on host mmap

    struct Layer {
        const float* attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* ffn_norm = nullptr;
        const float* attn_conv_base = nullptr;
        const float* ffn_conv_base = nullptr;
        glimmer::Mat attn_conv_proj;
        glimmer::Mat ffn_conv_proj;
        bool fused_qkv = false;
        glimmer::Mat qkv;
        glimmer::Mat q, k, v;
        glimmer::Mat kv_only; // k|v fused for injection
        glimmer::Mat o;
        bool fused_gu = false;
        glimmer::Mat gu;
        glimmer::Mat ffn_gate, ffn_up;
        glimmer::Mat ffn_down;

        __half* k_cache = nullptr; // [swa + rewind_guard, n_kv, hd]
        __half* v_cache = nullptr; // [swa + rewind_guard, n_kv, hd]
    };
    std::vector<Layer> layers;
    __half* kv_pool_d = nullptr;

    // Scratch buffers
    static constexpr int CAP_MAX = 2304;  // retain 256 prompt tokens for chat-template rewinds
    static constexpr int INJ_CHUNK = 256;
    float* cap_buf_d = nullptr;     // [CAP_MAX, n_target * H] (used to capture target hidden states)
    float* inj_g_d = nullptr;       // [INJ_CHUNK, H]
    float* inj_kv_d = nullptr;      // [INJ_CHUNK, 2 * n_kv * hd]

    float* h_emb_pinned = nullptr;  // [B, H]
    float* res_d = nullptr;         // [B, H]
    float* norm_d = nullptr;        // [B, H]
    float* conv_out_d = nullptr;    // [B, H]
    float* dyn_d = nullptr;         // [B, 4 * (H / conv_g)]
    float* qkv_d = nullptr;         // [B, n_head*hd + 2*n_kv*hd]
    float* q_rot_d = nullptr;       // [B, n_head*hd]
    __half* k_blk_d = nullptr;      // [B, n_kv*hd]
    __half* v_blk_d = nullptr;      // [B, n_kv*hd]
    float* attn_out_d = nullptr;    // [B, n_head*hd]
    float* o_out_d = nullptr;       // [B, H]
    float* ffn_gu_d = nullptr;      // [B, 2*FF]
    _Float16* packed_d = nullptr;
    float* ffn_mid_d = nullptr;     // [B, FF]
    float* logits_d = nullptr;      // [B, vocab]
    float* gate_d = nullptr;        // [B, sel_rank]

    // Host staging for tiny selector walk (B * 16 ids + vals + B * 256 gate floats = ~18 KB)
    std::vector<int>   h_topk_ids;
    std::vector<float> h_topk_vals;
    std::vector<float> h_gate;
    std::vector<float> h_cond;
    bool force_linear = false;

    Impl(const std::string& path, GlimmerModel& tgt) : pack(path), target(tgt), st(tgt.stream()) {
        auto cfg = nlohmann::json::parse(pack.config_json());
        auto dc = cfg.at("dflash");
        n_layers   = dc.at("num_hidden_layers").get<int>();
        H          = dc.at("hidden_size").get<int>();
        FF         = dc.at("intermediate_size").get<int>();
        n_head     = dc.at("num_attention_heads").get<int>();
        n_kv       = dc.at("num_key_value_heads").get<int>();
        hd         = dc.at("head_dim").get<int>();
        swa        = dc.at("sliding_window").get<int>();
        rope_theta = (float)dc.at("rope_theta").get<double>();
        rms_eps    = (float)dc.at("rms_norm_eps").get<double>();
        B          = dc.at("block_size").get<int>();
        conv_k     = dc.at("conv_kernel_size").get<int>();
        conv_g     = dc.at("conv_group_size").get<int>();
        sel_rank   = dc.at("selector_rank").get<int>();
        sel_topk   = dc.at("selector_top_k").get<int>();
        mask_id    = dc.at("mask_token_id").get<int>();
        vocab      = target.vocab_size();
        for (auto v : dc.at("target_layers")) target_layers.push_back(v.get<int>());

        if (B != 16 || H != target.hidden_size() || sel_topk < 1 || sel_topk > 64 ||
            swa <= 0 || swa > CAP_MAX || target_layers.empty())
            throw std::runtime_error("incompatible Glimmer DFlash-2 configuration");
        for (int layer : target_layers)
            if (layer < 0 || layer >= target.n_layers())
                throw std::runtime_error("invalid Glimmer DFlash-2 target layer");

        std::vector<std::vector<std::string>> fuse;
        layers.resize(n_layers);
        for (int l = 0; l < n_layers; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            if (pack.t(P + "q_proj").enc == pack.t(P + "k_proj").enc &&
                pack.t(P + "q_proj").enc == pack.t(P + "v_proj").enc) {
                layers[l].fused_qkv = true;
                fuse.push_back({P + "q_proj", P + "k_proj", P + "v_proj"});
            }
            if (pack.t(P + "ffn_gate").enc == pack.t(P + "ffn_up").enc) {
                layers[l].fused_gu = true;
                fuse.push_back({P + "ffn_gate", P + "ffn_up"});
            }
        }

        upload_s = pack.upload(nullptr, fuse);
        fprintf(stderr, "Glimmer DFlash-2: %d layers (B=%d, %dQ/%dKV, SWA=%d, rank=%d, topk=%d), upload %.2f s\n",
                n_layers, B, n_head, n_kv, swa, sel_rank, sel_topk, upload_s);

        fc              = df_make_mat(pack, "fc");
        enc_output_norm = static_cast<const float*>(pack.t("enc_output_norm").part("data").dev);
        output_norm     = static_cast<const float*>(pack.t("output_norm").part("data").dev);
        sel_hidden      = df_make_mat(pack, "selector_hidden");
        sel_prev_host   = reinterpret_cast<const uint16_t*>(pack.t("selector_prev").part("data").host);
        sel_next_host   = reinterpret_cast<const uint16_t*>(pack.t("selector_next").part("data").host);

        for (int l = 0; l < n_layers; ++l) {
            const std::string P = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.attn_norm      = static_cast<const float*>(pack.t(P + "attn_norm").part("data").dev);
            L.q_norm         = static_cast<const float*>(pack.t(P + "q_norm").part("data").dev);
            L.k_norm         = static_cast<const float*>(pack.t(P + "k_norm").part("data").dev);
            L.ffn_norm       = static_cast<const float*>(pack.t(P + "ffn_norm").part("data").dev);
            L.attn_conv_base = static_cast<const float*>(pack.t(P + "attn_conv_base").part("data").dev);
            L.ffn_conv_base  = static_cast<const float*>(pack.t(P + "ffn_conv_base").part("data").dev);
            L.attn_conv_proj = df_make_mat(pack, P + "attn_conv_proj");
            L.ffn_conv_proj  = df_make_mat(pack, P + "ffn_conv_proj");
            if (L.fused_qkv) {
                L.qkv     = df_make_fused(pack, {P + "q_proj", P + "k_proj", P + "v_proj"});
                L.kv_only = df_make_fused(pack, {P + "k_proj", P + "v_proj"});
            } else {
                L.q = df_make_mat(pack, P + "q_proj");
                L.k = df_make_mat(pack, P + "k_proj");
                L.v = df_make_mat(pack, P + "v_proj");
            }
            L.o = df_make_mat(pack, P + "o_proj");
            if (L.fused_gu) {
                L.gu = df_make_fused(pack, {P + "ffn_gate", P + "ffn_up"});
            } else {
                L.ffn_gate = df_make_mat(pack, P + "ffn_gate");
                L.ffn_up   = df_make_mat(pack, P + "ffn_up");
            }
            L.ffn_down = df_make_mat(pack, P + "ffn_down");
        }

        // Draft KV cache: 5 layers x 2048 slots x 2 (K/V) x 8 KV heads x 128 hd x 2 bytes = 40 MiB!
        const size_t one_kv = (size_t)(swa + glimmer::rewind_guard) * n_kv * hd;
        HIPCHECK(hipMalloc(&kv_pool_d, (size_t)n_layers * 2 * one_kv * sizeof(__half)));
        HIPCHECK(hipMemset(kv_pool_d, 0, (size_t)n_layers * 2 * one_kv * sizeof(__half)));
        __half* p = kv_pool_d;
        for (int l = 0; l < n_layers; ++l) {
            layers[l].k_cache = p; p += one_kv;
            layers[l].v_cache = p; p += one_kv;
        }

        const int q_dim = n_head * hd;
        const int kv_dim = n_kv * hd;
        const int qkv_dim = q_dim + 2 * kv_dim;
        const int dyn_dim = 4 * (H / conv_g);

        HIPCHECK(hipMalloc(&cap_buf_d,  (size_t)CAP_MAX * target_layers.size() * H * sizeof(float)));
        HIPCHECK(hipMalloc(&inj_g_d,    (size_t)INJ_CHUNK * H * sizeof(float)));
        HIPCHECK(hipMalloc(&inj_kv_d,   (size_t)INJ_CHUNK * 2 * kv_dim * sizeof(float)));

        HIPCHECK(hipHostMalloc(&h_emb_pinned, (size_t)B * H * sizeof(float)));
        HIPCHECK(hipMalloc(&res_d,      (size_t)B * H * sizeof(float)));
        HIPCHECK(hipMalloc(&norm_d,     (size_t)B * H * sizeof(float)));
        HIPCHECK(hipMalloc(&conv_out_d, (size_t)B * H * sizeof(float)));
        HIPCHECK(hipMalloc(&dyn_d,      (size_t)B * dyn_dim * sizeof(float)));
        HIPCHECK(hipMalloc(&qkv_d,      (size_t)B * qkv_dim * sizeof(float)));
        HIPCHECK(hipMalloc(&q_rot_d,    (size_t)B * q_dim * sizeof(float)));
        HIPCHECK(hipMalloc(&k_blk_d,    (size_t)B * kv_dim * sizeof(__half)));
        HIPCHECK(hipMalloc(&v_blk_d,    (size_t)B * kv_dim * sizeof(__half)));
        HIPCHECK(hipMalloc(&attn_out_d, (size_t)B * q_dim * sizeof(float)));
        HIPCHECK(hipMalloc(&o_out_d,    (size_t)B * H * sizeof(float)));
        HIPCHECK(hipMalloc(&ffn_gu_d,   (size_t)B * 2 * FF * sizeof(float)));
        HIPCHECK(hipMalloc(&packed_d, (size_t)B * std::max({FF, H, q_dim}) * sizeof(_Float16)));
        HIPCHECK(hipMalloc(&ffn_mid_d,  (size_t)B * FF * sizeof(float)));
        HIPCHECK(hipMalloc(&logits_d,   (size_t)B * vocab * sizeof(float)));
        HIPCHECK(hipMalloc(&gate_d,     (size_t)B * sel_rank * sizeof(float)));

        h_topk_ids.resize(B * 64);
        h_topk_vals.resize(B * 64);
        h_gate.resize(B * sel_rank);
        h_cond.resize(sel_rank);
        if (const char* e = std::getenv("SCORIA_GLIMMER_LINEAR")) {
            force_linear = (e[0] != '\0' && std::strcmp(e, "0") != 0);
        }
    }

    glimmer::StepGraph graph{"draft"};
    ~Impl() {
        if (st) (void)hipStreamSynchronize(st);
        graph.clear();
        if (kv_pool_d)    (void)hipFree(kv_pool_d);
        if (cap_buf_d)    (void)hipFree(cap_buf_d);
        if (inj_g_d)      (void)hipFree(inj_g_d);
        if (inj_kv_d)     (void)hipFree(inj_kv_d);
        if (h_emb_pinned) (void)hipHostFree(h_emb_pinned);
        if (res_d)        (void)hipFree(res_d);
        if (norm_d)       (void)hipFree(norm_d);
        if (conv_out_d)   (void)hipFree(conv_out_d);
        if (dyn_d)        (void)hipFree(dyn_d);
        if (qkv_d)        (void)hipFree(qkv_d);
        if (q_rot_d)      (void)hipFree(q_rot_d);
        if (k_blk_d)      (void)hipFree(k_blk_d);
        if (v_blk_d)      (void)hipFree(v_blk_d);
        if (attn_out_d)   (void)hipFree(attn_out_d);
        if (o_out_d)      (void)hipFree(o_out_d);
        if (ffn_gu_d)     (void)hipFree(ffn_gu_d);
        if (packed_d)     (void)hipFree(packed_d);
        if (ffn_mid_d)    (void)hipFree(ffn_mid_d);
        if (logits_d)     (void)hipFree(logits_d);
        if (gate_d)       (void)hipFree(gate_d);
    }

    void inject(int n_tok, int pos0) {
        if (n_tok <= 0) return;
        const int n_inp = (int)target_layers.size() * H;
        const int kv_dim = n_kv * hd;
        int done = 0;
        while (done < n_tok) {
            const int c = std::min(INJ_CHUNK, n_tok - done);
            const float* src = cap_buf_d + (size_t)done * n_inp;
            // fc: [H, n_inp] @ [c, n_inp]^T -> [c, H]
            glimmer::launch_gemm(fc, src, n_inp, inj_g_d, H, c, st);
            glimmer::rms_norm_f32<<<c, 256, 0, st>>>(inj_g_d, inj_g_d, enc_output_norm, H, rms_eps);
            for (int l = 0; l < n_layers; ++l) {
                const auto& L = layers[l];
                if (L.fused_qkv) {
                    glimmer::launch_gemm(L.kv_only, inj_g_d, H, inj_kv_d, 2 * kv_dim, c, st);
                } else {
                    glimmer::launch_gemm(L.k, inj_g_d, H, inj_kv_d,          2 * kv_dim, c, st);
                    glimmer::launch_gemm(L.v, inj_g_d, H, inj_kv_d + kv_dim, 2 * kv_dim, c, st);
                }
                glimmer::dflash2_inject_kv<<<dim3(c, n_kv), hd, 0, st>>>(
                    inj_kv_d, 2 * kv_dim, L.k_norm, L.k_cache, L.v_cache,
                    n_kv, hd, pos0 + done, swa + glimmer::rewind_guard, rope_theta, rms_eps);
            }
            done += c;
        }
    }

    glimmer::VerifyTree tree{};
    int parent[16]{};

    void draft_layers(int ctx_len, bool grouped, const glimmer::GraphStep* step) {
        const int q_dim = n_head * hd;
        const int kv_dim = n_kv * hd;
        const int qkv_dim = q_dim + 2 * kv_dim;
        const int dyn_dim = 4 * (H / conv_g);
        const float kq_scale = 1.f / std::sqrt((float)hd);
        const int bh_grid = (B * H + 255) / 256;

        // 2. 5 DFlash-2 layers (M = B = 16)
        for (int l = 0; l < n_layers; ++l) {
            const auto& L = layers[l];
            glimmer::rms_norm_f32<<<B, 256, 0, st>>>(norm_d, res_d, L.attn_norm, H, rms_eps);
            glimmer::launch_gemm(L.attn_conv_proj, norm_d, H, dyn_d, dyn_dim, B, st, packed_d);
            glimmer::dflash2_conv_k2<<<bh_grid, 256, 0, st>>>(conv_out_d, norm_d, dyn_d, L.attn_conv_base, B, H, conv_g, 0);

            if (L.fused_qkv) {
                glimmer::launch_gemm(L.qkv, conv_out_d, H, qkv_d, qkv_dim, B, st, packed_d);
            } else {
                glimmer::launch_gemm(L.q, conv_out_d, H, qkv_d,                  qkv_dim, B, st, packed_d);
                glimmer::launch_gemm(L.k, conv_out_d, H, qkv_d + q_dim,          qkv_dim, B, st, packed_d);
                glimmer::launch_gemm(L.v, conv_out_d, H, qkv_d + q_dim + kv_dim, qkv_dim, B, st, packed_d);
            }
            glimmer::dflash2_qkv_rope<<<dim3(B, n_head + n_kv), hd, 0, st>>>(
                qkv_d, qkv_dim, L.q_norm, L.k_norm, q_rot_d, k_blk_d, v_blk_d,
                n_head, n_kv, hd, ctx_len, rope_theta, rms_eps, step);

            // The gate/up buffer is idle until the FFN. Use it for split
            // attention partials, including the noncausal draft block.
            constexpr int splits = 8;
            if (grouped) {
                const int count = B * n_head * splits;
                glimmer::gqa_attn_pf_wmma<1, true, true, true><<<dim3(n_kv, B / 4, splits), hd, 0, st>>>(
                    q_rot_d, L.k_cache, L.v_cache, nullptr, 0, attn_out_d,
                    n_head, n_kv, hd, ctx_len, swa, swa + glimmer::rewind_guard, true, kq_scale, B,
                    ffn_gu_d, ffn_gu_d + count, ffn_gu_d + 2 * count, {}, k_blk_d, v_blk_d, step);
                glimmer::gqa_decode_reduce<<<dim3(n_head, B), hd, 0, st>>>(
                    ffn_gu_d, ffn_gu_d + count, ffn_gu_d + 2 * count, nullptr, attn_out_d,
                    n_head, n_kv, hd, splits);
            } else {
                glimmer::dflash2_attn_noncausal<<<dim3(n_head, B), hd, 0, st>>>(
                    q_rot_d, L.k_cache, L.v_cache, k_blk_d, v_blk_d, attn_out_d,
                    n_head, n_kv, hd, ctx_len, B, swa, kq_scale);
            }

            glimmer::launch_gemm(L.o, attn_out_d, q_dim, o_out_d, H, B, st, packed_d);
            glimmer::dflash2_conv_k2<<<bh_grid, 256, 0, st>>>(conv_out_d, o_out_d, dyn_d, L.attn_conv_base, B, H, conv_g, 1);
            glimmer::residual_add_f32<<<bh_grid, 256, 0, st>>>(res_d, conv_out_d, B * H);

            // FFN
            glimmer::rms_norm_f32<<<B, 256, 0, st>>>(norm_d, res_d, L.ffn_norm, H, rms_eps);
            glimmer::launch_gemm(L.ffn_conv_proj, norm_d, H, dyn_d, dyn_dim, B, st, packed_d);
            glimmer::dflash2_conv_k2<<<bh_grid, 256, 0, st>>>(conv_out_d, norm_d, dyn_d, L.ffn_conv_base, B, H, conv_g, 0);

            if (L.fused_gu) {
                glimmer::launch_gemm(L.gu, conv_out_d, H, ffn_gu_d, 2 * FF, B, st, packed_d);
            } else {
                glimmer::launch_gemm(L.ffn_gate, conv_out_d, H, ffn_gu_d,      2 * FF, B, st, packed_d);
                glimmer::launch_gemm(L.ffn_up,   conv_out_d, H, ffn_gu_d + FF, 2 * FF, B, st, packed_d);
            }
            const int total_ff = B * FF;
            glimmer::swiglu_fused<<<(total_ff + 255) / 256, 256, 0, st>>>(ffn_mid_d, ffn_gu_d, B, FF);
            glimmer::launch_gemm(L.ffn_down, ffn_mid_d, FF, o_out_d, H, B, st, packed_d);
            glimmer::dflash2_conv_k2<<<bh_grid, 256, 0, st>>>(conv_out_d, o_out_d, dyn_d, L.ffn_conv_base, B, H, conv_g, 1);
            glimmer::residual_add_f32<<<bh_grid, 256, 0, st>>>(res_d, conv_out_d, B * H);
        }

        // 3. Final norm + shared target lm_head + top-16 + selector_hidden
        // (dflash-Muse-Glimmer-1.5-30B has no dflash.logit_scale / softcap; llama.cpp uses raw lm_head logits)
        glimmer::rms_norm_f32<<<B, 256, 0, st>>>(norm_d, res_d, output_norm, H, rms_eps);
        glimmer::launch_gemm(target.lm_head_mat(), norm_d, H, logits_d, vocab, B, st, packed_d);
    }

    int draft(int anchor_tok, int ctx_len, int* block_out, int tree_width,
              int max_width, float p_cum) {
        tree = {};
        const int limit = (max_width > 0) ? std::min(max_width, B) : B;
        block_out[0] = anchor_tok;
        if (limit <= 1) return 1;
        // 1. Build input embeddings [anchor_tok, MASK, MASK, ..., MASK] from target's host token_embd (no embd_norm!)
        const uint8_t* emb_h = target.emb_host();
        const int emb_t = target.emb_ggml_type();
        const size_t emb_rb = target.emb_row_bytes();
        gguf_dequant_row(emb_h + (size_t)anchor_tok * emb_rb, emb_t, H, h_emb_pinned);
        gguf_dequant_row(emb_h + (size_t)mask_id    * emb_rb, emb_t, H, h_emb_pinned + H);
        for (int t = 2; t < B; ++t) {
            std::memcpy(h_emb_pinned + (size_t)t * H, h_emb_pinned + H, (size_t)H * sizeof(float));
        }
        HIPCHECK(hipMemcpyAsync(res_d, h_emb_pinned, (size_t)B * H * sizeof(float), hipMemcpyHostToDevice, st));

        const bool grouped = ctx_len >= 256 && hd == 128 && n_head == n_kv * 4 &&
                             B == 16 && 8 * n_head * (hd + 2) <= 2 * FF;
        if (graph.active() && grouped) {
            graph.run(st, {ctx_len, {}}, [&](const glimmer::GraphStep* step) {
                draft_layers(ctx_len, grouped, step);
            });
        } else {
            draft_layers(ctx_len, grouped, nullptr);
        }
        const bool narrow = sel_topk <= 16 && vocab >= 16 && vocab <= 262144 && FF >= 8448;
        const int stride = narrow ? 16 : 64;
        if (narrow) {
            glimmer::top16(logits_d, B, vocab, ffn_gu_d, st);
            HIPCHECK(hipMemcpyAsync(h_topk_vals.data(), ffn_gu_d, B * 16 * sizeof(float), hipMemcpyDeviceToHost, st));
            HIPCHECK(hipMemcpyAsync(h_topk_ids.data(), ffn_gu_d + B * 16, B * 16 * sizeof(int), hipMemcpyDeviceToHost, st));
        } else {
            glimmer_top64(logits_d, B, vocab, ffn_gu_d, FF, h_topk_vals.data(), h_topk_ids.data(), st);
        }
        glimmer::launch_gemm(sel_hidden, norm_d, H, gate_d, sel_rank, B, st);

        HIPCHECK(hipMemcpyAsync(h_gate.data(),      gate_d,      (size_t)B * sel_rank * sizeof(float), hipMemcpyDeviceToHost, st));
        HIPCHECK(hipStreamSynchronize(st));

        // 4. Score candidates on CPU using the host-resident selector tables.
        auto score = [&](int p, int prev_tok, float* __restrict__ scores) {
            const uint16_t* __restrict__ prev_row = sel_prev_host + (size_t)prev_tok * sel_rank;
            const float* __restrict__ gp = h_gate.data() + (size_t)p * sel_rank;
            float* __restrict__ cond = h_cond.data();
            for (int r = 0; r < sel_rank; ++r) {
                cond[r] = bf16_to_f32(prev_row[r]) * gp[r];
            }
            const int base = p * stride;
            for (int k = 0; k < sel_topk; ++k) {
                const int cid = h_topk_ids[base + k];
                const uint16_t* __restrict__ next_row = sel_next_host + (size_t)cid * sel_rank;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                int r = 0;
                for (; r + 7 < sel_rank; r += 8) {
                    s0 += bf16_to_f32(next_row[r + 0]) * cond[r + 0] + bf16_to_f32(next_row[r + 4]) * cond[r + 4];
                    s1 += bf16_to_f32(next_row[r + 1]) * cond[r + 1] + bf16_to_f32(next_row[r + 5]) * cond[r + 5];
                    s2 += bf16_to_f32(next_row[r + 2]) * cond[r + 2] + bf16_to_f32(next_row[r + 6]) * cond[r + 6];
                    s3 += bf16_to_f32(next_row[r + 3]) * cond[r + 3] + bf16_to_f32(next_row[r + 7]) * cond[r + 7];
                }
                float dot = (s0 + s1) + (s2 + s3);
                for (; r < sel_rank; ++r) {
                    dot += bf16_to_f32(next_row[r]) * cond[r];
                }
                scores[k] = h_topk_vals[base + k] + dot;
            }
        };
        float scores[64];
        if (tree_width < 2 || ctx_len < 511 || tree_width > 16 || tree_width > B || force_linear) {
            float cum = 1.f;
            int width = 1;
            for (int p = 1; p < limit; ++p) {
                score(p, block_out[p - 1], scores);
                int best = 0;
                float peak = scores[0];
                for (int k = 1; k < sel_topk; ++k) {
                    if (scores[k] > peak) {
                        peak = scores[k];
                        best = k;
                    }
                }
                if (p_cum > 0.f) {
                    float sum = 0.f;
                    for (int k = 0; k < sel_topk; ++k) sum += std::exp(scores[k] - peak);
                    cum /= sum;
                    // Stop before appending once cum < p_cum, while keeping at least 1 draft token (width >= 2).
                    if (p > 1 && cum < p_cum) break;
                }
                block_out[width++] = h_topk_ids[p * stride + best];
                if (p_cum > 0.f && cum < p_cum) break;
            }
            return width;
        }

        const int tw = std::min(tree_width, limit);
        if (tw < 2) return 1;

        // Fill the verification budget in descending prefix probability.
        // Every parent precedes its children, so accepted rows are ordered.
        struct Candidate { float logp; int token, parent; };
        Candidate frontier[16 * 64];
        int count = 0;
        tree.path[0] = 1;
        float prefix = 0;
        for (int i = 1; i < tw; ++i) {
            const int p = __builtin_popcount(tree.path[i - 1]);
            score(p, block_out[i - 1], scores);
            const float peak = *std::max_element(scores, scores + sel_topk);
            float sum = 0;
            for (int k = 0; k < sel_topk; ++k) sum += std::exp(scores[k] - peak);
            const float bias = prefix - peak - std::log(sum);
            for (int k = 0; k < sel_topk; ++k)
                frontier[count++] = {scores[k] + bias, h_topk_ids[p * stride + k], i - 1};
            auto best = std::max_element(frontier, frontier + count,
                [](const Candidate& a, const Candidate& b) { return a.logp < b.logp; });
            prefix = best->logp;
            block_out[i] = best->token;
            parent[i] = best->parent;
            tree.path[i] = tree.path[parent[i]] | (1u << i);
            *best = frontier[--count];
        }
        return tw;
    }
};

GlimmerDFlash2::GlimmerDFlash2(const std::string& gguf_path, GlimmerModel& target)
    : impl_(std::make_unique<Impl>(gguf_path, target)) {
    target_layers_ = impl_->target_layers;
    block_size_    = impl_->B;
    swa_           = impl_->swa;
    upload_s_      = impl_->upload_s;
}

GlimmerDFlash2::~GlimmerDFlash2() = default;

float* GlimmerDFlash2::capture_buf() const { return impl_->cap_buf_d; }
int GlimmerDFlash2::capture_buf_cap() const { return Impl::CAP_MAX; }

void GlimmerDFlash2::inject(int n_tok, int pos0) { impl_->inject(n_tok, pos0); }

int GlimmerDFlash2::draft(int anchor_tok, int ctx_len, int* block_out, int tree_width,
                          int max_width, float p_cum) {
    return impl_->draft(anchor_tok, ctx_len, block_out, tree_width, max_width, p_cum);
}

glimmer::VerifyTree GlimmerDFlash2::tree() const { return impl_->tree; }

int GlimmerDFlash2::accept(int pos, int width, int* block, const int* predictions, int& bonus) {
    int row = 0, kept = 1;
    for (int i = 1; i < width; ++i) {
        const int parent = impl_->tree.path[0] ? impl_->parent[i] : i - 1;
        if (parent == row && predictions[row] == block[i]) {
            block[kept++] = block[i];
            row = i;
        }
    }
    bonus = predictions[row];
    if (width > 1 && impl_->tree.path[0])
        impl_->target.commit_path(pos, impl_->tree.path[row], capture_buf(), target_layers_.size());
    return kept;
}

}  // namespace scoria
