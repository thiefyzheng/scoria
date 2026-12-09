#include <atomic>
#include "model.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "kernels/gdn.h"
#include "kernels/gemv.h"
#include "kernels/hc.h"
#include "kernels/moe.h"
#include "kernels/ple.h"
#include "kernels/qsa.h"
#include "nlohmann/json.hpp"

namespace scoria {

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

namespace {
__global__ void bcast4(const float* __restrict__ e, float* __restrict__ res) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < hc::HD) res[k] = e[k % hc::NE];
}
__global__ void f2h(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
template <class T> T* dalloc(size_t n) {
    T* p;
    HIPCHECK(hipMalloc(&p, n * sizeof(T)));
    HIPCHECK(hipMemset(p, 0, n * sizeof(T)));
    return p;
}
float* dupload(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    HIPCHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return p;
}
}  // namespace

struct Model::LayerW {
    bool gdn = false, ple = false;
    // hyper-connections
    const int8_t *ad_c, *md_c;
    const __half *ad_s, *md_s;
    Mat a_up, m_up;
    float *a_gam, *m_gam;
    // gdn
    Mat qkv, z, out;
    const uint16_t *pa, *pb;
    const float *conv_w, *A_log, *dt_bias, *norm_w;
    float *conv[2], *rec;
    // qsa
    Mat q, k, v, o, idx;
    qsa::Params qp;
    qsa::Cache qc;
    // moe
    const uint16_t *router, *sgate;
    const uint8_t *gu_c, *dn_c;
    const __half *gu_s, *dn_s;
    Mat sh_g, sh_u, sh_d;
    // ple
    Mat pk, pv;
    const float *p_wk, *p_wq, *p_wc, *p_cw;
};

Model::Mat Model::mat(const std::string& name) const {
    const Tensor& t = pack_.t(name);
    if (t.enc != "i8g64") throw std::runtime_error(name + ": expected i8g64, got " + t.enc);
    return Mat{(const int8_t*)t.part("codes").dev, (const __half*)t.part("scales").dev, (int)t.shape[0], (int)t.shape[1]};
}
const float* Model::f32(const std::string& name) const {
    const Tensor& t = pack_.t(name);
    if (t.enc != "f32") throw std::runtime_error(name + ": expected f32");
    return (const float*)t.part("data").dev;
}
const void* Model::raw(const std::string& name) const { return pack_.t(name).part("data").dev; }

Model::Model(const std::string& path, const ModelOptions& opt) : pack_(path), opt_(opt) {
    auto cfg = nlohmann::json::parse(pack_.config_json()).at("text_config");
    vocab_ = cfg.at("vocab_size");
    n_layers_ = cfg.at("num_hidden_layers");
    layer_types_ = cfg.at("layer_types").get<std::vector<std::string>>();
    eos_ = cfg.at("eos_token_id").is_array() ? cfg["eos_token_id"][0].get<int>() : cfg["eos_token_id"].get<int>();
    upload_s_ = pack_.upload([](const Tensor& t) { return t.name.rfind("mtp.", 0) != 0; });
    HIPCHECK(hipStreamCreate(&st_));

    auto gam = [&](const std::string& n) {
        const Part& p = pack_.t(n).part("data");
        std::vector<float> v((const float*)p.host, (const float*)(p.host + p.bytes));
        for (auto& x : v) x += 1.f;
        return dupload(v);
    };
    const int T = opt_.max_ctx;
    for (int l = 0; l < n_layers_; ++l) {
        auto* w = new LayerW();
        const std::string P = "layers." + std::to_string(l) + ".";
        w->gdn = layer_types_[l] == "linear_attention";
        for (int h = 0; h < 2; ++h) {
            const std::string H = P + (h == 0 ? "attn" : "mlp") + "_hyper_connection.";
            const Tensor& d = pack_.t(H + "down_inject");
            if (d.enc != "i8g64_t") throw std::runtime_error("down_inject enc");
            (h == 0 ? w->ad_c : w->md_c) = (const int8_t*)d.part("codes").dev;
            (h == 0 ? w->ad_s : w->md_s) = (const __half*)d.part("scales").dev;
            (h == 0 ? w->a_up : w->m_up) = mat(H + "input_mix_weight_up.weight");
            (h == 0 ? w->a_gam : w->m_gam) = gam(H + "hc_norm.weight");
        }
        if (w->gdn) {
            const std::string G = P + "linear_attn.";
            w->qkv = mat(G + "in_proj_qkv.weight");
            w->z = mat(G + "in_proj_z.weight");
            w->out = mat(G + "out_proj.weight");
            w->pa = (const uint16_t*)raw(G + "in_proj_a.weight");
            w->pb = (const uint16_t*)raw(G + "in_proj_b.weight");
            w->conv_w = f32(G + "conv1d.weight");
            w->A_log = f32(G + "A_log");
            w->dt_bias = f32(G + "dt_bias");
            w->norm_w = f32(G + "norm.weight");
            w->conv[0] = dalloc<float>(gdn::CONV * 3);
            w->conv[1] = dalloc<float>(gdn::CONV * 3);
            w->rec = dalloc<float>((size_t)gdn::NV * gdn::D * gdn::D);
        } else {
            const std::string A = P + "self_attn.";
            w->q = mat(A + "q_proj.weight");
            w->k = mat(A + "k_proj.weight");
            w->v = mat(A + "v_proj.weight");
            w->o = mat(A + "o_proj.weight");
            w->idx = mat(A + "indexer.index_qk_proj.weight");
            w->qp = qsa::Params{f32(A + "q_norm.weight"), f32(A + "k_norm.weight"), f32(A + "indexer.q_layernorm.weight"),
                                f32(A + "indexer.k_layernorm.weight"), nullptr};
            w->qc.K = dalloc<__half>((size_t)T * qsa::NKV * qsa::HD);
            w->qc.V = dalloc<__half>((size_t)T * qsa::NKV * qsa::HD);
            w->qc.Ik = dalloc<__half>((size_t)(T / qsa::GS + 1) * qsa::ID);
            w->qc.tail = dalloc<float>(qsa::GS * qsa::ID);
        }
        const std::string Mo = P + "mlp.";
        w->router = (const uint16_t*)raw(Mo + "gate.weight");
        w->sgate = (const uint16_t*)raw(Mo + "shared_expert_gate.weight");
        const Tensor &gu = pack_.t(Mo + "experts.gate_up_proj"), &dn = pack_.t(Mo + "experts.down_proj");
        w->gu_c = (const uint8_t*)gu.part("codes").dev; w->gu_s = (const __half*)gu.part("scales").dev;
        w->dn_c = (const uint8_t*)dn.part("codes").dev; w->dn_s = (const __half*)dn.part("scales").dev;
        w->sh_g = mat(Mo + "shared_expert.gate_proj.weight");
        w->sh_u = mat(Mo + "shared_expert.up_proj.weight");
        w->sh_d = mat(Mo + "shared_expert.down_proj.weight");
        if (pack_.has(P + "ple.key_proj.weight")) {
            w->ple = true;
            w->pk = mat(P + "ple.key_proj.weight");
            w->pv = mat(P + "ple.value_proj.weight");
            w->p_wk = f32(P + "ple.norm_key.weight");
            w->p_wq = f32(P + "ple.norm_query.weight");
            w->p_wc = f32(P + "ple.norm_conv.weight");
            w->p_cw = f32(P + "ple.conv1d.weight");
            auto i64 = [&](const std::string& n) {
                const Part& p = pack_.t(n).part("data");
                return std::vector<int64_t>((const int64_t*)p.host, (const int64_t*)(p.host + p.bytes));
            };
            ple_mult_ = i64(P + "ple.ple_embedding.layer_multipliers");
            ple_off_ = i64(P + "ple.ple_embedding.ngram_heads_offsets");
            ple_size_ = i64(P + "ple.ple_embedding.ngram_heads_vocab_sizes");
        }
        L_.push_back(w);
    }
    std::vector<float> inv(32);
    for (int j = 0; j < 32; ++j) inv[j] = 1.0f / powf(1e7f, (float)(2 * j) / 64.0f);
    inv_freq_ = dupload(inv);
    for (auto* w : L_) w->qp.inv_freq = inv_freq_;

    // final mixer: pad the [256, 8192] transposed down matrix to the 272-wide layout the hc kernel expects
    {
        const Tensor& d = pack_.t("hyper_connection_mixer.input_mix_weight_down.weight");
        const int np_in = 256;
        std::vector<int8_t> c((size_t)hc::HD * hc::NOP, 0);
        std::vector<uint16_t> s((size_t)(hc::HD / 64) * hc::NOP, 0);
        const int8_t* dc = (const int8_t*)d.part("codes").host;
        const uint16_t* ds = (const uint16_t*)d.part("scales").host;
        for (int k = 0; k < hc::HD; ++k) std::memcpy(&c[(size_t)k * hc::NOP], dc + (size_t)k * np_in, np_in);
        for (int g = 0; g < hc::HD / 64; ++g) std::memcpy(&s[(size_t)g * hc::NOP], ds + (size_t)g * np_in, np_in * 2);
        fin_codes_ = dalloc<int8_t>(c.size());
        fin_scales_ = dalloc<__half>(s.size());
        HIPCHECK(hipMemcpy(fin_codes_, c.data(), c.size(), hipMemcpyHostToDevice));
        HIPCHECK(hipMemcpy(fin_scales_, s.data(), s.size() * 2, hipMemcpyHostToDevice));
        gam_all_ = gam("hyper_connection_mixer.hc_norm.weight");
    }
    res_ = dalloc<float>(hc::HD);
    mixed_ = dalloc<float>(hc::NE);
    inject_ = dalloc<float>(8);
    blk_ = dalloc<float>(hc::NE);
    tmp_ = dalloc<float>(16384);
    tmp2_ = dalloc<float>(16384);
    logits_d_ = dalloc<float>(vocab_);
    hc_acc_ = dalloc<hc::Acc>(1);
    HIPCHECK(hipHostMalloc(&emb_h_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&emb_pin_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&ple_pin_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&pos_pin_, 4));
    HIPCHECK(hipHostMalloc(&out_pin_, 4));
    pos_d_ = dalloc<int>(1);
    ple_dev_ = dalloc<float>(hc::NE);
    if (const char* e = getenv("SCORIA_NO_GRAPH")) use_graph_ = !(e[0] == '1');
    if (const char* e = getenv("SCORIA_PROFILE")) prof_ = e[0] == '1';
    if (prof_) {
        use_graph_ = false;
        HIPCHECK(hipHostMalloc((void**)&pflag_, 64, hipHostMallocCoherent));
        *pflag_ = 0;
    }
    for (auto* w : L_) has_ple_ |= w->ple;
    emb_d_ = dalloc<float>(hc::NE);
    ple_key_ = dalloc<float>(hc::HD);
    ple_val_ = dalloc<float>(hc::NE);
    ple_state_ = dalloc<float>((size_t)hc::HD * ple::ST);
    ids_ = dalloc<int>(8);
    argmax_d_ = dalloc<int>(1);
    w_ = dalloc<float>(8);
    sgate_ = dalloc<float>(1);
    rlogits_ = dalloc<float>(264);
    ey_ = dalloc<float>(8 * moe::H);
    xh_ = dalloc<__half>(moe::H);
    eh_ = dalloc<__half>(8 * moe::F);
    qf_ = dalloc<float>(qsa::NH * qsa::HD);
    qgate_ = dalloc<float>(qsa::NH * qsa::HD);
    iq_ = dalloc<float>(qsa::IH * qsa::ID);
    score_ = dalloc<float>(T / qsa::GS + 1);
    selg_ = dalloc<int>(qsa::BUDGET_G);
    nsel_ = dalloc<int>(1);
    pm_ = dalloc<float>(16 * qsa::NH);
    pl_ = dalloc<float>(16 * qsa::NH);
    pacc_ = dalloc<float>((size_t)16 * qsa::NH * qsa::HD);
    logits_h_.resize(vocab_);
}

Model::~Model() {
    for (auto* w : L_) delete w;  // device buffers are released with the process (prototype)
}

void Model::reset() {
    for (auto* w : L_)
        if (w->gdn) {
            HIPCHECK(hipMemset(w->conv[0], 0, gdn::CONV * 3 * 4));
            HIPCHECK(hipMemset(w->conv[1], 0, gdn::CONV * 3 * 4));
            HIPCHECK(hipMemset(w->rec, 0, (size_t)gdn::NV * gdn::D * gdn::D * 4));
        }
    HIPCHECK(hipMemset(ple_state_, 0, (size_t)hc::HD * ple::ST * 4));
    tokens_.clear();
}

void Model::gemv(const Mat& m, const float* x, float* y) {
    // K-templated kernel: RPW2 x 8 waves for K <= 2048 (enough rows), RPW1 x 4 waves for long rows (enough waves)
    static const int mask = getenv("SCORIA_I8K_OFF") ? atoi(getenv("SCORIA_I8K_OFF")) : 0;   // debug: bit per K case
    const int bit = m.K == 512 ? 1 : m.K == 2048 ? 2 : m.K == 4096 ? 4 : m.K == 8192 ? 8 : 0;
    if (!(mask & bit)) switch (m.K) {
    case 512:  gemv::i8k<512, 1, 4><<<(m.N + 3) / 4, 128, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 2048: gemv::i8k<2048, 2><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 4096: gemv::i8k<4096, 1, 4><<<(m.N + 3) / 4, 128, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 8192: gemv::i8k<8192, 1, 4><<<(m.N + 3) / 4, 128, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    }
    constexpr int RPW = 2;
    gemv::i8g<64, RPW, true><<<(m.N + 8 * RPW - 1) / (8 * RPW), 256, 0, st_>>>(m.codes, m.scales, x, y, m.N, m.K);
}

// host: hashed n-gram rows for the token at pos -> emb_h_ (f32 [16 heads x 128]) -> emb_d_
void Model::ple_embed(int pos) {
    int seg = 0;
    for (int j = pos - 1; j >= 0; --j)
        if (tokens_[j] == eos_) { seg = j + 1; break; }
    auto sh = [&](int s) -> int64_t { const int i = pos - s; return (i >= 0 && i >= seg) ? tokens_[i] : eos_; };
    const int64_t m2 = (sh(0) * ple_mult_[0]) ^ (sh(1) * ple_mult_[1]);
    const int64_t m3 = m2 ^ (sh(2) * ple_mult_[2]);
    const Tensor& tab = pack_.t("layers.1.ple.ple_embedding.table");
    const uint8_t* base = tab.part("data").host;
    const int D = (int)tab.shape[1], nb = D / 32;
    for (int h = 0; h < 16; ++h) {
        const int64_t mixed = h < 8 ? m2 : m3;
        const int64_t row = mixed % ple_size_[h] + ple_off_[h];
        const uint8_t* r = base + (size_t)row * nb * 34;
        for (int b = 0; b < nb; ++b) {
            uint16_t dh;
            std::memcpy(&dh, r + b * 34, 2);
            const float d = (float)*reinterpret_cast<const _Float16*>(&dh);
            const int8_t* q = reinterpret_cast<const int8_t*>(r + b * 34 + 2);
            for (int j = 0; j < 32; ++j) ple_pin_[h * D + b * 32 + j] = d * q[j];
        }
    }
}

int Model::step(int token, int pos) {
    if (pos != (int)tokens_.size()) throw std::runtime_error("positions must be fed in order");
    if (pos >= opt_.max_ctx) throw std::runtime_error("context full");
    tokens_.push_back(token);
    logits_valid_ = false;
    // host staging: token embedding (bf16 row -> f32), PLE n-gram rows, position
    const uint16_t* e = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host + (size_t)token * hc::NE;
    for (int i = 0; i < hc::NE; ++i) { uint32_t u = (uint32_t)e[i] << 16; std::memcpy(&emb_pin_[i], &u, 4); }
    if (has_ple_) ple_embed(pos);
    *pos_pin_ = pos;
    const int parity = pos & 1;
    if (use_graph_) {
        if (!graph_[parity]) {
            hipGraph_t g;
            HIPCHECK(hipStreamBeginCapture(st_, hipStreamCaptureModeGlobal));
            enqueue(parity);
            HIPCHECK(hipStreamEndCapture(st_, &g));
            HIPCHECK(hipGraphInstantiate(&graph_[parity], g, nullptr, nullptr, 0));
            HIPCHECK(hipGraphDestroy(g));
        }
        HIPCHECK(hipGraphLaunch(graph_[parity], st_));
    } else {
        enqueue(parity);
    }
    HIPCHECK(hipStreamSynchronize(st_));
    if (prof_ && pos >= 8) {   // skip warm-up / capture steps
        for (int i = 1; i < pn_; ++i) {
            float ms; HIPCHECK(hipEventElapsedTime(&ms, pev_[i - 1], pev_[i]));
            if (pcat_[i] < 13) psum_[pcat_[i]] += ms;
        }
        ++psteps_;
    }
    return *out_pin_;
}

__global__ void spin_gate(volatile int* flag, int v) {
    if (threadIdx.x == 0) while (*flag < v) __builtin_amdgcn_s_sleep(2);
}

static const char* kCat[] = {"io/embed", "ple", "hc mix+combine", "gdn proj (qkv,z,a,b)", "gdn core+norm", "gdn out",
                             "qsa proj (q,k,v,idx)", "qsa index+attn", "qsa out", "moe router", "moe experts",
                             "shared expert", "final mix+head+argmax", "(gate wait)"};

void Model::mark(int cat) {
    if (!prof_) return;
    if (pn_ >= (int)pev_.size()) { hipEvent_t e; HIPCHECK(hipEventCreate(&e)); pev_.push_back(e); pcat_.push_back(0); }
    HIPCHECK(hipEventRecord(pev_[pn_], st_));
    pcat_[pn_++] = cat;
}

void Model::print_profile() const {
    if (!prof_ || !psteps_) return;
    double tot = 0; for (int c = 0; c < 13; ++c) tot += psum_[c];
    printf("profile over %d steps: %.3f ms/step (events-only timeline)\n", psteps_, tot / psteps_);
    for (int c = 0; c < 13; ++c)
        printf("  %-24s %8.1f us  %5.1f%%\n", kCat[c], 1000 * psum_[c] / psteps_, 100 * psum_[c] / tot);
}

void Model::enqueue(int parity) {
    pn_ = 0;
    auto* acc = static_cast<hc::Acc*>(hc_acc_);
    constexpr int NB = 96;
    const int score_blocks = (opt_.max_ctx / qsa::GS + 7) / 8;
    auto hc_mix = [&](const int8_t* dc, const __half* ds, const Mat& up, const float* g) {
        HIPCHECK(hipMemsetAsync(acc, 0, sizeof(hc::Acc), st_));
        hc::down_partial<<<NB, 272, 0, st_>>>(dc, ds, res_, g, acc);
        hc::up_mix<<<NB, 256, 0, st_>>>(up.codes, up.scales, acc, res_, g, mixed_, inject_);
    };
    auto combine = [&]() { hc::combine<<<hc::HD / 256, 256, 0, st_>>>(res_, blk_, inject_); };

    HIPCHECK(hipMemcpyAsync(pos_d_, pos_pin_, 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(emb_d_, emb_pin_, hc::NE * 4, hipMemcpyHostToDevice, st_));
    if (has_ple_) HIPCHECK(hipMemcpyAsync(ple_dev_, ple_pin_, hc::NE * 4, hipMemcpyHostToDevice, st_));
    mark(0);
    bcast4<<<hc::HD / 256, 256, 0, st_>>>(emb_d_, res_);
    mark(0);
    auto gate_open = [&]() { if (prof_) { std::atomic_thread_fence(std::memory_order_seq_cst); *pflag_ = pgate_; } };
    auto gate_close = [&]() {
        if (!prof_) return;
        spin_gate<<<1, 64, 0, st_>>>(pflag_, ++pgate_);
        mark(13);
    };
    for (int l = 0; l < n_layers_; ++l) {
        gate_close();
        LayerW* w = L_[l];
        if (w->ple) {
            gemv(w->pk, ple_dev_, ple_key_);
            gemv(w->pv, ple_dev_, ple_val_);
            ple::mix<<<ple::HC, 1024, 0, st_>>>(ple_key_, ple_val_, res_, w->p_wk, w->p_wq, w->p_wc, w->p_cw, ple_state_);
            mark(1);
        }
        hc_mix(w->ad_c, w->ad_s, w->a_up, w->a_gam);
        mark(2);
        if (w->gdn) {
            float *qkv = tmp_, *z = tmp_ + gdn::CONV, *ab = tmp2_ + 8192, *core = tmp2_, *o = tmp2_ + 4096;
            gemv(w->qkv, mixed_, qkv);
            gemv(w->z, mixed_, z);
            gemv::bf16<<<4, 256, 0, st_>>>(w->pa, mixed_, ab, gdn::NV, hc::NE);
            gemv::bf16<<<4, 256, 0, st_>>>(w->pb, mixed_, ab + 32, gdn::NV, hc::NE);
            mark(3);
            gdn::gdn_core<<<gdn::NV * 4, 256, 0, st_>>>(qkv, ab, ab + 32, w->conv_w, w->conv[parity],
                                                         w->conv[parity ^ 1], w->rec, w->A_log, w->dt_bias, core);
            gdn::gdn_norm_gate<<<gdn::NV, 128, 0, st_>>>(core, z, w->norm_w, o);
            mark(4);
            gemv(w->out, o, blk_);
            mark(5);
        } else {
            float *q = tmp_, *k = tmp_ + 8192, *v = k + 512, *ix = v + 512, *att = tmp2_;
            gemv(w->q, mixed_, q);
            gemv(w->k, mixed_, k);
            gemv(w->v, mixed_, v);
            gemv(w->idx, mixed_, ix);
            mark(6);
            qsa::prep<<<qsa::NH + 2 * qsa::NKV, 256, 0, st_>>>(q, k, v, w->qp, w->qc, pos_d_, qf_, qgate_);
            qsa::prep_index<<<qsa::IH + 1, qsa::ID, 0, st_>>>(ix, w->qp, w->qc, pos_d_, iq_);
            qsa::index_scores<<<score_blocks, 256, 0, st_>>>(iq_, w->qc.Ik, pos_d_, score_);
            qsa::select_topk<<<1, 1024, 0, st_>>>(score_, pos_d_, selg_, nsel_);
            qsa::attn_partial<<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pos_d_, pm_, pl_, pacc_);
            qsa::attn_combine<<<qsa::NH, 256, 0, st_>>>(pm_, pl_, pacc_, 16, qgate_, att);
            mark(7);
            gemv(w->o, att, blk_);
            mark(8);
        }
        combine();
        hc_mix(w->md_c, w->md_s, w->m_up, w->m_gam);
        mark(2);
        {   // MoE
            moe::router_logits<<<33, 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate,
                                                     mixed_, rlogits_);
            moe::router_topk<8><<<1, 256, 0, st_>>>(rlogits_, ids_, w_, sgate_);
            mark(9);
            f2h<<<moe::H / 256, 256, 0, st_>>>(mixed_, xh_, moe::H);
            moe::gateup<4><<<dim3(moe::F / 16, 8), 128, 0, st_>>>(w->gu_c, w->gu_s, ids_, xh_, eh_);
            moe::down<4><<<dim3(moe::H / 32, 8), 128, 0, st_>>>(w->dn_c, w->dn_s, ids_, eh_, ey_);
            mark(10);
            float *gu = tmp_, *h = tmp2_, *sh = tmp2_ + 1024;
            gemv(w->sh_g, mixed_, gu);
            gemv(w->sh_u, mixed_, gu + moe::F);
            moe::shexp_act<<<2, 256, 0, st_>>>(gu, h);
            gemv(w->sh_d, h, sh);
            moe::combine_shared<8><<<moe::H / 256, 256, 0, st_>>>(ey_, w_, sh, sgate_, blk_);
            mark(11);
        }
        combine();
        mark(2);
        gate_open();
    }
    gate_close();
    {   // final hyper-connection mixer (no inject) + head
        HIPCHECK(hipMemsetAsync(acc, 0, sizeof(hc::Acc), st_));
        hc::down_partial<<<NB, 272, 0, st_>>>(fin_codes_, fin_scales_, res_, gam_all_, acc);
        const Mat up = mat("hyper_connection_mixer.input_mix_weight_up.weight");
        hc::up_mix<<<NB, 256, 0, st_>>>(up.codes, up.scales, acc, res_, gam_all_, mixed_, inject_);
        gemv(mat("lm_head.weight"), mixed_, logits_d_);
        gemv::argmax<<<1, 1024, 0, st_>>>(logits_d_, vocab_, argmax_d_, nullptr);
        mark(12);
    }
    gate_open();
    HIPCHECK(hipMemcpyAsync(out_pin_, argmax_d_, 4, hipMemcpyDeviceToHost, st_));
}

const std::vector<float>& Model::logits() {
    if (!logits_valid_) {
        HIPCHECK(hipMemcpy(logits_h_.data(), logits_d_, vocab_ * 4, hipMemcpyDeviceToHost));
        logits_valid_ = true;
    }
    return logits_h_;
}

}  // namespace scoria
