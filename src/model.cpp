#include <algorithm>
#include <atomic>
#include "model.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "kernels/gdn.h"
#include "kernels/gemv.h"
#include "kernels/gemv_m.h"
#include "kernels/hc.h"
#include "kernels/moe.h"
#include "kernels/moe2.h"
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
    Mat qkv, z, out, qkvz;
    const uint16_t *pa, *pb;
    const float *conv_w, *A_log, *dt_bias, *norm_w;
    float *conv[2], *rec;
    // qsa
    Mat q, k, v, o, idx, qkvi;
    qsa::Params qp;
    qsa::Cache qc;
    // moe
    const uint16_t *router, *sgate;
    const uint8_t *gu_c, *dn_c;     // legacy merged q4 pointers (SCORIA_MOE_OLD path only)
    const __half *gu_s, *dn_s;
    moe2::EW ew_g, ew_u, ew_d;      // expert weight views for the fused kernels
    bool up5 = false, dn5 = false;
    Mat sh_g, sh_u, sh_d, sh_gu;
    // ple
    Mat pk, pv;
    const float *p_wk, *p_wq, *p_wc, *p_cw;
};

Model::Mat Model::mat(const std::string& name) const {
    const Tensor& t = pack_.t(name);
    if (t.enc != "i8g64") throw std::runtime_error(name + ": expected i8g64, got " + t.enc);
    return Mat{(const int8_t*)t.part("codes").dev, (const __half*)t.part("scales").dev, (int)t.shape[0], (int)t.shape[1]};
}
Model::Mat Model::fmat(const std::vector<std::string>& names) const {
    Mat m = mat(names.front());
    for (size_t i = 1; i < names.size(); ++i) {
        const Mat n = mat(names[i]);
        if (n.K != m.K || n.codes != m.codes + (size_t)m.N * m.K || n.scales != m.scales + (size_t)m.N * (m.K / 64))
            throw std::runtime_error("fmat: not contiguous: " + names[i]);
        m.N += n.N;
    }
    return m;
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
    // projections whose outputs are adjacent in scratch run as one GEMV over back-to-back weights
    std::vector<std::vector<std::string>> fuse;
    for (int l = 0;; ++l) {
        const std::string P = "layers." + std::to_string(l) + ".";
        if (!pack_.has(P + "mlp.gate.weight")) break;
        auto add = [&](std::vector<std::string> g) {
            for (auto& n : g) n = P + n;
            for (auto& n : g) if (!pack_.has(n)) return;
            fuse.push_back(g);
        };
        add({"linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"});
        add({"linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"});
        add({"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
             "self_attn.indexer.index_qk_proj.weight"});
        add({"mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"});
    }
    upload_s_ = pack_.upload([](const Tensor& t) { return t.name.rfind("mtp.", 0) != 0; }, fuse);
    HIPCHECK(hipStreamCreate(&st_));

    auto gam = [&](const std::string& n) {
        const Part& p = pack_.t(n).part("data");
        std::vector<float> v((const float*)p.host, (const float*)(p.host + p.bytes));
        for (auto& x : v) x += 1.f;
        return dupload(v);
    };
    const int T = opt_.max_ctx;
    if (const char* e = getenv("SCORIA_KV")) opt_.kv_bits = atoi(e);
    if (opt_.kv_bits == 0) {   // auto: fp16 K/V if it fits next to the weights (0.6 GiB kept for scratch), else int8
        size_t vfree = 0, vtot = 0;
        HIPCHECK(hipMemGetInfo(&vfree, &vtot));
        int n_qsa = 0;
        for (auto& lt : layer_types_) n_qsa += lt != "linear_attention";
        const size_t kv16 = (size_t)n_qsa * T * qsa::NKV * qsa::HD * 2 * 2;
        kv8_ = kv16 + (600ull << 20) > vfree;
    } else {
        kv8_ = opt_.kv_bits == 8;
    }
    if (getenv("SCORIA_VERBOSE")) fprintf(stderr, "K/V cache: %s\n", kv8_ ? "int8" : "fp16");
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
            w->qkvz = fmat({G + "in_proj_qkv.weight", G + "in_proj_z.weight"});
            w->out = mat(G + "out_proj.weight");
            w->pa = (const uint16_t*)raw(G + "in_proj_a.weight");
            w->pb = (const uint16_t*)raw(G + "in_proj_b.weight");
            if (w->pb != w->pa + (size_t)gdn::NV * hc::NE) throw std::runtime_error("a|b not adjacent");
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
            w->qkvi = fmat({A + "q_proj.weight", A + "k_proj.weight", A + "v_proj.weight", A + "indexer.index_qk_proj.weight"});
            w->qp = qsa::Params{f32(A + "q_norm.weight"), f32(A + "k_norm.weight"), f32(A + "indexer.q_layernorm.weight"),
                                f32(A + "indexer.k_layernorm.weight"), nullptr};
            if (kv8_) {
                w->qc.K = w->qc.V = nullptr;
                w->qc.K8 = dalloc<int8_t>((size_t)T * qsa::NKV * qsa::HD);
                w->qc.V8 = dalloc<int8_t>((size_t)T * qsa::NKV * qsa::HD);
                w->qc.Ks = dalloc<__half>((size_t)T * qsa::NKV * qsa::KVNG);
                w->qc.Vs = dalloc<__half>((size_t)T * qsa::NKV * qsa::KVNG);
            } else {
                w->qc.K = dalloc<__half>((size_t)T * qsa::NKV * qsa::HD);
                w->qc.V = dalloc<__half>((size_t)T * qsa::NKV * qsa::HD);
            }
            w->qc.Ik = dalloc<__half>((size_t)(T / qsa::GS + 1) * qsa::ID);
            w->qc.tail = dalloc<float>(qsa::GS * qsa::ID);
        }
        const std::string Mo = P + "mlp.";
        w->router = (const uint16_t*)raw(Mo + "gate.weight");
        w->sgate = (const uint16_t*)raw(Mo + "shared_expert_gate.weight");
        // routed experts: gate|up merged (q4g32) or gate and up as separate tensors (gate q4g32, up q4g32|q5g64);
        // down q4g32|q5g64
        auto ew = [&](const Tensor& t, int stride, size_t row_off) {
            const bool q5 = t.enc == "q5g64";
            if (!q5 && t.enc != "q4g32") throw std::runtime_error(t.name + ": unsupported expert encoding " + t.enc);
            const int K = (int)t.shape.back();
            return moe2::EW{(const uint8_t*)t.part("codes").dev + row_off * (K / 2),
                            q5 ? (const uint8_t*)t.part("hbits").dev + row_off * (K / 8) : nullptr,
                            (const __half*)t.part("scales").dev + row_off * (K / (q5 ? 64 : 32)), stride};
        };
        if (pack_.has(Mo + "experts.gate_up_proj")) {
            const Tensor& gu = pack_.t(Mo + "experts.gate_up_proj");
            w->gu_c = (const uint8_t*)gu.part("codes").dev; w->gu_s = (const __half*)gu.part("scales").dev;
            w->ew_g = ew(gu, 2 * moe::F, 0);
            w->ew_u = ew(gu, 2 * moe::F, moe::F);
        } else {
            const Tensor &g = pack_.t(Mo + "experts.gate_proj"), &u = pack_.t(Mo + "experts.up_proj");
            if (g.enc != "q4g32") throw std::runtime_error("expert gate must be q4g32");
            w->ew_g = ew(g, moe::F, 0);
            w->ew_u = ew(u, moe::F, 0);
            w->up5 = u.enc == "q5g64";
            w->gu_c = nullptr;
        }
        const Tensor& dn = pack_.t(Mo + "experts.down_proj");
        w->dn_c = (const uint8_t*)dn.part("codes").dev; w->dn_s = (const __half*)dn.part("scales").dev;
        w->ew_d = ew(dn, moe::H, 0);
        w->dn5 = dn.enc == "q5g64";
        w->sh_g = mat(Mo + "shared_expert.gate_proj.weight");
        w->sh_u = mat(Mo + "shared_expert.up_proj.weight");
        w->sh_gu = fmat({Mo + "shared_expert.gate_proj.weight", Mo + "shared_expert.up_proj.weight"});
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
    hc_acc_ = dalloc<hc::Acc>(3);
    HIPCHECK(hipHostMalloc(&emb_h_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&emb_pin_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&ple_pin_, hc::NE * 4));
    HIPCHECK(hipHostMalloc(&pos_pin_, 4));
    HIPCHECK(hipHostMalloc(&out_pin_, 4));
    pos_d_ = dalloc<int>(1);
    ple_dev_ = dalloc<float>(hc::NE);
    if (const char* e = getenv("SCORIA_NO_GRAPH")) use_graph_ = !(e[0] == '1');
    if (const char* e = getenv("SCORIA_PROFILE")) prof_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_MOE_OLD")) moe_old_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_MOE_PER_TOKEN")) moe_per_token_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_DUMP_IDS")) {
        ids_dump_ = fopen(e, "wb");
        use_graph_ = false;
        HIPCHECK(hipHostMalloc((void**)&ids_pin_, 8 * 64 * sizeof(int)));
    }
    if (opt_.max_ctx / qsa::GS > 64 * 1024) throw std::runtime_error("max_ctx above 256K: select_topk2 KPT too small");
    route_cnt_ = dalloc<int>(1);
    gdn_ssq_ = dalloc<float>(gdn::NV * 4);
    gdn_cnt_ = dalloc<int>(gdn::NV);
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
    {   // batch step buffers
        constexpr int B = MMAX;
        b_.res = dalloc<float>((size_t)B * hc::HD);
        b_.mixed = dalloc<float>((size_t)B * hc::NE);
        b_.inject = dalloc<float>((size_t)B * 8);
        b_.blk = dalloc<float>((size_t)B * hc::NE);
        b_.tmp = dalloc<float>((size_t)B * 16384);
        b_.tmp2 = dalloc<float>((size_t)B * 16384);
        b_.logits = dalloc<float>((size_t)B * vocab_);
        b_.emb = dalloc<float>((size_t)B * hc::NE);
        b_.ple_dev = dalloc<float>((size_t)B * hc::NE);
        b_.ple_key = dalloc<float>((size_t)B * hc::HD);
        b_.ple_val = dalloc<float>((size_t)B * hc::NE);
        b_.w = dalloc<float>((size_t)B * 8);
        b_.sgate = dalloc<float>(B);
        b_.rlogits = dalloc<float>((size_t)B * 264);
        b_.acc = dalloc<hc::Acc>((size_t)B * 3);
        b_.ids = dalloc<int>((size_t)B * 8);
        b_.pos = dalloc<int>(B);
        b_.argmax = dalloc<int>(B);
        b_.eh = dalloc<__half>((size_t)B * 8 * moe::F);
        HIPCHECK(hipHostMalloc(&b_.emb_pin, (size_t)B * hc::NE * 4));
        HIPCHECK(hipHostMalloc(&b_.ple_pin, (size_t)B * hc::NE * 4));
        HIPCHECK(hipHostMalloc(&b_.pos_pin, B * 4));
        HIPCHECK(hipHostMalloc(&b_.out_pin, B * 4));
    }
}

Model::~Model() {
    for (auto* w : L_) delete w;  // device buffers are released with the process (prototype)
}

// GDN input projections in one launch: blocks [0, nq) the fused qkv|z i8 GEMV (K = 2048, 2 rows per wave),
// blocks after that the 64 bf16 rows of a|b (a wave per row).
__global__ void __launch_bounds__(256) gdn_in(const int8_t* __restrict__ W, const __half* __restrict__ S, int N,
                                              const uint16_t* __restrict__ Wab, const float* __restrict__ x,
                                              float* __restrict__ y, float* __restrict__ ab) {
    const int nq = (N + 15) / 16, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int)blockIdx.x < nq) { gemv::i8k_rows<2048, 2>(W, S, x, y, N, (blockIdx.x * 8 + wave) * 2); return; }
    const int row = (blockIdx.x - nq) * 8 + wave;
    if (row >= 2 * gdn::NV) return;
    const uint16_t* w = Wab + (size_t)row * hc::NE;
    uint4 v[hc::NE / 256];
#pragma unroll
    for (int i = 0; i < hc::NE / 256; ++i) v[i] = *reinterpret_cast<const uint4*>(w + i * 256 + lane * 8);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < hc::NE / 256; ++i) {
        const int k = i * 256 + lane * 8;
        const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            a += __uint_as_float(u[j] << 16) * x[k + 2 * j] + __uint_as_float(u[j] & 0xffff0000u) * x[k + 2 * j + 1];
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0) ab[row] = a;
}

__global__ void fill_rand(__half* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
        p[i] = __float2half(((h & 0xffff) / 65536.f - 0.5f) * 3.f);
    }
}

void Model::seek(int pos) {
    uint32_t seed = 1;
    for (auto* w : L_) {
        if (w->gdn) continue;
        if (kv8_) {   // random codes and scales (timing only)
            fill_rand<<<1024, 256, 0, st_>>>(reinterpret_cast<__half*>(w->qc.K8), (size_t)pos * qsa::NKV * qsa::HD / 2, seed++);
            fill_rand<<<1024, 256, 0, st_>>>(reinterpret_cast<__half*>(w->qc.V8), (size_t)pos * qsa::NKV * qsa::HD / 2, seed++);
            fill_rand<<<1024, 256, 0, st_>>>(w->qc.Ks, (size_t)pos * qsa::NKV * qsa::KVNG, seed++);
            fill_rand<<<1024, 256, 0, st_>>>(w->qc.Vs, (size_t)pos * qsa::NKV * qsa::KVNG, seed++);
        } else {
            fill_rand<<<1024, 256, 0, st_>>>(w->qc.K, (size_t)pos * qsa::NKV * qsa::HD, seed++);
            fill_rand<<<1024, 256, 0, st_>>>(w->qc.V, (size_t)pos * qsa::NKV * qsa::HD, seed++);
        }
        fill_rand<<<1024, 256, 0, st_>>>(w->qc.Ik, (size_t)(pos / qsa::GS) * qsa::ID, seed++);
    }
    HIPCHECK(hipStreamSynchronize(st_));
    tokens_.resize(pos, 0);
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
    // K = 2048: i8k, 2 rows per wave, all loads in flight; K = 4096: i8s split-K (8 waves share a row and each
    // loads its x slice once). Cold-cache numbers in bench/dense_cold.cpp.
    switch (m.K) {
    case 2048: gemv::i8k<2048, 2><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 4096: gemv::i8s<4096, 1><<<m.N, 256, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 512:  gemv::i8k<512, 1, 4><<<(m.N + 3) / 4, 128, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    case 8192: gemv::i8s<8192, 1><<<m.N, 512, 0, st_>>>(m.codes, m.scales, x, y, m.N); return;
    }
    constexpr int RPW = 2;
    gemv::i8g<64, RPW, true><<<(m.N + 8 * RPW - 1) / (8 * RPW), 256, 0, st_>>>(m.codes, m.scales, x, y, m.N, m.K);
}

// host: hashed n-gram rows for the token at pos -> emb_h_ (f32 [16 heads x 128]) -> emb_d_
void Model::ple_embed(int pos) { ple_embed_to(pos, ple_pin_); }

void Model::ple_embed_to(int pos, float* dst) {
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
            for (int j = 0; j < 32; ++j) dst[h * D + b * 32 + j] = d * q[j];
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
    if (ids_dump_) fwrite(ids_pin_, sizeof(int), 8 * n_layers_, ids_dump_);
    if (prof_ && pos >= 8) {   // skip warm-up / capture steps
        for (int i = 1; i < pn_; ++i) {
            float ms; HIPCHECK(hipEventElapsedTime(&ms, pev_[i - 1], pev_[i]));
            psum_[plab_[i]] += ms;
            pcnt_[plab_[i]] += 1;
        }
        ++psteps_;
    }
    return *out_pin_;
}

__global__ void spin_gate(volatile int* flag, int v) {
    if (threadIdx.x == 0) while (*flag < v) __builtin_amdgcn_s_sleep(2);
}

// SCORIA_SKIP=a,b,...: drop those kernel classes from the step (garbage output; for subtraction timing only)
static bool skip(const char* what) {
    static const std::string list = getenv("SCORIA_SKIP") ? std::string(",") + getenv("SCORIA_SKIP") + "," : "";
    return !list.empty() && list.find(std::string(",") + what + ",") != std::string::npos;
}

void Model::mark(const char* label) {
    if (!prof_) return;
    if (pn_ >= (int)pev_.size()) { hipEvent_t e; HIPCHECK(hipEventCreate(&e)); pev_.push_back(e); plab_.push_back(nullptr); }
    HIPCHECK(hipEventRecord(pev_[pn_], st_));
    plab_[pn_++] = label;
}

void Model::print_profile() const {
    if (!prof_ || !psteps_) return;
    double tot = 0;
    std::vector<std::pair<double, std::string>> v;
    for (auto& [k, t] : psum_) if (k[0] != '(') { tot += t; v.push_back({t, k}); }
    std::sort(v.rbegin(), v.rend());
    printf("profile over %d steps: %.3f ms/step of kernels (gaps excluded, ~1 us event cost per row-entry)\n", psteps_, tot / psteps_);
    for (auto& [t, k] : v)
        printf("  %-26s %8.1f us/step  %5.1f%%  (%d per step, %.1f us each)\n", k.c_str(), 1000 * t / psteps_, 100 * t / tot,
               pcnt_.at(k) / psteps_, 1000 * t / pcnt_.at(k));
}

void Model::enqueue(int parity) {
    pn_ = 0;
    auto* acc = static_cast<hc::Acc*>(hc_acc_);
    constexpr int NB = 96;
    constexpr int NBU = NB;
    const int score_blocks = (opt_.max_ctx / qsa::GS + 7) / 8;
    // hc accumulators: mix m of the step uses acc[m & 1] (the final mixer acc[2]); each up_mix zeroes the buffer of
    // the next mix, which nothing reads at that point. The pending residual combine (res += blk * inject) is applied
    // by the next down_partial.
    int mix_i = 0;
    const int n_mix = 2 * n_layers_;
    auto acc_of = [&](int m) { return m == n_mix ? acc + 2 : m == n_mix + 1 ? acc : acc + (m & 1); };
    bool pending = false;
    auto hc_mix = [&](const int8_t* dc, const __half* ds, const Mat& up, const float* g) {
        hc::Acc* a = acc_of(mix_i);
        hc::down_partial<<<NB, 272, 0, st_>>>(dc, ds, res_, g, a, pending ? blk_ : nullptr, inject_);
        mark("hc down_partial");
        hc::up_mix<<<NBU, 256, 0, st_>>>(up.codes, up.scales, a, res_, g, mixed_, inject_, acc_of(mix_i + 1));
        mark("hc up_mix");
        ++mix_i;
        pending = false;
    };
    auto combine = [&]() { pending = true; };

    HIPCHECK(hipMemcpyAsync(pos_d_, pos_pin_, 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(emb_d_, emb_pin_, hc::NE * 4, hipMemcpyHostToDevice, st_));
    if (has_ple_) HIPCHECK(hipMemcpyAsync(ple_dev_, ple_pin_, hc::NE * 4, hipMemcpyHostToDevice, st_));
    mark("(start)");
    bcast4<<<hc::HD / 256, 256, 0, st_>>>(emb_d_, res_);
    mark("io/embed");
    auto gate_open = [&]() { if (prof_) { std::atomic_thread_fence(std::memory_order_seq_cst); *pflag_ = pgate_; } };
    auto gate_close = [&]() {
        if (!prof_) return;
        spin_gate<<<1, 64, 0, st_>>>(pflag_, ++pgate_);
    };
    for (int l = 0; l < n_layers_; ++l) {
        gate_close();
        LayerW* w = L_[l];
        if (w->ple) {
            if (pending) { hc::combine<<<hc::HD / 256, 256, 0, st_>>>(res_, blk_, inject_); pending = false; }
            gemv(w->pk, ple_dev_, ple_key_);
            gemv(w->pv, ple_dev_, ple_val_);
            ple::mix<<<ple::HC, 1024, 0, st_>>>(ple_key_, ple_val_, res_, w->p_wk, w->p_wq, w->p_wc, w->p_cw, ple_state_);
            mark("ple");
        }
        hc_mix(w->ad_c, w->ad_s, w->a_up, w->a_gam);
        if (w->gdn) {
            float *qkv = tmp_, *z = tmp_ + gdn::CONV, *ab = tmp2_ + 8192, *core = tmp2_, *o = tmp2_ + 4096;
            if (z != qkv + w->qkv.N) throw std::runtime_error("qkv|z scratch not adjacent");
            gdn_in<<<(w->qkvz.N + 15) / 16 + 2 * gdn::NV / 8, 256, 0, st_>>>(w->qkvz.codes, w->qkvz.scales, w->qkvz.N,
                                                                              w->pa, mixed_, qkv, ab);
            mark("gdn in (qkvz + a|b)");
            gdn::gdn_core<<<gdn::NV * 4, 256, 0, st_>>>(qkv, ab, ab + 32, w->conv_w, w->conv[parity], w->conv[parity ^ 1],
                                                         w->rec, w->A_log, w->dt_bias, core, z, w->norm_w, o,
                                                         gdn_ssq_, gdn_cnt_);
            mark("gdn core+norm_gate");
            if (!skip("gdnout")) gemv(w->out, o, blk_);
            mark("gdn out gemv");
        } else {
            float *q = tmp_, *k = tmp_ + 8192, *v = k + 512, *ix = v + 512, *att = tmp2_;
            if (k != q + w->q.N || v != k + w->k.N || ix != v + w->v.N) throw std::runtime_error("q|k|v|idx scratch");
            if (!skip("qkvi")) gemv(w->qkvi, mixed_, q);
            mark("qsa qkvi gemv");
            if (!skip("qsaattn")) {
            qsa::prep<<<qsa::NH + 2 * qsa::NKV, 256, 0, st_>>>(q, k, v, w->qp, w->qc, pos_d_, qf_, qgate_);
            qsa::prep_index<<<qsa::IH + 1, qsa::ID, 0, st_>>>(ix, w->qp, w->qc, pos_d_, iq_);
            mark("qsa prep+prep_index");
            qsa::index_scores<<<score_blocks, 256, 0, st_>>>(iq_, w->qc.Ik, pos_d_, score_);
            mark("qsa index_scores");
            qsa::select_topk2<<<1, 1024, 0, st_>>>(score_, pos_d_, selg_, nsel_);
            mark("qsa select");
            if (kv8_) qsa::attn_partial<true><<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pos_d_, pm_, pl_, pacc_);
            else qsa::attn_partial<<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pos_d_, pm_, pl_, pacc_);
            qsa::attn_combine<<<qsa::NH, 256, 0, st_>>>(pm_, pl_, pacc_, 16, qgate_, att);
            mark("qsa attn");
            }
            if (!skip("qsao")) gemv(w->o, att, blk_);
            mark("qsa o gemv");
        }
        combine();
        hc_mix(w->md_c, w->md_s, w->m_up, w->m_gam);
        if (!moe_old_) {   // MoE, fused: route | gate-up (+ shared gate|up) | down over all 9 experts + combine
            if (!skip("route")) moe2::route<<<33, 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate, mixed_,
                                             rlogits_, route_cnt_, ids_, w_, sgate_);
            mark("moe2 route");
            if (ids_dump_) {   // debug (SCORIA_DUMP_IDS, non-graph): routed expert ids per layer
                HIPCHECK(hipMemcpyAsync(ids_pin_ + 8 * l, ids_, 32, hipMemcpyDeviceToHost, st_));
            }
            float* sgu = tmp_;
            if (w->up5) moe2::gateup<moe2::GU_RPW, true><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                w->ew_g, w->ew_u, ids_, mixed_, eh_, w->sh_gu.codes, w->sh_gu.scales, sgu);
            else moe2::gateup<moe2::GU_RPW, false><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                w->ew_g, w->ew_u, ids_, mixed_, eh_, w->sh_gu.codes, w->sh_gu.scales, sgu);
            mark("moe2 gateup");
            if (w->dn5) moe2::down<1, 8, true><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids_, w_, eh_, w->sh_d.codes,
                                                                           w->sh_d.scales, sgu, sgate_, blk_);
            else moe2::down<1, 8, false><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids_, w_, eh_, w->sh_d.codes,
                                                                     w->sh_d.scales, sgu, sgate_, blk_);
            mark("moe2 down");
        } else {
            if (!w->gu_c || w->dn5) throw std::runtime_error("SCORIA_MOE_OLD needs merged q4g32 experts");
            moe::router_logits<<<33, 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate,
                                                     mixed_, rlogits_);
                                                     mark("moe router_logits");
            moe::router_topk<8><<<1, 256, 0, st_>>>(rlogits_, ids_, w_, sgate_);
            mark("moe router_topk");
            f2h<<<moe::H / 256, 256, 0, st_>>>(mixed_, xh_, moe::H);
            mark("moe f2h");
            moe::gateup<4><<<dim3(moe::F / 16, 8), 128, 0, st_>>>(w->gu_c, w->gu_s, ids_, xh_, eh_);
            mark("moe gateup");
            moe::down<4><<<dim3(moe::H / 32, 8), 128, 0, st_>>>(w->dn_c, w->dn_s, ids_, eh_, ey_);
            mark("moe down");
            float *gu = tmp_, *h = tmp2_, *sh = tmp2_ + 1024;
            gemv(w->sh_gu, mixed_, gu);
            mark("shexp gu gemv");
            moe::shexp_act<<<2, 256, 0, st_>>>(gu, h);
            mark("shexp act");
            gemv(w->sh_d, h, sh);
            mark("shexp down gemv");
            moe::combine_shared<8><<<moe::H / 256, 256, 0, st_>>>(ey_, w_, sh, sgate_, blk_);
            mark("moe combine_shared");
        }
        combine();
        gate_open();
    }
    gate_close();
    {   // final hyper-connection mixer (no inject) + head
        if (mix_i != n_mix) throw std::runtime_error("hc mix count");
        hc::down_partial<<<NB, 272, 0, st_>>>(fin_codes_, fin_scales_, res_, gam_all_, acc_of(n_mix),
                                               pending ? blk_ : nullptr, inject_);
        mark("final hc down");
        const Mat up = mat("hyper_connection_mixer.input_mix_weight_up.weight");
        hc::up_mix<<<NBU, 256, 0, st_>>>(up.codes, up.scales, acc_of(n_mix), res_, gam_all_, mixed_, inject_,
                                        acc_of(n_mix + 1));
        mark("final hc up");
        if (!skip("head")) gemv(mat("lm_head.weight"), mixed_, logits_d_);
        mark("lm_head gemv");
        gemv::argmax<<<1, 1024, 0, st_>>>(logits_d_, vocab_, argmax_d_, nullptr);
        mark("argmax");
    }
    gate_open();
    HIPCHECK(hipMemcpyAsync(out_pin_, argmax_d_, 4, hipMemcpyDeviceToHost, st_));
}

// GDN a|b rows for M tokens (the bf16 half of gdn_in, same arithmetic). grid (2*NV/8, M), block 256.
__global__ void __launch_bounds__(256) gdn_ab_m(const uint16_t* __restrict__ Wab, const float* __restrict__ xb, int xs,
                                                float* __restrict__ abb, int ys) {
    const float* x = xb + (size_t)blockIdx.y * xs;
    float* ab = abb + (size_t)blockIdx.y * ys;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= 2 * gdn::NV) return;
    const uint16_t* w = Wab + (size_t)row * hc::NE;
    uint4 v[hc::NE / 256];
#pragma unroll
    for (int i = 0; i < hc::NE / 256; ++i) v[i] = *reinterpret_cast<const uint4*>(w + i * 256 + lane * 8);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < hc::NE / 256; ++i) {
        const int k = i * 256 + lane * 8;
        const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            a += __uint_as_float(u[j] << 16) * x[k + 2 * j] + __uint_as_float(u[j] & 0xffff0000u) * x[k + 2 * j + 1];
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor(a, o, 32);
    if (lane == 0) ab[row] = a;
}

void Model::gemv_m(const Mat& m, const float* x, int xs, float* y, int ys, int M) {
#define SC_GM(MM) \
    case MM: \
        if (m.K == 2048) { gemv::i8k_m<2048, 2, MM><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.scales, x, xs, y, ys, m.N); return; } \
        if (m.K == 4096) { gemv::i8s_m<4096, 1, MM><<<m.N, 256, 0, st_>>>(m.codes, m.scales, x, xs, y, ys, m.N); return; } \
        break;
    switch (M) { SC_GM(1) SC_GM(2) SC_GM(3) SC_GM(4) SC_GM(5) SC_GM(6) SC_GM(7) SC_GM(8) }
#undef SC_GM
    for (int t = 0; t < M; ++t) gemv(m, x + (size_t)t * xs, y + (size_t)t * ys);
}

void Model::step_batch(const int* tokens, int M, int pos0, int* out) {
    if (M < 1 || M > MMAX) throw std::runtime_error("step_batch: M out of range");
    if (pos0 != (int)tokens_.size()) throw std::runtime_error("positions must be fed in order");
    if (pos0 + M > opt_.max_ctx) throw std::runtime_error("context full");
    for (int t = 0; t < M; ++t) tokens_.push_back(tokens[t]);
    logits_valid_ = false;
    blogits_m_ = -1;
    const uint16_t* E = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host;
    for (int t = 0; t < M; ++t) {
        const uint16_t* e = E + (size_t)tokens[t] * hc::NE;
        float* dst = b_.emb_pin + (size_t)t * hc::NE;
        for (int i = 0; i < hc::NE; ++i) { uint32_t u = (uint32_t)e[i] << 16; std::memcpy(&dst[i], &u, 4); }
        if (has_ple_) ple_embed_to(pos0 + t, b_.ple_pin + (size_t)t * hc::NE);
        b_.pos_pin[t] = pos0 + t;
    }
    const int parity0 = pos0 & 1;
    if (use_graph_) {
        hipGraphExec_t& ge = bgraph_[M * 2 + parity0];
        if (!ge) {
            hipGraph_t g;
            HIPCHECK(hipStreamBeginCapture(st_, hipStreamCaptureModeGlobal));
            enqueue_batch(M, parity0);
            HIPCHECK(hipStreamEndCapture(st_, &g));
            HIPCHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            HIPCHECK(hipGraphDestroy(g));
        }
        HIPCHECK(hipGraphLaunch(ge, st_));
    } else {
        enqueue_batch(M, parity0);
    }
    HIPCHECK(hipStreamSynchronize(st_));
    for (int t = 0; t < M; ++t) out[t] = b_.out_pin[t];
}

const std::vector<float>& Model::batch_logits(int m) {
    if (blogits_m_ != m) {
        blogits_h_.resize(vocab_);
        HIPCHECK(hipMemcpy(blogits_h_.data(), b_.logits + (size_t)m * vocab_, (size_t)vocab_ * 4, hipMemcpyDeviceToHost));
        blogits_m_ = m;
    }
    return blogits_h_;
}

// The M-token step. Weight-streaming stages (dense projections, lm_head) run once over all M tokens; stages that
// carry state from token to token (PLE conv, GDN recurrence + conv, QSA caches) and the hc mixes run per token in
// order, so token t sees exactly the state a single step at its position would.
void Model::enqueue_batch(int M, int parity0) {
    auto* A = static_cast<hc::Acc*>(b_.acc);
    constexpr int NB = 96, TS = 16384;
    const int score_blocks = (opt_.max_ctx / qsa::GS + 7) / 8;
    const int n_mix = 2 * n_layers_;
    int mix_i = 0;
    bool pending = false;
    auto acc_of = [&](int t, int m) { hc::Acc* a = A + 3 * t; return m == n_mix ? a + 2 : m == n_mix + 1 ? a : a + (m & 1); };
    auto R = [&](int t) { return b_.res + (size_t)t * hc::HD; };
    auto MX = [&](int t) { return b_.mixed + (size_t)t * hc::NE; };
    auto INJ = [&](int t) { return b_.inject + (size_t)t * 8; };
    auto BLK = [&](int t) { return b_.blk + (size_t)t * hc::NE; };
    auto TMP = [&](int t) { return b_.tmp + (size_t)t * TS; };
    auto TMP2 = [&](int t) { return b_.tmp2 + (size_t)t * TS; };
    auto hc_mix = [&](const int8_t* dc, const __half* ds, const Mat& up, const float* g) {
        for (int t = 0; t < M; ++t) {
            hc::down_partial<<<NB, 272, 0, st_>>>(dc, ds, R(t), g, acc_of(t, mix_i), pending ? BLK(t) : nullptr, INJ(t));
            hc::up_mix<<<NB, 256, 0, st_>>>(up.codes, up.scales, acc_of(t, mix_i), R(t), g, MX(t), INJ(t), acc_of(t, mix_i + 1));
        }
        ++mix_i;
        pending = false;
    };

    HIPCHECK(hipMemcpyAsync(b_.pos, b_.pos_pin, M * 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(b_.emb, b_.emb_pin, (size_t)M * hc::NE * 4, hipMemcpyHostToDevice, st_));
    if (has_ple_) HIPCHECK(hipMemcpyAsync(b_.ple_dev, b_.ple_pin, (size_t)M * hc::NE * 4, hipMemcpyHostToDevice, st_));
    for (int t = 0; t < M; ++t) bcast4<<<hc::HD / 256, 256, 0, st_>>>(b_.emb + (size_t)t * hc::NE, R(t));
    for (int l = 0; l < n_layers_; ++l) {
        LayerW* w = L_[l];
        if (w->ple) {
            if (pending) {
                for (int t = 0; t < M; ++t) hc::combine<<<hc::HD / 256, 256, 0, st_>>>(R(t), BLK(t), INJ(t));
                pending = false;
            }
            gemv_m(w->pk, b_.ple_dev, hc::NE, b_.ple_key, hc::HD, M);
            gemv_m(w->pv, b_.ple_dev, hc::NE, b_.ple_val, hc::NE, M);
            for (int t = 0; t < M; ++t)
                ple::mix<<<ple::HC, 1024, 0, st_>>>(b_.ple_key + (size_t)t * hc::HD, b_.ple_val + (size_t)t * hc::NE, R(t),
                                                    w->p_wk, w->p_wq, w->p_wc, w->p_cw, ple_state_);
        }
        hc_mix(w->ad_c, w->ad_s, w->a_up, w->a_gam);
        if (w->gdn) {
            // per token: qkv = tmp, z = tmp + CONV, ab = tmp2 + 8192, core = tmp2, o = tmp2 + 4096
            gemv_m(w->qkvz, MX(0), hc::NE, TMP(0), TS, M);
            gdn_ab_m<<<dim3(2 * gdn::NV / 8, M), 256, 0, st_>>>(w->pa, MX(0), hc::NE, TMP2(0) + 8192, TS);
            for (int t = 0; t < M; ++t) {
                const int par = parity0 ^ (t & 1);
                float *qkv = TMP(t), *z = TMP(t) + gdn::CONV, *ab = TMP2(t) + 8192, *core = TMP2(t), *o = TMP2(t) + 4096;
                gdn::gdn_core<<<gdn::NV * 4, 256, 0, st_>>>(qkv, ab, ab + 32, w->conv_w, w->conv[par], w->conv[par ^ 1],
                                                             w->rec, w->A_log, w->dt_bias, core, z, w->norm_w, o,
                                                             gdn_ssq_, gdn_cnt_);
            }
            gemv_m(w->out, TMP2(0) + 4096, TS, BLK(0), hc::NE, M);
        } else {
            // per token: q = tmp, k = tmp + 8192, v = k + 512, ix = v + 512; att = tmp2
            gemv_m(w->qkvi, MX(0), hc::NE, TMP(0), TS, M);
            for (int t = 0; t < M; ++t) {
                float *q = TMP(t), *k = q + 8192, *v = k + 512, *ix = v + 512;
                const int* pp = b_.pos + t;
                qsa::prep<<<qsa::NH + 2 * qsa::NKV, 256, 0, st_>>>(q, k, v, w->qp, w->qc, pp, qf_, qgate_);
                qsa::prep_index<<<qsa::IH + 1, qsa::ID, 0, st_>>>(ix, w->qp, w->qc, pp, iq_);
                qsa::index_scores<<<score_blocks, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_);
                qsa::select_topk2<<<1, 1024, 0, st_>>>(score_, pp, selg_, nsel_);
                if (kv8_) qsa::attn_partial<true><<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pp, pm_, pl_, pacc_);
                else qsa::attn_partial<<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pp, pm_, pl_, pacc_);
                qsa::attn_combine<<<qsa::NH, 256, 0, st_>>>(pm_, pl_, pacc_, 16, qgate_, TMP2(t));
            }
            gemv_m(w->o, TMP2(0), TS, BLK(0), hc::NE, M);
        }
        pending = true;
        hc_mix(w->md_c, w->md_s, w->m_up, w->m_gam);
        for (int t = 0; t < M; ++t)   // routing per token (the router is 1 MB of bf16)
            moe2::route<<<33, 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate, MX(t),
                                             b_.rlogits + 264 * t, route_cnt_, b_.ids + 8 * t, b_.w + 8 * t, b_.sgate + t);
        if (moe_per_token_) {
            for (int t = 0; t < M; ++t) {
                int* ids = b_.ids + 8 * t;
                float *wt = b_.w + 8 * t, *sg = b_.sgate + t, *sgu = TMP(t);
                __half* eh = b_.eh + (size_t)t * 8 * moe::F;
                if (w->up5) moe2::gateup<moe2::GU_RPW, true><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                    w->ew_g, w->ew_u, ids, MX(t), eh, w->sh_gu.codes, w->sh_gu.scales, sgu);
                else moe2::gateup<moe2::GU_RPW, false><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                    w->ew_g, w->ew_u, ids, MX(t), eh, w->sh_gu.codes, w->sh_gu.scales, sgu);
                if (w->dn5) moe2::down<1, 8, true><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids, wt, eh, w->sh_d.codes,
                                                                               w->sh_d.scales, sgu, sg, BLK(t));
                else moe2::down<1, 8, false><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids, wt, eh, w->sh_d.codes,
                                                                         w->sh_d.scales, sgu, sg, BLK(t));
            }
        } else {
#define SC_MOE(MM) \
            case MM: \
                if (w->up5) moe2::gateup_m<MM, true><<<8 * MM * (moe::F / 4) + moe2::SH_BLOCKS, 128, 0, st_>>>( \
                    w->ew_g, w->ew_u, b_.ids, MX(0), hc::NE, b_.eh, w->sh_gu.codes, w->sh_gu.scales, TMP(0), TS); \
                else moe2::gateup_m<MM, false><<<8 * MM * (moe::F / 4) + moe2::SH_BLOCKS, 128, 0, st_>>>( \
                    w->ew_g, w->ew_u, b_.ids, MX(0), hc::NE, b_.eh, w->sh_gu.codes, w->sh_gu.scales, TMP(0), TS); \
                if (w->dn5) moe2::down_m<MM, true><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, b_.ids, b_.w, b_.eh, \
                    w->sh_d.codes, w->sh_d.scales, TMP(0), TS, b_.sgate, BLK(0), hc::NE); \
                else moe2::down_m<MM, false><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, b_.ids, b_.w, b_.eh, \
                    w->sh_d.codes, w->sh_d.scales, TMP(0), TS, b_.sgate, BLK(0), hc::NE); \
                break;
            switch (M) { SC_MOE(1) SC_MOE(2) SC_MOE(3) SC_MOE(4) SC_MOE(5) SC_MOE(6) SC_MOE(7) SC_MOE(8) }
#undef SC_MOE
        }
        pending = true;
    }
    if (mix_i != n_mix) throw std::runtime_error("hc mix count");
    const Mat up = mat("hyper_connection_mixer.input_mix_weight_up.weight");
    for (int t = 0; t < M; ++t) {
        hc::down_partial<<<NB, 272, 0, st_>>>(fin_codes_, fin_scales_, R(t), gam_all_, acc_of(t, n_mix),
                                               pending ? BLK(t) : nullptr, INJ(t));
        hc::up_mix<<<NB, 256, 0, st_>>>(up.codes, up.scales, acc_of(t, n_mix), R(t), gam_all_, MX(t), INJ(t),
                                        acc_of(t, n_mix + 1));
    }
    gemv_m(mat("lm_head.weight"), MX(0), hc::NE, b_.logits, vocab_, M);
    gemv::argmax_m<<<M, 1024, 0, st_>>>(b_.logits, (size_t)vocab_, vocab_, b_.argmax);
    HIPCHECK(hipMemcpyAsync(b_.out_pin, b_.argmax, M * 4, hipMemcpyDeviceToHost, st_));
}

const std::vector<float>& Model::logits() {
    if (!logits_valid_) {
        HIPCHECK(hipMemcpy(logits_h_.data(), logits_d_, vocab_ * 4, hipMemcpyDeviceToHost));
        logits_valid_ = true;
    }
    return logits_h_;
}

}  // namespace scoria
