#include <sys/mman.h>
#include <unistd.h>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <thread>
#include "kernels/kvbits.h"
#include "model.h"
#ifdef SCORIA_CUDA
#include "cuda_stage.h"
#include "dflash_5060m.h"
#else
namespace scoria {
class CudaStage {
public:
    int split_layer() const { return 0; }
    void reset() {}
    void suspend_for_vision(int) {}
    void resume_after_vision() {}
    void wait_slot_free(int) {}
    void submit_chunk(int, const uint16_t*, int, int, const int*, int) {}
    void finish_and_get_last_res(float*) {}
    void export_gdn_state(int, float*, float*) {}
    void export_qsa_cache(int, int, uint16_t*, uint16_t*, uint16_t*, float*) {}
};
class DFlash5060M {
public:
    const std::vector<int>& tap_layers() const { static std::vector<int> e; return e; }
    void reset() {}
    void feed_context(const uint16_t*, int, int) {}
    void draft_round(const uint16_t*, int, int, int, int, const uint16_t*, int*, float*) {}
};
}  // namespace scoria
#endif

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
#include "kernels/mixroute.h"
#include "kernels/ple.h"
#include "kernels/qsa.h"
#include "kernels/sample.h"
#include "kernels/gemm_pf.h"
#include "kernels/ops_pf.h"
#include "kernels/moe_pf.h"
#include "kernels/gdn_pf.h"
#include "kernels/qsa_pf.h"
#include "nlohmann/json.hpp"

namespace scoria {
static int hc_nb() { static const int v = getenv("SCORIA_HC_NB") ? atoi(getenv("SCORIA_HC_NB")) : 96; return v; }
// SCORIA_HC_OLD=1: the hc mix as two launches (down_partial, up_mix) instead of the fused hc::mix
static int hc_nu(int dflt) { static const int v = getenv("SCORIA_HC_NU") ? atoi(getenv("SCORIA_HC_NU")) : 0; return v ? v : dflt; }
static bool hc_old() { static const bool v = getenv("SCORIA_HC_OLD") && getenv("SCORIA_HC_OLD")[0] == '1'; return v; }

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
    hipError_t e = hipMalloc(&p, n * sizeof(T));
    if (e != hipSuccess) {
        size_t vf = 0, vt = 0;
        (void)hipMemGetInfo(&vf, &vt);
        throw std::runtime_error(std::string("hipMalloc(") + std::to_string(n * sizeof(T)) +
                                 " B; free=" + std::to_string(vf >> 20) + " MiB): " + hipGetErrorString(e));
    }
    HIPCHECK(hipMemset(p, 0, n * sizeof(T)));
    return p;
}
float* dupload(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    HIPCHECK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return p;
}
}  // namespace

struct Model::KVBitsState {
    static constexpr int MAX_PF = 4096;
    static constexpr int DEC_ROWS = Model::MMAX;
    static constexpr int S_DEC = 16;
    static constexpr int MAX_SPLITS = DEC_ROWS * S_DEC;

    int T = 0;
    __half *W_enc = nullptr, *W_dec_K = nullptr, *W_dec_V = nullptr;
    float *mu_K = nullptr, *mu_V = nullptr;
    kvbits::CodeCache cc{};
    // Decode/verify workspace (prefill uses PrefillBuf::kv_ws overlaid on rslot_arena_ & scratch)
    float *z_raw = nullptr;
    float *q_z = nullptr, *q_bias = nullptr;
    float *pm = nullptr, *pl_tot = nullptr, *pl_comp = nullptr;
    float *pacc_z = nullptr, *pacc_v = nullptr;
    float *l_tot = nullptr, *l_comp = nullptr;
    float *acc_z = nullptr, *acc_v = nullptr;

    kvbits::CodecLayer layer(int qsa_l) const {
        using namespace kvbits;
        return CodecLayer{
            W_dec_K + (size_t)qsa_l * NKV * HD * R_LAYER,
            W_dec_V + (size_t)qsa_l * NKV * HD * R_LAYER,
            mu_K    + (size_t)qsa_l * NKV * HD,
            mu_V    + (size_t)qsa_l * NKV * HD,
            qsa_l,
        };
    }

    ~KVBitsState() {
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(W_enc); hf(W_dec_K); hf(W_dec_V); hf(mu_K); hf(mu_V);
        hf(cc.codes); hf(cc.alpha); hf(cc.exact_K); hf(cc.exact_V);
        hf(z_raw);
        hf(q_z); hf(q_bias);
        hf(pm); hf(pl_tot); hf(pl_comp); hf(pacc_z); hf(pacc_v);
        hf(l_tot); hf(l_comp); hf(acc_z); hf(acc_v);
    }

    static std::unique_ptr<KVBitsState> load(const std::string& path, int max_ctx) {
        using namespace kvbits;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("kvbits: cannot open " + path);
        char magic[4] = {};
        uint32_t hdr[9] = {};
        if (fread(magic, 1, 4, f) != 4 || fread(hdr, 4, 9, f) != 9 || std::memcmp(magic, "KVBT", 4) != 0) {
            fclose(f);
            throw std::runtime_error("kvbits: invalid header in " + path);
        }
        if (hdr[0] != 1 || hdr[1] != NL || hdr[2] != NKV || hdr[3] != HD ||
            hdr[4] != C || hdr[5] != G_SHARED || hdr[6] != B_SECTOR || hdr[7] != SINK || hdr[8] != WINDOW) {
            fclose(f);
            throw std::runtime_error("kvbits: incompatible codec dims in " + path);
        }
        auto read_up = [&](auto*& dst, size_t count) {
            using Elem = std::remove_reference_t<decltype(*dst)>;
            std::vector<Elem> host(count);
            if (fread(host.data(), sizeof(Elem), count, f) != count) {
                fclose(f);
                throw std::runtime_error("kvbits: truncated codec file " + path);
            }
            dst = dalloc<Elem>(count);
            HIPCHECK(hipMemcpy(dst, host.data(), count * sizeof(Elem), hipMemcpyHostToDevice));
        };
        auto st = std::make_unique<KVBitsState>();
        st->T = max_ctx;
        read_up(st->mu_K, (size_t)NL * NKV * HD);
        read_up(st->mu_V, (size_t)NL * NKV * HD);
        read_up(st->W_enc, (size_t)NL * R_LAYER * KV_DIM_LAYER);
        read_up(st->W_dec_K, (size_t)NL * NKV * HD * R_LAYER);
        read_up(st->W_dec_V, (size_t)NL * NKV * HD * R_LAYER);
        fclose(f);

        auto zalloc = [&](auto*& dst, size_t count) {
            using Elem = std::remove_reference_t<decltype(*dst)>;
            dst = dalloc<Elem>(count);
            HIPCHECK(hipMemset(dst, 0, count * sizeof(Elem)));
        };
        zalloc(st->cc.codes, (size_t)max_ctx * CW);
        zalloc(st->cc.alpha, (size_t)max_ctx);
        zalloc(st->cc.exact_K, (size_t)NL * EXACT_CAP * NKV * HD);
        zalloc(st->cc.exact_V, (size_t)NL * EXACT_CAP * NKV * HD);

        st->z_raw = dalloc<float>((size_t)DEC_ROWS * C);
        st->q_z = dalloc<float>((size_t)DEC_ROWS * NH * R_LAYER);
        st->q_bias = dalloc<float>((size_t)DEC_ROWS * NH);
        st->pm = dalloc<float>((size_t)MAX_SPLITS * NH);
        st->pl_tot = dalloc<float>((size_t)MAX_SPLITS * NH);
        st->pl_comp = dalloc<float>((size_t)MAX_SPLITS * NH);
        st->pacc_z = dalloc<float>((size_t)MAX_SPLITS * NH * R_LAYER);
        st->pacc_v = dalloc<float>((size_t)MAX_SPLITS * NH * HD);
        st->l_tot = dalloc<float>((size_t)DEC_ROWS * NH);
        st->l_comp = dalloc<float>((size_t)DEC_ROWS * NH);
        st->acc_z = dalloc<float>((size_t)DEC_ROWS * NH * R_LAYER);
        st->acc_v = dalloc<float>((size_t)DEC_ROWS * NH * HD);
        return st;
    }
};

struct Model::LayerW {
    int qsa_idx = -1; // 0..9 for main QSA layers (-1 for GDN and MTP)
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
    void *hK = nullptr, *hV = nullptr, *hKs = nullptr, *hVs = nullptr;   // host addresses of qc.H_* (KV streaming)
    // moe
    const uint16_t *router, *sgate;
    const uint8_t *gu_c, *dn_c;     // legacy merged q4 pointers (SCORIA_MOE_OLD path only)
    const __half *gu_s, *dn_s;
    moe2::EW ew_g, ew_u, ew_d;      // expert weight views for the fused kernels
    int gf = moe2::FQ4, uf = moe2::FQ4, df = moe2::FQ4;   // expert formats (moe2::FQ4 ... FK6)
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
// hc down weights stored f16 [rows <= 272][8192] (host part) -> device f16 [8192][272], zero-padded (see hc.h)
_Float16* Model::hc_f16_t(const Tensor& t) const {
    const int n = (int)t.shape[0], k = (int)t.shape[1];
    if (k != hc::HD || n > hc::NOP) throw std::runtime_error(t.name + ": unexpected shape for an f16 hc down tensor");
    const _Float16* src = (const _Float16*)t.part("data").host;
    std::vector<_Float16> out((size_t)hc::HD * hc::NOP, (_Float16)0.f);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < k; ++c) out[(size_t)c * hc::NOP + r] = src[(size_t)r * k + c];
    _Float16* d = dalloc<_Float16>(out.size());
    HIPCHECK(hipMemcpy(d, out.data(), out.size() * 2, hipMemcpyHostToDevice));
    return d;
}
// hc input_mix_weight_up: i8g64, or f16 (Mat with scales == nullptr, codes -> the f16 weights; see hc.h)
Model::Mat Model::hcup(const std::string& name) const {
    const Tensor& t = pack_.t(name);
    if (t.enc == "f16") return Mat{(const int8_t*)t.part("data").dev, nullptr, (int)t.shape[0], (int)t.shape[1]};
    return mat(name);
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
    if (opt_.mtp) {
        const std::string P = "mtp.layers.0.";
        fuse.push_back({P + "self_attn.q_proj.weight", P + "self_attn.k_proj.weight", P + "self_attn.v_proj.weight",
                        P + "self_attn.indexer.index_qk_proj.weight"});
        fuse.push_back({P + "mlp.shared_expert.gate_proj.weight", P + "mlp.shared_expert.up_proj.weight"});
    }
    const bool with_mtp = opt_.mtp;
    upload_s_ = pack_.upload([with_mtp](const Tensor& t) { return with_mtp || t.name.rfind("mtp.", 0) != 0; }, fuse);
    HIPCHECK(hipStreamCreate(&st_));
    {   // lowest priority: the drafts' small kernels dispatch first, the copy fills idle CUs
        int lo = 0, hi = 0;
        HIPCHECK(hipDeviceGetStreamPriorityRange(&lo, &hi));
        HIPCHECK(hipStreamCreateWithPriority(&cst_, hipStreamNonBlocking, getenv("SCORIA_COMMIT_PRIO0") ? 0 : lo));
    }
    HIPCHECK(hipEventCreateWithFlags(&ev_vdone_, hipEventDisableTiming));
    HIPCHECK(hipEventCreateWithFlags(&ev_commit_, hipEventDisableTiming));
    HIPCHECK(hipEventCreateWithFlags(&ev_bor_rel_, hipEventDisableTiming));
    HIPCHECK(hipEventCreateWithFlags(&ev_bor_done_, hipEventDisableTiming));
    if (const char* e = getenv("SCORIA_COMMIT_SYNC")) commit_async_ = atoi(e) == 0;
    if (const char* e = getenv("SCORIA_COMMIT_G")) commit_g_ = atoi(e);

    auto gam = [&](const std::string& n) {
        const Part& p = pack_.t(n).part("data");
        std::vector<float> v((const float*)p.host, (const float*)(p.host + p.bytes));
        for (auto& x : v) x += 1.f;
        return dupload(v);
    };
    const int T = opt_.max_ctx;
    if (const char* e = getenv("SCORIA_KV")) opt_.kv_bits = atoi(e);
    auto cache_g_ok = [](int g) { return g >= 512 && (g & (g - 1)) == 0; };
    if (cache_g_ok(opt_.kv_cache_g)) kv_cache_g_ = opt_.kv_cache_g;
    else if (opt_.kv_cache_g > 0)
        fprintf(stderr, "warning: --kv-cache-g %d is not a power of 2 >= 512; using %d\n", opt_.kv_cache_g, kv_cache_g_);
    if (const char* ec = getenv("SCORIA_KV_CACHE_G")) {
        int cg = atoi(ec);
        if (cache_g_ok(cg)) kv_cache_g_ = cg;
        else fprintf(stderr, "warning: SCORIA_KV_CACHE_G=%s is not a power of 2 >= 512; using %d\n", ec, kv_cache_g_);
    }
    if (const char* es = getenv("SCORIA_KV_STREAM")) kv_stream_ = atoi(es) != 0;
    else if (opt_.kv_stream >= 0) kv_stream_ = opt_.kv_stream != 0;
    else kv_stream_ = (T > 131072);
    if (kv_stream_) {
        // In streaming mode: respect explicit --kv 8|16; auto defaults to fp16 for <= 512K ctx, int8 above (1M fp16 = 22 GiB RAM)
        kv8_ = (opt_.kv_bits == 8) || (opt_.kv_bits == 0 && T > 524288);
    } else if (opt_.kv_bits == 0) {   // auto: fp16 K/V if it fits next to the weights (0.6 GiB kept for scratch), else int8
        size_t vfree = 0, vtot = 0;
        HIPCHECK(hipMemGetInfo(&vfree, &vtot));
        int n_qsa = 0, n_gdn = 0;
        for (auto& lt : layer_types_) (lt != "linear_attention" ? n_qsa : n_gdn) += 1;
        if (opt_.mtp) n_qsa += 1;   // the MTP layer has its own K/V
        const size_t kv16 = (size_t)n_qsa * T * qsa::NKV * qsa::HD * 2 * 2;
        // Allocated after this decision, so budget them here: one recurrent-state copy for the server's prompt
        // snapshot (allocated lazily on the first request) and one per verify position for rollback.
        const size_t state = ((size_t)n_gdn * (gdn::NV * gdn::D * gdn::D + gdn::CONV * 3) + (size_t)hc::HD * ple::ST) * 4;
        // Also allocated after it: the live recurrent state (make_layer) and f16 hc down weights (hc_f16_t, from host)
        size_t hc16 = 0;
        for (int l = 0; l < (int)layer_types_.size(); ++l)
            for (const char* h : {"attn", "mlp"})
                if (pack_.t("layers." + std::to_string(l) + "." + h + "_hyper_connection.down_inject").enc == "f16")
                    hc16 += (size_t)hc::HD * hc::NOP * 2;
        const size_t live = (size_t)n_gdn * (gdn::NV * gdn::D * gdn::D + 2 * gdn::CONV * 3) * 4;
        const size_t later = state * (1 + std::min(opt_.spec_max, (int)MMAX)) + live + hc16 + (144ull << 20);
        kv8_ = kv16 + later + (600ull << 20) > vfree;
    } else {
        kv8_ = opt_.kv_bits == 8;
    }
    if (const char* ek = getenv("SCORIA_KVBITS"); ek && ek[0]) opt_.kvbits_path = ek;
    if (!opt_.kvbits_path.empty()) {
        kb_ = KVBitsState::load(opt_.kvbits_path, T);
        kvbits_active_ = true;
        use_graph_ = false;
        const double codes_mb = (double)T * kvbits::CW * 4 / 1048576.0;
        const double exact_mb = (double)kvbits::NL * kvbits::EXACT_CAP * kvbits::NKV * kvbits::HD * 4 / 1048576.0;
        const double codec_mb = (double)kvbits::NL * ((double)kvbits::R_LAYER * kvbits::KV_DIM_LAYER * 2 +
                                 2.0 * kvbits::NKV * kvbits::HD * kvbits::R_LAYER * 2 + 2.0 * kvbits::NKV * kvbits::HD * 4) / 1048576.0;
        fprintf(stderr, "KVBits enabled: %d ctx (%s), codes=%.0f MiB + exact=%.1f MiB + codec=%.1f MiB (100%% VRAM)\n",
                T, opt_.kvbits_path.c_str(), codes_mb, exact_mb, codec_mb);
    }
    if (kv_stream_ && !kvbits_active_)
        fprintf(stderr, "K/V streaming enabled: %d ctx (%s) in mapped host RAM + %d-group (%d tok) GPU cache per layer\n",
                T, kv8_ ? "int8" : "fp16", kv_cache_g_, kv_cache_g_ * qsa::GS);
    else if (getenv("SCORIA_VERBOSE") && !kvbits_active_) fprintf(stderr, "K/V cache: %s\n", kv8_ ? "int8" : "fp16");
    auto make_layer = [&](const std::string& P, bool is_gdn, bool is_mtp = false) -> LayerW* {
        auto* w = new LayerW();
        w->gdn = is_gdn;
        for (int h = 0; h < 2; ++h) {
            const std::string H = P + (h == 0 ? "attn" : "mlp") + "_hyper_connection.";
            const Tensor& d = pack_.t(H + "down_inject");
            if (d.enc == "f16") {   // f16 [260][8192] -> [8192][272] (hc.h); scales nullptr
                (h == 0 ? w->ad_c : w->md_c) = (const int8_t*)hc_f16_t(d);
                (h == 0 ? w->ad_s : w->md_s) = nullptr;
            } else {
                if (d.enc != "i8g64_t") throw std::runtime_error("down_inject enc");
                (h == 0 ? w->ad_c : w->md_c) = (const int8_t*)d.part("codes").dev;
                (h == 0 ? w->ad_s : w->md_s) = (const __half*)d.part("scales").dev;
            }
            (h == 0 ? w->a_up : w->m_up) = hcup(H + "input_mix_weight_up.weight");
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
            const bool skip_kv = kvbits_active_ && !is_mtp;
            if (skip_kv) {
                w->qc.K = w->qc.V = nullptr;
            } else if (kv_stream_) {
                const int CT = kv_cache_g_ * qsa::GS;
                w->qc.tag = dalloc<int>(kv_cache_g_);
                HIPCHECK(hipMemset(w->qc.tag, -1, (size_t)kv_cache_g_ * 4));
                w->qc.cache_mask = kv_cache_g_ - 1;
                auto halloc_mapped = [](auto*& dev_ptr, size_t count, void*& host) {
                    void* h = nullptr;
                    HIPCHECK(hipHostMalloc(&h, count * sizeof(*dev_ptr), hipHostMallocMapped));
                    std::memset(h, 0, count * sizeof(*dev_ptr));
                    HIPCHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_ptr), h, 0));
                    host = h;   // prefill staging copies from here (SDMA), not through the mapped device pointer
                };
                if (kv8_) {
                    w->qc.K = w->qc.V = nullptr;
                    w->qc.K8 = dalloc<int8_t>((size_t)CT * qsa::NKV * qsa::HD);
                    w->qc.V8 = dalloc<int8_t>((size_t)CT * qsa::NKV * qsa::HD);
                    w->qc.Ks = dalloc<__half>((size_t)CT * qsa::NKV * qsa::KVNG);
                    w->qc.Vs = dalloc<__half>((size_t)CT * qsa::NKV * qsa::KVNG);
                    halloc_mapped(w->qc.H_K8, (size_t)T * qsa::NKV * qsa::HD, w->hK);
                    halloc_mapped(w->qc.H_V8, (size_t)T * qsa::NKV * qsa::HD, w->hV);
                    halloc_mapped(w->qc.H_Ks, (size_t)T * qsa::NKV * qsa::KVNG, w->hKs);
                    halloc_mapped(w->qc.H_Vs, (size_t)T * qsa::NKV * qsa::KVNG, w->hVs);
                } else {
                    w->qc.K = dalloc<__half>((size_t)CT * qsa::NKV * qsa::HD);
                    w->qc.V = dalloc<__half>((size_t)CT * qsa::NKV * qsa::HD);
                    halloc_mapped(w->qc.H_K, (size_t)T * qsa::NKV * qsa::HD, w->hK);
                    halloc_mapped(w->qc.H_V, (size_t)T * qsa::NKV * qsa::HD, w->hV);
                }
            } else if (kv8_) {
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
        auto fmt = [](const Tensor& t) {
            if (t.enc == "q4g32") return (int)moe2::FQ4;
            if (t.enc == "q5g64") return (int)moe2::FQ5;
            if (t.enc == "q4k") return (int)moe2::FK4;
            if (t.enc == "q5k") return (int)moe2::FK5;
            if (t.enc == "q6k") return (int)moe2::FK6;
            if (t.enc == "iq5k") return (int)moe2::FI5K;
            if (t.enc == "iq5ks") return (int)moe2::FI5S;
            throw std::runtime_error(t.name + ": unsupported expert encoding " + t.enc);
        };
        auto ew = [&](const Tensor& t, int stride, size_t row_off) {
            const int f = fmt(t);
            const int K = (int)t.shape.back();
            moe2::EW v{(const uint8_t*)t.part("codes").dev + row_off * (K / 2), nullptr, nullptr, stride};
            if (f == moe2::FQ5) v.hb = (const uint8_t*)t.part("hbits").dev + row_off * (K / 8);
            if (f == moe2::FK5) v.hb = (const uint8_t*)t.part("hbits").dev + row_off * (K / 8);
            if (f == moe2::FK6) v.hb = (const uint8_t*)t.part("hbits").dev + row_off * (K / 4);
            if (f == moe2::FI5K || f == moe2::FI5S) v.hb = (const uint8_t*)t.part("hbits").dev + row_off * (K / 8);
            if (f == moe2::FQ4 || f == moe2::FQ5) v.s = (const __half*)t.part("scales").dev + row_off * (K / (f == moe2::FQ5 ? 64 : 32));
            else if (f == moe2::FI5S) {
                v.hd = (const uint8_t*)t.part("hdr").dev + row_off * (K / 32);
                v.rd = (const float*)t.part("rd").dev + row_off;
            } else v.hd = (const uint8_t*)t.part("hdr").dev + row_off * (K / 256) * 16;
            if (f == moe2::FK6) v.d = (const __half*)t.part("d").dev + row_off * (K / 256);
            return v;
        };
        if (pack_.has(Mo + "experts.gate_up_proj")) {
            const Tensor& gu = pack_.t(Mo + "experts.gate_up_proj");
            w->gu_c = (const uint8_t*)gu.part("codes").dev; w->gu_s = (const __half*)gu.part("scales").dev;
            w->ew_g = ew(gu, 2 * moe::F, 0);
            w->ew_u = ew(gu, 2 * moe::F, moe::F);
            w->gf = w->uf = fmt(gu);
        } else {
            const Tensor &g = pack_.t(Mo + "experts.gate_proj"), &u = pack_.t(Mo + "experts.up_proj");
            w->ew_g = ew(g, moe::F, 0);
            w->ew_u = ew(u, moe::F, 0);
            w->gf = fmt(g); w->uf = fmt(u);
            w->gu_c = nullptr;
        }
        const Tensor& dn = pack_.t(Mo + "experts.down_proj");
        w->df = fmt(dn);
        w->dn_c = (const uint8_t*)dn.part("codes").dev;
        w->dn_s = dn.parts.count("scales") ? (const __half*)dn.part("scales").dev : nullptr;
        w->ew_d = ew(dn, moe::H, 0);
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
        return w;
    };
    if (const char* dq = getenv("SCORIA_DUMP_KV_Q"); dq && atoi(dq) != 0) {
        dump_q_enabled_ = true;
        dump_q_buf_.assign((size_t)dump_q_cap_ * 10 * qsa::NH * qsa::HD, __float2half(0.f));
    }
    int qsa_ord = 0;
    for (int l = 0; l < n_layers_; ++l) {
        L_.push_back(make_layer("layers." + std::to_string(l) + ".", layer_types_[l] == "linear_attention"));
        if (!L_.back()->gdn) L_.back()->qsa_idx = qsa_ord++;
    }
    if (kvbits_active_ && qsa_ord != kvbits::NL)
        throw std::runtime_error("KVBits: unexpected QSA layer count");

    std::vector<float> inv(32);
    for (int j = 0; j < 32; ++j) inv[j] = 1.0f / powf(1e7f, (float)(2 * j) / 64.0f);
    inv_freq_ = dupload(inv);
    for (auto* w : L_) w->qp.inv_freq = inv_freq_;

    // final mixers: pad a [256, 8192] transposed down matrix to the 272-wide layout the hc kernel expects
    auto pad_mixer = [&](const std::string& name, int8_t** codes, __half** scales) {
        const Tensor& d = pack_.t(name);
        if (d.enc == "f16") { *codes = (int8_t*)hc_f16_t(d); *scales = nullptr; return; }
        const int np_in = 256;
        std::vector<int8_t> c((size_t)hc::HD * hc::NOP, 0);
        std::vector<uint16_t> sc((size_t)(hc::HD / 64) * hc::NOP, 0);
        const int8_t* dc = (const int8_t*)d.part("codes").host;
        const uint16_t* ds = (const uint16_t*)d.part("scales").host;
        for (int k = 0; k < hc::HD; ++k) std::memcpy(&c[(size_t)k * hc::NOP], dc + (size_t)k * np_in, np_in);
        for (int g = 0; g < hc::HD / 64; ++g) std::memcpy(&sc[(size_t)g * hc::NOP], ds + (size_t)g * np_in, np_in * 2);
        *codes = dalloc<int8_t>(c.size());
        *scales = dalloc<__half>(sc.size());
        HIPCHECK(hipMemcpy(*codes, c.data(), c.size(), hipMemcpyHostToDevice));
        HIPCHECK(hipMemcpy(*scales, sc.data(), sc.size() * 2, hipMemcpyHostToDevice));
    };
    pad_mixer("hyper_connection_mixer.input_mix_weight_down.weight", &fin_codes_, &fin_scales_);
    gam_all_ = gam("hyper_connection_mixer.hc_norm.weight");
    {
        const Tensor& hd = pack_.t("lm_head.weight");
        if (hd.enc == "q6g32") {
            head_q6_ = true;
            lm_head_q6_ = Q6Mat{(const uint8_t*)hd.part("codes").dev, (const uint8_t*)hd.part("hbits").dev,
                                (const __half*)hd.part("scales").dev, (int)hd.shape[0], (int)hd.shape[1]};
        } else if (hd.enc == "i8g64") {
            head_q6_ = false;
            lm_head_ = mat("lm_head.weight");
        } else {
            throw std::runtime_error("lm_head.weight: expected i8g64 or q6g32, got " + hd.enc);
        }
    }
    for (int l = 0, gi = 0; l < n_layers_; ++l) gdn_index_.push_back(L_[l]->gdn ? gi++ : -1);
    if (opt_.mtp) {
        mtp_ = make_layer("mtp.layers.0.", false, true);
        {   // the MTP routed experts' VRAM (contiguous in the upload arena): lent to long prefills (alloc_prefill)
            std::vector<std::pair<uint8_t*, size_t>> parts;
            for (const char* nm : {"experts.gate_up_proj", "experts.gate_proj", "experts.up_proj", "experts.down_proj"}) {
                const std::string tn = std::string("mtp.layers.0.mlp.") + nm;
                if (!pack_.has(tn)) continue;
                for (auto& [pn, pt] : pack_.t(tn).parts) parts.push_back({(uint8_t*)pt.dev, (size_t)pt.bytes});
            }
            std::sort(parts.begin(), parts.end());
            bool contiguous = !parts.empty() && parts.front().first != nullptr;
            for (size_t i = 1; i < parts.size(); ++i)
                contiguous &= parts[i].first >= parts[i - 1].first + parts[i - 1].second &&
                              parts[i].first <= parts[i - 1].first + parts[i - 1].second + 256;
            if (contiguous) {
                bor_ = parts.front().first;
                bor_bytes_ = (size_t)(parts.back().first + parts.back().second - bor_);
            }
        }
        mtp_->qp.inv_freq = inv_freq_;
        mtp_fe_ = mat("mtp.fc_embedding.weight");
        mtp_fh_ = mat("mtp.fc_hidden.weight");
        mtp_we_ = gam("mtp.pre_fc_norm_embedding.weight");
        mtp_wh_ = gam("mtp.pre_fc_norm_hidden.weight");
        pad_mixer("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &mtp_hc_codes_, &mtp_hc_scales_);
        mtp_hc_up_ = hcup("mtp.hyper_connection_mixer.input_mix_weight_up.weight");
        mtp_hc_gam_ = gam("mtp.hyper_connection_mixer.hc_norm.weight");
        // draft head: lm_head rows of the draft vocabulary (base tier of a Basalt draft-vocab file), or all rows
        const Tensor& hd = pack_.t("lm_head.weight");
        if (!opt_.draft_vocab.empty()) {
            FILE* f = fopen(opt_.draft_vocab.c_str(), "r");
            if (!f) throw std::runtime_error("draft vocab: cannot open " + opt_.draft_vocab);
            int prev = -1, id;
            char c;
            bool done = false;
            while (!done && fscanf(f, " %c", &c) == 1) {
                if (c == '#') { while ((c = (char)fgetc(f)) != '\n' && c != (char)EOF) {} continue; }
                ungetc(c, f);
                if (fscanf(f, "%d", &id) != 1) break;
                if (id <= prev) { done = true; break; }   // end of the base tier
                if (id < vocab_) dvocab_.push_back(id);
                prev = id;
            }
            fclose(f);
        }
        if (dvocab_.empty()) for (int i = 0; i < vocab_; ++i) dvocab_.push_back(i);
        const int K = (int)hd.shape[1], Nd = (int)dvocab_.size();
        bool full_draft = (Nd == vocab_);
        if (full_draft) {
            for (int i = 0; i < Nd; ++i) {
                if (dvocab_[i] != i) { full_draft = false; break; }
            }
        }
        if (full_draft) {
            if (head_q6_) {
                dhead_q6_ = lm_head_q6_;
                dhead_ = Mat{nullptr, nullptr, vocab_, K};
            } else {
                dhead_ = lm_head_;
            }
        } else if (head_q6_) {
            const int cb = K / 2, hb = K / 4, sb = K / 32;
            std::vector<uint8_t> c((size_t)Nd * cb);
            std::vector<uint8_t> h((size_t)Nd * hb);
            std::vector<uint16_t> sc((size_t)Nd * sb);
            const uint8_t* hc0 = (const uint8_t*)hd.part("codes").host;
            const uint8_t* hh0 = (const uint8_t*)hd.part("hbits").host;
            const uint16_t* hs0 = (const uint16_t*)hd.part("scales").host;
            for (int i = 0; i < Nd; ++i) {
                std::memcpy(&c[(size_t)i * cb], hc0 + (size_t)dvocab_[i] * cb, cb);
                std::memcpy(&h[(size_t)i * hb], hh0 + (size_t)dvocab_[i] * hb, hb);
                std::memcpy(&sc[(size_t)i * sb], hs0 + (size_t)dvocab_[i] * sb, sb * 2);
            }
            uint8_t* dc = dalloc<uint8_t>(c.size());
            uint8_t* dh = dalloc<uint8_t>(h.size());
            __half* ds = dalloc<__half>(sc.size());
            HIPCHECK(hipMemcpy(dc, c.data(), c.size(), hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(dh, h.data(), h.size(), hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(ds, sc.data(), sc.size() * 2, hipMemcpyHostToDevice));
            dhead_q6_ = Q6Mat{dc, dh, ds, Nd, K};
            dhead_ = Mat{nullptr, nullptr, Nd, K};
        } else {
            std::vector<int8_t> c((size_t)Nd * K);
            std::vector<uint16_t> sc((size_t)Nd * (K / 64));
            const int8_t* hc0 = (const int8_t*)hd.part("codes").host;
            const uint16_t* hs0 = (const uint16_t*)hd.part("scales").host;
            for (int i = 0; i < Nd; ++i) {
                std::memcpy(&c[(size_t)i * K], hc0 + (size_t)dvocab_[i] * K, K);
                std::memcpy(&sc[(size_t)i * (K / 64)], hs0 + (size_t)dvocab_[i] * (K / 64), (K / 64) * 2);
            }
            int8_t* dc = dalloc<int8_t>(c.size());
            __half* ds = dalloc<__half>(sc.size());
            HIPCHECK(hipMemcpy(dc, c.data(), c.size(), hipMemcpyHostToDevice));
            HIPCHECK(hipMemcpy(ds, sc.data(), sc.size() * 2, hipMemcpyHostToDevice));
            dhead_ = Mat{dc, ds, Nd, K};
        }
        {   // draft-vocab embeddings on the device, for chained drafts without a host round trip
            const uint16_t* E = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host;
            std::vector<uint16_t> e((size_t)Nd * hc::NE);
            for (int i = 0; i < Nd; ++i) std::memcpy(&e[(size_t)i * hc::NE], E + (size_t)dvocab_[i] * hc::NE, hc::NE * 2);
            if (kvbits_active_) {
                const size_t bytes = e.size() * sizeof(uint16_t);
                HIPCHECK(hipHostMalloc(reinterpret_cast<void**>(&dvemb_host_), bytes, hipHostMallocMapped));
                std::memcpy(dvemb_host_, e.data(), bytes);
                HIPCHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dvemb_), dvemb_host_, 0));
            } else {
                dvemb_ = dalloc<uint16_t>(e.size());
                HIPCHECK(hipMemcpy(dvemb_, e.data(), e.size() * 2, hipMemcpyHostToDevice));
            }
            chain_pos_ = dalloc<int>(MMAX);
            chain_out_ = dalloc<int>(MMAX);
            HIPCHECK(hipHostMalloc(&chain_pos_pin_, MMAX * 4));
            HIPCHECK(hipHostMalloc(&chain_out_pin_, MMAX * 4));
        }
        mtp_hin_ = dalloc<float>((size_t)MMAX * hc::HD);
        mtp_en_ = dalloc<float>((size_t)MMAX * hc::NE);
        mtp_hn_ = dalloc<float>((size_t)MMAX * hc::HD);
        mtp_ye_ = dalloc<float>((size_t)MMAX * hc::NE);
        mtp_yh_ = dalloc<float>((size_t)MMAX * hc::HD);
        if (getenv("SCORIA_VERBOSE")) fprintf(stderr, "MTP: draft head %d rows\n", Nd);
    }
    if (pack_.has("layers.1.ple.ple_embedding.table")) {
        const long pg = sysconf(_SC_PAGESIZE);
        auto range = [&](const Part& p, uint8_t** a, size_t* n) {
            uint8_t* lo = (uint8_t*)((uintptr_t)p.host & ~(uintptr_t)(pg - 1));
            *a = lo; *n = (size_t)(p.host + p.bytes - lo);
        };
        const size_t dropped = pack_.pageout_gpu_files();
        const Part& tp = pack_.t("layers.1.ple.ple_embedding.table").part("data");
        uint8_t* a; size_t n;
        range(tp, &a, &n);
        if (opt_.lock_ple) {
            const auto l0 = std::chrono::steady_clock::now();
            madvise(a, n, MADV_WILLNEED);
            const int rc = mlock(a, n);
            if (rc != 0) madvise(a, n, MADV_RANDOM);
            fprintf(stderr, "PLE table: %.1f GiB %s in %.1f s (paged out %.1f GiB of gpu-resident file pages)\n", n / 1073741824.0,
                    rc == 0 ? "locked in RAM" : "NOT locked (mlock failed; MADV_RANDOM enabled)",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count(), dropped / 1073741824.0);
        } else {
            madvise(a, n, MADV_RANDOM);
            fprintf(stderr, "PLE table: %.1f GiB mmap MADV_RANDOM (paged out %.1f GiB of gpu-resident file pages)\n",
                    n / 1073741824.0, dropped / 1073741824.0);
        }
    }
    spec_m_ = std::min(opt_.spec_max, (int)MMAX);
    if (spec_m_ > 0) {
        int n_gdn = 0;
        for (auto* w : L_) n_gdn += w->gdn;
        constexpr size_t REC_ELEMS = (size_t)gdn::NV * gdn::D * gdn::D;
        const size_t count = (size_t)n_gdn * spec_m_;
        rslot_arena_ = dalloc<uint16_t>(count * REC_ELEMS);
        rslot_bytes_ = count * REC_ELEMS * sizeof(uint16_t);
        rslot_.reserve(count);
        cslot_.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            rslot_.push_back(rslot_arena_ + i * REC_ELEMS);
            cslot_.push_back(dalloc<float>((size_t)gdn::CONV * 3));
        }
        for (int t = 0; t < spec_m_; ++t) pslot_.push_back(dalloc<float>((size_t)hc::HD * ple::ST));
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
    rope_delta_d_ = dalloc<int>(1);
    HIPCHECK(hipMemset(rope_delta_d_, 0, 4));
    ple_dev_ = dalloc<float>(hc::NE);
    if (const char* e = getenv("SCORIA_NO_GRAPH")) use_graph_ = !(e[0] == '1');
    if (const char* e = getenv("SCORIA_PROFILE")) prof_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_MOE_OLD")) moe_old_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_MOE_PER_TOKEN")) moe_per_token_ = e[0] == '1';
    if (const char* e = getenv("SCORIA_PF_T128")) moe_t128_ = atoi(e);
    if (const char* e = getenv("SCORIA_DUMP_IDS")) {
        ids_dump_ = fopen(e, "wb");
        use_graph_ = false;
        HIPCHECK(hipHostMalloc((void**)&ids_pin_, 8 * 64 * sizeof(int)));
    }
    // select_topk2 supports arbitrary max_ctx (streams score[g] for > 256K tokens)
    route_cnt_ = dalloc<int>(MMAX);
    gdn_ssq_ = dalloc<float>(MMAX * gdn::NV * 4);
    gdn_cnt_ = dalloc<int>(MMAX * gdn::NV);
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
    qf_ = dalloc<float>(MMAX * qsa::NH * qsa::HD);
    qgate_ = dalloc<float>(MMAX * qsa::NH * qsa::HD);
    iq_ = dalloc<float>(MMAX * qsa::IH * qsa::ID);
    score_ = dalloc<float>((size_t)MMAX * (T / qsa::GS + 1));
    selg_ = dalloc<int>(MMAX * qsa::BUDGET_G);
    nsel_ = dalloc<int>(MMAX);
    if (kvbits_active_) {
        static_assert(KVBitsState::MAX_SPLITS >= MMAX * 16);
        pm_ = kb_->pm;
        pl_ = kb_->pl_tot;
        pacc_ = kb_->pacc_v;
    } else {
        pm_ = dalloc<float>(MMAX * 16 * qsa::NH);
        pl_ = dalloc<float>(MMAX * 16 * qsa::NH);
        pacc_ = dalloc<float>((size_t)MMAX * 16 * qsa::NH * qsa::HD);
    }
    logits_h_.resize(vocab_);
    alloc_batch(b_);
    if (mtp_) alloc_batch(mb_);
    for (int i = 0; i < 64; ++i) df_tap_map_[i] = -1;
    if (!opt_.dflash_dir.empty()) {
#ifdef SCORIA_CUDA
        std::vector<int> dv;
        if (!opt_.draft_vocab.empty()) {
            FILE* f = fopen(opt_.draft_vocab.c_str(), "r");
            if (!f) throw std::runtime_error("dflash draft vocab: cannot open " + opt_.draft_vocab);
            int prev = -1, id;
            char c;
            while (fscanf(f, " %c", &c) == 1) {
                if (c == '#') { while ((c = (char)fgetc(f)) != '\n' && c != (char)EOF) {} continue; }
                ungetc(c, f);
                if (fscanf(f, "%d", &id) != 1) break;
                if (id <= prev) break;
                if (id < vocab_) dv.push_back(id);
                prev = id;
            }
            fclose(f);
        }
        dflash_ = std::make_unique<DFlash5060M>(opt_.dflash_dir, pack_, dv);
        const auto& tl = dflash_->tap_layers();
        for (size_t i = 0; i < tl.size(); ++i)
            if (tl[i] >= 0 && tl[i] < 64) df_tap_map_[tl[i]] = (int)i;
        df_taps_dev_ = dalloc<uint16_t>((size_t)MMAX * 5 * hc::NE);
        HIPCHECK(hipHostMalloc(&df_taps_pin_, (size_t)MMAX * 5 * hc::NE * 2));
        df_pf_dev_ = dalloc<uint16_t>((size_t)PMAX * hc::NE);
        df_pf_taps_.resize((size_t)2048 * 5 * hc::NE);
#else
        throw std::runtime_error("--dflash requires a build with -DSCORIA_CUDA=ON");
#endif
    }
    if (const char* env_nl = getenv("SCORIA_5060M_LAYERS")) {
        int nl = atoi(env_nl);
        if (nl > 0 && nl < n_layers_) {
#ifdef SCORIA_CUDA
            int cmax = 32768;
            if (const char* em = getenv("SCORIA_5060M_MAX_CTX")) {
                int v = atoi(em);
                if (v >= 4096) cmax = v;
            }
            cuda_max_ctx_ = std::min(opt_.max_ctx, cmax);
            cuda_ = std::make_unique<CudaStage>(pack_, n_layers_ - nl, n_layers_, layer_types_, cuda_max_ctx_, PMAX);
#else
            fprintf(stderr, "warning: SCORIA_5060M_LAYERS=%d ignored (built without -DSCORIA_CUDA=ON); running XTX-only\n", nl);
#endif
        }
    }
}

void Model::join_commit() const {
    if (!commit_pending_) return;
    HIPCHECK(hipEventSynchronize(ev_commit_));   // normally already done: the copy ran beside the drafts
    commit_pending_ = false;
}

Model::~Model() {
    if (st_ && bor_restoring_) (void)hipStreamWaitEvent(st_, ev_bor_done_, 0);
    if (cst_) (void)hipStreamSynchronize(cst_);
    if (ev_bor_rel_) (void)hipEventDestroy(ev_bor_rel_);
    if (ev_bor_done_) (void)hipEventDestroy(ev_bor_done_);
    if (df_taps_pin_) (void)hipHostFree(df_taps_pin_);
    if (dvemb_host_) {
        if (st_) (void)hipStreamSynchronize(st_);
        (void)hipHostFree(dvemb_host_);
        dvemb_host_ = nullptr;
        dvemb_ = nullptr;
    }
    for (auto& s : snaps_) {
        if (!s.host) continue;
        for (float* p : s.bufs) if (p) (void)hipHostFree(p);
        for (float* p : s.tails) if (p) (void)hipHostFree(p);
        if (s.res) (void)hipHostFree(s.res);
        if (s.exact_k) (void)hipHostFree(s.exact_k);
        if (s.exact_v) (void)hipHostFree(s.exact_v);
    }
    for (auto* w : L_) delete w;  // device buffers are released with the process (prototype)
}

__global__ void pack_tap_f16(const float* __restrict__ mixed, uint16_t* __restrict__ dst, int tap_idx) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* src = mixed + (size_t)t * hc::NE;
    __half* out = reinterpret_cast<__half*>(dst) + ((size_t)t * 5 + tap_idx) * hc::NE;
    for (int i = tid; i < hc::NE; i += 256) out[i] = __float2half(src[i]);
}

__global__ void pack_rows_f16(const float* __restrict__ mixed, uint16_t* __restrict__ dst, int M) {
    const int t = blockIdx.x, tid = threadIdx.x;
    if (t >= M) return;
    const float* src = mixed + (size_t)t * hc::NE;
    __half* out = reinterpret_cast<__half*>(dst) + (size_t)t * hc::NE;
    for (int i = tid; i < hc::NE; i += 256) out[i] = __float2half(src[i]);
}

void Model::dflash_reset() {
    df_pf_pos0_ = 0;
    df_pf_count_ = 0;
    if (dflash_) dflash_->reset();
}

void Model::dflash_feed_prefill() {
    if (!dflash_ || df_pf_count_ <= 0) return;
    dflash_->feed_context(df_pf_taps_.data(), df_pf_count_, df_pf_pos0_);
    df_pf_count_ = 0;
}

void Model::dflash_draft(int n_ctx, int ctx_pos0, int anchor_tok, int anchor_pos, int* out_tok, float* out_prob) {
    if (!dflash_) throw std::runtime_error("dflash_draft: DFlash2 not loaded");
    const uint16_t* E = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host;
    dflash_->draft_round(df_taps_pin_, n_ctx, ctx_pos0, anchor_tok, anchor_pos,
                         E + (size_t)anchor_tok * hc::NE, out_tok, out_prob);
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
    join_commit();
    if (kvbits_active_) throw std::runtime_error("seek: synthetic ordinary-KV initialization is unsupported with KVBits");
    uint32_t seed = 1;
    for (auto* w : L_) {
        if (w->gdn) continue;
        if (kv_stream_) {
            if (kv8_) {
                fill_rand<<<1024, 256, 0, st_>>>(reinterpret_cast<__half*>(w->qc.H_K8), (size_t)pos * qsa::NKV * qsa::HD / 2, seed++);
                fill_rand<<<1024, 256, 0, st_>>>(reinterpret_cast<__half*>(w->qc.H_V8), (size_t)pos * qsa::NKV * qsa::HD / 2, seed++);
                fill_rand<<<1024, 256, 0, st_>>>(w->qc.H_Ks, (size_t)pos * qsa::NKV * qsa::KVNG, seed++);
                fill_rand<<<1024, 256, 0, st_>>>(w->qc.H_Vs, (size_t)pos * qsa::NKV * qsa::KVNG, seed++);
            } else {
                fill_rand<<<1024, 256, 0, st_>>>(w->qc.H_K, (size_t)pos * qsa::NKV * qsa::HD, seed++);
                fill_rand<<<1024, 256, 0, st_>>>(w->qc.H_V, (size_t)pos * qsa::NKV * qsa::HD, seed++);
            }
            HIPCHECK(hipMemsetAsync(w->qc.tag, -1, (size_t)kv_cache_g_ * 4, st_));
        } else if (kv8_) {   // random codes and scales (timing only)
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

void Model::dump_qsa_kv(const std::string& path, int max_tok) const {
    join_commit();
    if (kvbits_active_) throw std::runtime_error("dump_qsa_kv: unsupported with KVBits");
    std::vector<const LayerW*> qsa_layers;
    for (const auto* w : L_) if (!w->gdn) qsa_layers.push_back(w);
    const uint32_t nl = (uint32_t)qsa_layers.size();
    const uint32_t nkv = qsa::NKV, hd = qsa::HD, nh = qsa::NH;
    const uint32_t n = (uint32_t)(max_tok > 0 ? std::min<int>(max_tok, (int)tokens_.size()) : (int)tokens_.size());
    if (kv8_) throw std::runtime_error("dump_qsa_kv requires FP16 KV (--kv 16)");
    const uint32_t nq = (dump_q_enabled_ && dump_q_n_ > 0) ? (uint32_t)dump_q_n_ : 0u;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("dump_qsa_kv: cannot open " + path);
    const char magic[4] = {'Q', 'K', 'V', 'D'};
    fwrite(magic, 1, 4, f);
    fwrite(&n, 4, 1, f);
    fwrite(&nl, 4, 1, f);
    fwrite(&nkv, 4, 1, f);
    fwrite(&hd, 4, 1, f);
    fwrite(&nq, 4, 1, f);
    fwrite(&nh, 4, 1, f);
    // Read each layer's K [n][NKV*HD] and V [n][NKV*HD] into token-major [n][nl][NKV*2*HD] FP16
    constexpr size_t KV_HALF = (size_t)qsa::NKV * qsa::HD;
    constexpr size_t KV_FULL = 2 * KV_HALF;
    std::vector<__half> lk((size_t)n * KV_HALF), lv((size_t)n * KV_HALF);
    std::vector<__half> out((size_t)n * nl * KV_FULL);
    for (uint32_t l = 0; l < nl; ++l) {
        const LayerW* w = qsa_layers[l];
        if (kv_stream_) {
            std::memcpy(lk.data(), w->hK, (size_t)n * KV_HALF * 2);
            std::memcpy(lv.data(), w->hV, (size_t)n * KV_HALF * 2);
        } else {
            HIPCHECK(hipMemcpy(lk.data(), w->qc.K, (size_t)n * KV_HALF * 2, hipMemcpyDeviceToHost));
            HIPCHECK(hipMemcpy(lv.data(), w->qc.V, (size_t)n * KV_HALF * 2, hipMemcpyDeviceToHost));
        }
        for (uint32_t t = 0; t < n; ++t) {
            __half* dst = out.data() + ((size_t)t * nl + l) * KV_FULL;
            std::memcpy(dst, lk.data() + (size_t)t * KV_HALF, KV_HALF * 2);
            std::memcpy(dst + KV_HALF, lv.data() + (size_t)t * KV_HALF, KV_HALF * 2);
        }
    }
    fwrite(out.data(), 2, out.size(), f);
    if (nq > 0) fwrite(dump_q_buf_.data(), 2, (size_t)nq * nl * nh * hd, f);
    fclose(f);
    fprintf(stderr, "dump_qsa_kv: wrote %u tokens (nq=%u) x %u layers to %s\n", n, nq, nl, path.c_str());
}

void Model::reset() {
    join_commit();
    bor_wait();
    bor_dirty_ = bor_full_ = false;
    bor_lo_ = bor_hi_ = 0;
    for (auto* w : L_)
        if (w->gdn) {
            HIPCHECK(hipMemset(w->conv[0], 0, gdn::CONV * 3 * 4));
            HIPCHECK(hipMemset(w->conv[1], 0, gdn::CONV * 3 * 4));
            HIPCHECK(hipMemset(w->rec, 0, (size_t)gdn::NV * gdn::D * gdn::D * 4));
        } else if (kv_stream_ && !kvbits_active_) {
            HIPCHECK(hipMemset(w->qc.tag, -1, (size_t)kv_cache_g_ * 4));
        }
    if (kvbits_active_) {
        const size_t ex_bytes = (size_t)kvbits::NL * kvbits::EXACT_CAP * kvbits::NKV * kvbits::HD * sizeof(__half);
        HIPCHECK(hipMemset(kb_->cc.exact_K, 0, ex_bytes));
        HIPCHECK(hipMemset(kb_->cc.exact_V, 0, ex_bytes));
        HIPCHECK(hipMemset(kb_->cc.alpha, 0, (size_t)opt_.max_ctx * sizeof(__half)));
    }
    if (mtp_ && kv_stream_) HIPCHECK(hipMemset(mtp_->qc.tag, -1, (size_t)kv_cache_g_ * 4));
    HIPCHECK(hipMemset(ple_state_, 0, (size_t)hc::HD * ple::ST * 4));
    tokens_.clear();
    vM_ = 0;
    vpos0_ = -1;
    rope_delta_ = 0;
    HIPCHECK(hipMemset(rope_delta_d_, 0, 4));
    vis_embeds_.clear();
    vis_pos3_.clear();
    vis_cursor_ = 0;
    cuda_pipe_active_ = false;
    if (cuda_) cuda_->reset();
}

void Model::suspend_5060m(int k) {
    join_commit();
    if (cuda_) cuda_->suspend_for_vision(k);
}

void Model::resume_5060m() {
    join_commit();
    if (cuda_) cuda_->resume_after_vision();
}

void Model::set_vision_input(const float* img_embeds, int n_img_tokens, const int* pos3, int n_pos3, int rope_delta) {
    join_commit();
    vis_embeds_.assign(img_embeds, img_embeds + (size_t)n_img_tokens * hc::NE);
    vis_pos3_.assign(pos3, pos3 + (size_t)n_pos3 * 3);
    vis_cursor_ = 0;
    rope_delta_ = rope_delta;
    HIPCHECK(hipMemcpyAsync(rope_delta_d_, &rope_delta_, 4, hipMemcpyHostToDevice, st_));
}

void Model::clear_vision_input() {
    join_commit();
    vis_embeds_.clear();
    vis_pos3_.clear();
    vis_cursor_ = 0;
}

std::vector<std::pair<float*, size_t>> Model::state_bufs() const {
    std::vector<std::pair<float*, size_t>> v;
    for (auto* w : L_)
        if (w->gdn) {
            v.push_back({w->conv[0], (size_t)gdn::CONV * 3});
            v.push_back({w->conv[1], (size_t)gdn::CONV * 3});
            v.push_back({w->rec, (size_t)gdn::NV * gdn::D * gdn::D});
        }
    v.push_back({ple_state_, (size_t)hc::HD * ple::ST});
    return v;
}

void Model::alloc_batch(Batch& b_) {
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
        b_.acc = dalloc<hc::Acc>((size_t)B * 4);
        b_.ids = dalloc<int>((size_t)B * 8);
        b_.pos = dalloc<int>(B);
        b_.argmax = dalloc<int>(B);
        b_.eh = dalloc<__half>((size_t)B * 8 * moe::F);
        HIPCHECK(hipHostMalloc(&b_.emb_pin, (size_t)B * hc::NE * 4));
        HIPCHECK(hipHostMalloc(&b_.ple_pin, (size_t)B * hc::NE * 4));
        HIPCHECK(hipHostMalloc(&b_.pos_pin, B * 4));
        HIPCHECK(hipHostMalloc(&b_.out_pin, B * 4));
        b_.ok = true;
}

void Model::topk(bool batch, int M, const float** vals, const int** ids) {
    join_commit();
    using namespace sample;
    if (!tk_pv_) {
        tk_pv_ = dalloc<float>((size_t)MMAX * TK_PARTS * TK);
        tk_pi_ = dalloc<int>((size_t)MMAX * TK_PARTS * TK);
        tk_ov_ = dalloc<float>((size_t)MMAX * TK);
        tk_oi_ = dalloc<int>((size_t)MMAX * TK);
        HIPCHECK(hipHostMalloc(&tk_hv_, MMAX * TK * 4));
        HIPCHECK(hipHostMalloc(&tk_hi_, MMAX * TK * 4));
    }
    const float* x = batch ? b_.logits : logits_d_;
    topk_part<<<dim3(TK_PARTS, M), 1024, 0, st_>>>(x, (size_t)vocab_, vocab_, tk_pv_, tk_pi_);
    topk_merge<<<M, 1024, 0, st_>>>(tk_pv_, tk_pi_, tk_ov_, tk_oi_);
    HIPCHECK(hipMemcpyAsync(tk_hv_, tk_ov_, M * TK * 4, hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipMemcpyAsync(tk_hi_, tk_oi_, M * TK * 4, hipMemcpyDeviceToHost, st_));
    HIPCHECK(hipStreamSynchronize(st_));
    *vals = tk_hv_;
    *ids = tk_hi_;
}

void Model::snapshot(int slot) {
    join_commit();
    if (slot >= (int)snaps_.size()) snaps_.resize(slot + 1);
    Snap& s = snaps_[slot];
    if (s.bufs.empty()) s.host = kvbits_active_;
    const hipMemcpyKind kind = s.host ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
    auto salloc_f = [&](size_t n) -> float* {
        if (!s.host) return dalloc<float>(n);
        float* p = nullptr;
        HIPCHECK(hipHostMalloc(&p, n * sizeof(float)));
        return p;
    };
    auto salloc_h = [&](size_t n) -> __half* {
        if (!s.host) return dalloc<__half>(n);
        __half* p = nullptr;
        HIPCHECK(hipHostMalloc(&p, n * sizeof(__half)));
        return p;
    };
    const auto bufs = state_bufs();
    if (s.bufs.empty()) for (auto& [p, n] : bufs) s.bufs.push_back(salloc_f(n));
    for (size_t i = 0; i < bufs.size(); ++i)
        HIPCHECK(hipMemcpyAsync(s.bufs[i], bufs[i].first, bufs[i].second * 4, kind, st_));
    // the pieces of a host checkpoint at this position that decode overwrites (see save_host(slot))
    std::vector<const LayerW*> att;
    for (const auto* w : L_) if (!w->gdn) att.push_back(w);
    if (mtp_) att.push_back(mtp_);
    if (s.tails.empty()) for (size_t i = 0; i < att.size(); ++i) s.tails.push_back(salloc_f(qsa::GS * qsa::ID));
    for (size_t i = 0; i < att.size(); ++i)
        HIPCHECK(hipMemcpyAsync(s.tails[i], att[i]->qc.tail, (size_t)qsa::GS * qsa::ID * 4, kind, st_));
    s.has_res = b_.ok && b_.res;
    if (s.has_res) {
        if (!s.res) s.res = salloc_f(hc::HD);
        HIPCHECK(hipMemcpyAsync(s.res, b_.res, hc::HD * 4, kind, st_));
    }
    if (kvbits_active_) {
        const size_t ex_n = (size_t)kvbits::NL * kvbits::EXACT_CAP * kvbits::NKV * kvbits::HD;
        if (!s.exact_k) s.exact_k = salloc_h(ex_n);
        if (!s.exact_v) s.exact_v = salloc_h(ex_n);
        HIPCHECK(hipMemcpyAsync(s.exact_k, kb_->cc.exact_K, ex_n * 2, kind, st_));
        HIPCHECK(hipMemcpyAsync(s.exact_v, kb_->cc.exact_V, ex_n * 2, kind, st_));
    }
    HIPCHECK(hipStreamSynchronize(st_));
    s.pos = (int)tokens_.size();
    s.rope_delta = rope_delta_;
    if (kvbits_active_ || getenv("SCORIA_VERBOSE")) {
        size_t vf = 0, vt = 0;
        if (hipMemGetInfo(&vf, &vt) == hipSuccess)
            fprintf(stderr, "VRAM [after snapshot %d, host=%d]: %.1f MiB free / %.1f MiB total\n",
                    slot, (int)s.host, vf / 1048576.0, vt / 1048576.0);
    }
}

void Model::restore(int slot) {
    join_commit();
    if (slot >= (int)snaps_.size() || snaps_[slot].pos < 0) throw std::runtime_error("restore: empty slot");
    Snap& s = snaps_[slot];
    const hipMemcpyKind kind = s.host ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
    const auto bufs = state_bufs();
    for (size_t i = 0; i < bufs.size(); ++i)
        HIPCHECK(hipMemcpyAsync(bufs[i].first, s.bufs[i], bufs[i].second * 4, kind, st_));
    if (kvbits_active_ && s.exact_k && s.exact_v) {
        const size_t ex_n = (size_t)kvbits::NL * kvbits::EXACT_CAP * kvbits::NKV * kvbits::HD;
        HIPCHECK(hipMemcpyAsync(kb_->cc.exact_K, s.exact_k, ex_n * 2, kind, st_));
        HIPCHECK(hipMemcpyAsync(kb_->cc.exact_V, s.exact_v, ex_n * 2, kind, st_));
    }
    HIPCHECK(hipStreamSynchronize(st_));
    tokens_.resize(s.pos);
    vM_ = 0;
    vpos0_ = -1;
    logits_valid_ = false;
}

HostSnapshot Model::save_host(int slot, const std::vector<bool>& need_block, int blk_tok) const {
    join_commit();
    if (kvbits_active_) throw std::runtime_error("save_host: unsupported with KVBits");
    const Snap* sl = nullptr;
    if (slot >= 0) {
        if (slot >= (int)snaps_.size() || snaps_[slot].pos < 0 || snaps_[slot].pos > (int)tokens_.size())
            throw std::runtime_error("save_host: empty slot");
        sl = &snaps_[slot];
    }
    if (blk_tok <= 0 || (blk_tok % qsa::GS) != 0)
        throw std::runtime_error("save_host: bad blk_tok");

    HostSnapshot snap;
    snap.pos = sl ? sl->pos : (int)tokens_.size();
    snap.rope_delta = sl ? sl->rope_delta : rope_delta_;
    snap.kv8 = kv8_;
    snap.has_mtp = (mtp_ != nullptr);
    snap.blk_tok = blk_tok;
    snap.tokens.assign(tokens_.begin(), tokens_.begin() + snap.pos);

    // 1. Recurrent states (GDN conv[0..1], rec + PLE state)
    const auto bufs = state_bufs();
    size_t tot_f = 0;
    for (auto& [p, n] : bufs) tot_f += n;
    snap.state.resize(tot_f);
    size_t off_f = 0;
    for (size_t i = 0; i < bufs.size(); ++i) {
        const auto [p, n] = bufs[i];
        HIPCHECK(hipMemcpyAsync(snap.state.data() + off_f, sl ? sl->bufs[i] : p, n * 4, hipMemcpyDeviceToHost, st_));
        off_f += n;
    }

    // 2. Last token residual (b_.res[0]) if allocated
    if (sl ? sl->has_res : (b_.ok && b_.res)) {
        snap.last_res.resize(hc::HD);
        HIPCHECK(hipMemcpyAsync(snap.last_res.data(), sl ? sl->res : b_.res, hc::HD * 4, hipMemcpyDeviceToHost, st_));
    }

    // 3. Block-native QSA (+ optional MTP) KV caches for positions [0 .. pos).
    //    Each block matches the exact SCKV0002 .blk layer-major format byte-for-byte.
    std::vector<const LayerW*> qsa_layers;
    for (const auto* w : L_) if (!w->gdn) qsa_layers.push_back(w);
    if (mtp_) qsa_layers.push_back(mtp_);
    snap.n_qsa = (int)qsa_layers.size();

    const size_t pos = (size_t)snap.pos;
    const size_t bt = (size_t)blk_tok;
    const size_t n_blk = pos / bt;
    const size_t rem = pos - n_blk * bt;
    const size_t bg = bt / qsa::GS;
    const size_t rem_ng = rem / qsa::GS;
    const size_t kv_tok = kv8_ ? (size_t)(qsa::NKV * qsa::HD) : (size_t)(qsa::NKV * qsa::HD * 2);
    const size_t sc_tok = kv8_ ? (size_t)(qsa::NKV * qsa::KVNG * 2) : 0;
    const size_t ik_grp = (size_t)qsa::ID * 2;
    const size_t tail_bytes = (size_t)qsa::GS * qsa::ID * 4;
    const size_t blk_k_sz = bt * kv_tok, blk_s_sz = bt * sc_tok, blk_i_sz = bg * ik_grp;
    const size_t blk_bytes = qsa_layers.size() * (2 * blk_k_sz + 2 * blk_s_sz + blk_i_sz);
    const size_t rem_k_sz = rem * kv_tok, rem_s_sz = rem * sc_tok, rem_i_sz = rem_ng * ik_grp;
    const size_t tail_blob_bytes = qsa_layers.size() * (2 * rem_k_sz + 2 * rem_s_sz + rem_i_sz + tail_bytes);

    struct CopyJob { uint8_t* dst; const void* src; size_t bytes; };
    std::vector<CopyJob> host_jobs;

    snap.kv_blocks.resize(n_blk);
    for (size_t b = 0; b < n_blk; ++b) {
        if (!need_block.empty() && (b >= need_block.size() || !need_block[b])) continue;
        auto blk = std::make_shared<RawBytes>();
        blk->alloc(blk_bytes);   // uninitialized — avoids zero-filling gigabytes!
        uint8_t* dst = blk->data();
        const size_t t0 = b * bt;
        const size_t g0 = b * bg;
        for (size_t li = 0; li < qsa_layers.size(); ++li) {
            const LayerW* w = qsa_layers[li];
            if (kv8_) {
    if (kv_stream_) {
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_K8 + t0 * kv_tok, blk_k_sz}); dst += blk_k_sz;
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_V8 + t0 * kv_tok, blk_k_sz}); dst += blk_k_sz;
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_Ks + t0 * sc_tok, blk_s_sz}); dst += blk_s_sz;
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_Vs + t0 * sc_tok, blk_s_sz}); dst += blk_s_sz;
                } else {
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.K8 + t0 * kv_tok, blk_k_sz, hipMemcpyDeviceToHost, st_)); dst += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.V8 + t0 * kv_tok, blk_k_sz, hipMemcpyDeviceToHost, st_)); dst += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Ks + t0 * sc_tok, blk_s_sz, hipMemcpyDeviceToHost, st_)); dst += blk_s_sz;
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Vs + t0 * sc_tok, blk_s_sz, hipMemcpyDeviceToHost, st_)); dst += blk_s_sz;
                }
            } else {
    if (kv_stream_) {
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_K + t0 * kv_tok, blk_k_sz}); dst += blk_k_sz;
                    host_jobs.push_back({dst, (const uint8_t*)w->qc.H_V + t0 * kv_tok, blk_k_sz}); dst += blk_k_sz;
                } else {
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.K + t0 * kv_tok, blk_k_sz, hipMemcpyDeviceToHost, st_)); dst += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.V + t0 * kv_tok, blk_k_sz, hipMemcpyDeviceToHost, st_)); dst += blk_k_sz;
                }
            }
            HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Ik + g0 * ik_grp, blk_i_sz, hipMemcpyDeviceToHost, st_));
            dst += blk_i_sz;
        }
        snap.kv_blocks[b] = std::move(blk);
    }

    snap.kv_tail.alloc(tail_blob_bytes);
    {
        uint8_t* dst = snap.kv_tail.data();
        const size_t t0 = n_blk * bt;
        const size_t g0 = n_blk * bg;
        for (size_t li = 0; li < qsa_layers.size(); ++li) {
            const LayerW* w = qsa_layers[li];
            if (rem) {
                if (kv8_) {
        if (kv_stream_) {
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_K8 + t0 * kv_tok, rem_k_sz}); dst += rem_k_sz;
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_V8 + t0 * kv_tok, rem_k_sz}); dst += rem_k_sz;
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_Ks + t0 * sc_tok, rem_s_sz}); dst += rem_s_sz;
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_Vs + t0 * sc_tok, rem_s_sz}); dst += rem_s_sz;
                    } else {
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.K8 + t0 * kv_tok, rem_k_sz, hipMemcpyDeviceToHost, st_)); dst += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.V8 + t0 * kv_tok, rem_k_sz, hipMemcpyDeviceToHost, st_)); dst += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Ks + t0 * sc_tok, rem_s_sz, hipMemcpyDeviceToHost, st_)); dst += rem_s_sz;
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Vs + t0 * sc_tok, rem_s_sz, hipMemcpyDeviceToHost, st_)); dst += rem_s_sz;
                    }
                } else {
        if (kv_stream_) {
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_K + t0 * kv_tok, rem_k_sz}); dst += rem_k_sz;
                        host_jobs.push_back({dst, (const uint8_t*)w->qc.H_V + t0 * kv_tok, rem_k_sz}); dst += rem_k_sz;
                    } else {
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.K + t0 * kv_tok, rem_k_sz, hipMemcpyDeviceToHost, st_)); dst += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.V + t0 * kv_tok, rem_k_sz, hipMemcpyDeviceToHost, st_)); dst += rem_k_sz;
                    }
                }
            }
            if (rem_i_sz) {
                HIPCHECK(hipMemcpyAsync(dst, (const uint8_t*)w->qc.Ik + g0 * ik_grp, rem_i_sz, hipMemcpyDeviceToHost, st_));
                dst += rem_i_sz;
            }
            HIPCHECK(hipMemcpyAsync(dst, sl ? sl->tails[li] : w->qc.tail, tail_bytes, hipMemcpyDeviceToHost, st_));
            dst += tail_bytes;
        }
    }

    HIPCHECK(hipStreamSynchronize(st_));
    if (!host_jobs.empty()) {
        // Parallel CPU memcpy for mapped host KV (4 MiB slices so even a single 49 MiB block uses 8 threads)
        struct Slice { uint8_t* dst; const uint8_t* src; size_t bytes; };
        std::vector<Slice> slices;
        constexpr size_t CH = 4ull << 20;
        for (const auto& j : host_jobs) {
            for (size_t o = 0; o < j.bytes; o += CH)
                slices.push_back({j.dst + o, (const uint8_t*)j.src + o, std::min(CH, j.bytes - o)});
        }
        std::atomic<size_t> idx{0};
        const size_t nt = std::min<size_t>(8, slices.size());
        if (nt <= 1) {
            for (const auto& s : slices) std::memcpy(s.dst, s.src, s.bytes);
        } else {
            std::vector<std::thread> th;
            th.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                th.emplace_back([&]() {
                    for (;;) {
                        const size_t i = idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= slices.size()) break;
                        std::memcpy(slices[i].dst, slices[i].src, slices[i].bytes);
                    }
                });
            }
            for (auto& x : th) x.join();
        }
    }
    return snap;
}

void Model::restore_host(const HostSnapshot& snap, int skip_kv_blocks) {
    join_commit();
    if (kvbits_active_) throw std::runtime_error("restore_host: unsupported with KVBits");
    if (snap.kv8 != kv8_) throw std::runtime_error("restore_host: kv format mismatch");
    if (snap.pos < 0 || snap.pos > opt_.max_ctx) throw std::runtime_error("restore_host: pos out of range");
    if (snap.blk_tok <= 0 || (snap.blk_tok % qsa::GS) != 0) throw std::runtime_error("restore_host: bad blk_tok");

    const auto bufs = state_bufs();
    size_t need_f = 0;
    for (auto& [p, n] : bufs) need_f += n;
    if (snap.state.size() != need_f) throw std::runtime_error("restore_host: state size mismatch");
    size_t off_f = 0;
    for (auto& [p, n] : bufs) {
        HIPCHECK(hipMemcpyAsync(p, snap.state.data() + off_f, n * 4, hipMemcpyHostToDevice, st_));
        off_f += n;
    }
    if (b_.ok && b_.res && snap.last_res.size() == hc::HD) {
        HIPCHECK(hipMemcpyAsync(b_.res, snap.last_res.data(), hc::HD * 4, hipMemcpyHostToDevice, st_));
    }

    std::vector<LayerW*> qsa_layers;
    for (auto* w : L_) if (!w->gdn) qsa_layers.push_back(w);
    if (mtp_ && snap.has_mtp) qsa_layers.push_back(mtp_);
    const size_t n_qsa_snap = (size_t)snap.n_qsa;
    if (n_qsa_snap < qsa_layers.size()) throw std::runtime_error("restore_host: layer count mismatch");

    const size_t pos = (size_t)snap.pos;
    const size_t bt = (size_t)snap.blk_tok;
    const size_t n_blk = pos / bt;
    const size_t rem = pos - n_blk * bt;
    const size_t bg = bt / qsa::GS;
    const size_t rem_ng = rem / qsa::GS;
    const size_t kv_tok = kv8_ ? (size_t)(qsa::NKV * qsa::HD) : (size_t)(qsa::NKV * qsa::HD * 2);
    const size_t sc_tok = kv8_ ? (size_t)(qsa::NKV * qsa::KVNG * 2) : 0;
    const size_t ik_grp = (size_t)qsa::ID * 2;
    const size_t tail_bytes = (size_t)qsa::GS * qsa::ID * 4;
    const size_t blk_k_sz = bt * kv_tok, blk_s_sz = bt * sc_tok, blk_i_sz = bg * ik_grp;
    const size_t blk_bytes = n_qsa_snap * (2 * blk_k_sz + 2 * blk_s_sz + blk_i_sz);
    const size_t rem_k_sz = rem * kv_tok, rem_s_sz = rem * sc_tok, rem_i_sz = rem_ng * ik_grp;
    const size_t tail_blob_bytes = n_qsa_snap * (2 * rem_k_sz + 2 * rem_s_sz + rem_i_sz + tail_bytes);
    if (snap.kv_blocks.size() != n_blk || snap.kv_tail.size() != tail_blob_bytes)
        throw std::runtime_error("restore_host: kv blob size mismatch");

    struct CopyJob { uint8_t* dst; const uint8_t* src; size_t bytes; };
    std::vector<CopyJob> host_jobs;

    const size_t b0 = (size_t)std::max(0, std::min<int>(skip_kv_blocks, (int)n_blk));
    for (size_t b = b0; b < n_blk; ++b) {
        if (!snap.kv_blocks[b] || snap.kv_blocks[b]->size() != blk_bytes)
            throw std::runtime_error("restore_host: missing kv block");
        const uint8_t* src = snap.kv_blocks[b]->data();
        const size_t t0 = b * bt;
        const size_t g0 = b * bg;
        for (size_t li = 0; li < qsa_layers.size(); ++li) {
            LayerW* w = qsa_layers[li];
            if (kv8_) {
    if (kv_stream_) {
                    host_jobs.push_back({(uint8_t*)w->qc.H_K8 + t0 * kv_tok, src, blk_k_sz}); src += blk_k_sz;
                    host_jobs.push_back({(uint8_t*)w->qc.H_V8 + t0 * kv_tok, src, blk_k_sz}); src += blk_k_sz;
                    host_jobs.push_back({(uint8_t*)w->qc.H_Ks + t0 * sc_tok, src, blk_s_sz}); src += blk_s_sz;
                    host_jobs.push_back({(uint8_t*)w->qc.H_Vs + t0 * sc_tok, src, blk_s_sz}); src += blk_s_sz;
                } else {
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.K8 + t0 * kv_tok, src, blk_k_sz, hipMemcpyHostToDevice, st_)); src += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.V8 + t0 * kv_tok, src, blk_k_sz, hipMemcpyHostToDevice, st_)); src += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Ks + t0 * sc_tok, src, blk_s_sz, hipMemcpyHostToDevice, st_)); src += blk_s_sz;
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Vs + t0 * sc_tok, src, blk_s_sz, hipMemcpyHostToDevice, st_)); src += blk_s_sz;
                }
            } else {
    if (kv_stream_) {
                    host_jobs.push_back({(uint8_t*)w->qc.H_K + t0 * kv_tok, src, blk_k_sz}); src += blk_k_sz;
                    host_jobs.push_back({(uint8_t*)w->qc.H_V + t0 * kv_tok, src, blk_k_sz}); src += blk_k_sz;
                } else {
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.K + t0 * kv_tok, src, blk_k_sz, hipMemcpyHostToDevice, st_)); src += blk_k_sz;
                    HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.V + t0 * kv_tok, src, blk_k_sz, hipMemcpyHostToDevice, st_)); src += blk_k_sz;
                }
            }
            HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Ik + g0 * ik_grp, src, blk_i_sz, hipMemcpyHostToDevice, st_));
            src += blk_i_sz;
        }
    }

    {
        const uint8_t* src = snap.kv_tail.data();
        const size_t t0 = n_blk * bt;
        const size_t g0 = n_blk * bg;
        for (size_t li = 0; li < qsa_layers.size(); ++li) {
            LayerW* w = qsa_layers[li];
            if (rem) {
                if (kv8_) {
        if (kv_stream_) {
                        host_jobs.push_back({(uint8_t*)w->qc.H_K8 + t0 * kv_tok, src, rem_k_sz}); src += rem_k_sz;
                        host_jobs.push_back({(uint8_t*)w->qc.H_V8 + t0 * kv_tok, src, rem_k_sz}); src += rem_k_sz;
                        host_jobs.push_back({(uint8_t*)w->qc.H_Ks + t0 * sc_tok, src, rem_s_sz}); src += rem_s_sz;
                        host_jobs.push_back({(uint8_t*)w->qc.H_Vs + t0 * sc_tok, src, rem_s_sz}); src += rem_s_sz;
                    } else {
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.K8 + t0 * kv_tok, src, rem_k_sz, hipMemcpyHostToDevice, st_)); src += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.V8 + t0 * kv_tok, src, rem_k_sz, hipMemcpyHostToDevice, st_)); src += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Ks + t0 * sc_tok, src, rem_s_sz, hipMemcpyHostToDevice, st_)); src += rem_s_sz;
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Vs + t0 * sc_tok, src, rem_s_sz, hipMemcpyHostToDevice, st_)); src += rem_s_sz;
                    }
                } else {
        if (kv_stream_) {
                        host_jobs.push_back({(uint8_t*)w->qc.H_K + t0 * kv_tok, src, rem_k_sz}); src += rem_k_sz;
                        host_jobs.push_back({(uint8_t*)w->qc.H_V + t0 * kv_tok, src, rem_k_sz}); src += rem_k_sz;
                    } else {
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.K + t0 * kv_tok, src, rem_k_sz, hipMemcpyHostToDevice, st_)); src += rem_k_sz;
                        HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.V + t0 * kv_tok, src, rem_k_sz, hipMemcpyHostToDevice, st_)); src += rem_k_sz;
                    }
                }
            }
            if (rem_i_sz) {
                HIPCHECK(hipMemcpyAsync((uint8_t*)w->qc.Ik + g0 * ik_grp, src, rem_i_sz, hipMemcpyHostToDevice, st_));
                src += rem_i_sz;
            }
            HIPCHECK(hipMemcpyAsync(w->qc.tail, src, tail_bytes, hipMemcpyHostToDevice, st_));
            src += tail_bytes;
            if (kv_stream_) HIPCHECK(hipMemsetAsync(w->qc.tag, -1, (size_t)kv_cache_g_ * 4, st_));
        }
    }

    if (!host_jobs.empty()) {
        std::vector<CopyJob> slices;
        constexpr size_t CH = 4ull << 20;
        for (const auto& j : host_jobs) {
            for (size_t o = 0; o < j.bytes; o += CH)
                slices.push_back({j.dst + o, j.src + o, std::min(CH, j.bytes - o)});
        }
        std::atomic<size_t> idx{0};
        const size_t nt = std::min<size_t>(8, slices.size());
        if (nt <= 1) {
            for (const auto& s : slices) std::memcpy(s.dst, s.src, s.bytes);
        } else {
            std::vector<std::thread> th;
            th.reserve(nt);
            for (size_t t = 0; t < nt; ++t) {
                th.emplace_back([&]() {
                    for (;;) {
                        const size_t i = idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= slices.size()) break;
                        std::memcpy(slices[i].dst, slices[i].src, slices[i].bytes);
                    }
                });
            }
            for (auto& x : th) x.join();
        }
    }
    HIPCHECK(hipStreamSynchronize(st_));
    tokens_ = snap.tokens;
    rope_delta_ = snap.rope_delta;
    HIPCHECK(hipMemcpy(rope_delta_d_, &rope_delta_, 4, hipMemcpyHostToDevice));
    vis_embeds_.clear();
    vis_pos3_.clear();
    vis_cursor_ = 0;
    logits_valid_ = false;
    blogits_m_ = -1;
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

void Model::gemv_q6(const Q6Mat& m, const float* x, float* y) {
    switch (m.K) {
    case 2048: gemv::q6k<2048, 2><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.hbits, m.scales, x, y, m.N); return;
    case 4096: gemv::q6k<4096, 2><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.hbits, m.scales, x, y, m.N); return;
    }
    constexpr int RPW = 2;
    gemv::q6g<RPW, true><<<(m.N + 8 * RPW - 1) / (8 * RPW), 256, 0, st_>>>(m.codes, m.hbits, m.scales, x, y, m.N, m.K);
}

void Model::gemv_head(const float* x, float* y) {
    if (head_q6_) gemv_q6(lm_head_q6_, x, y);
    else gemv(lm_head_, x, y);
}

// host: hashed n-gram rows for the token at pos -> emb_h_ (f32 [16 heads x 128]) -> emb_d_
void Model::ple_embed(int pos) { ple_embed_to(pos, ple_pin_); }

void Model::ple_embed_to(int pos, float* dst, int seg) {
    if (seg < 0) {
        seg = 0;
        for (int j = pos - 1; j >= 0; --j)
            if (tokens_[j] == eos_) { seg = j + 1; break; }
    }
    auto sh = [&](int s) -> int64_t { const int i = pos - s; return (i >= 0 && i >= seg) ? tokens_[i] : eos_; };
    const int64_t m2 = (sh(0) * ple_mult_[0]) ^ (sh(1) * ple_mult_[1]);
    const int64_t m3 = m2 ^ (sh(2) * ple_mult_[2]);
    const Tensor& tab = pack_.t("layers.1.ple.ple_embedding.table");
    const uint8_t* base = tab.part("data").host;
    const int D = (int)tab.shape[1], nb = D / 32;
    static constexpr int8_t kIQ4NL[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const bool is_q8 = (tab.enc == "q8_0");
    const bool is_iq4nl = (tab.enc == "iq4_nl");
    const bool is_q5_1 = (tab.enc == "q5_1");
    const bool is_f16 = (tab.enc == "f16");
    for (int h = 0; h < 16; ++h) {
        const int64_t mixed = h < 8 ? m2 : m3;
        const int64_t row = mixed % ple_size_[h] + ple_off_[h];
        float* out = dst + h * D;
        if (is_q8) {
            const uint8_t* r = base + (size_t)row * nb * 34;
            for (int b = 0; b < nb; ++b) {
                uint16_t dh;
                std::memcpy(&dh, r + b * 34, 2);
                const float d = (float)*reinterpret_cast<const _Float16*>(&dh);
                const int8_t* q = reinterpret_cast<const int8_t*>(r + b * 34 + 2);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * q[j];
            }
        } else if (is_iq4nl) {
            const uint8_t* r = base + (size_t)row * nb * 18;
            for (int b = 0; b < nb; ++b) {
                uint16_t dh;
                std::memcpy(&dh, r + b * 18, 2);
                const float d = (float)*reinterpret_cast<const _Float16*>(&dh);
                const uint8_t* qs = r + b * 18 + 2;
                for (int j = 0; j < 16; ++j) {
                    out[b * 32 + j]      = d * kIQ4NL[qs[j] & 0xF];
                    out[b * 32 + j + 16] = d * kIQ4NL[qs[j] >> 4];
                }
            }
        } else if (is_q5_1) {
            const uint8_t* r = base + (size_t)row * nb * 24;
            for (int b = 0; b < nb; ++b) {
                uint16_t dh, mh;
                uint32_t qh;
                std::memcpy(&dh, r + b * 24, 2);
                std::memcpy(&mh, r + b * 24 + 2, 2);
                std::memcpy(&qh, r + b * 24 + 4, 4);
                const float d = (float)*reinterpret_cast<const _Float16*>(&dh);
                const float m = (float)*reinterpret_cast<const _Float16*>(&mh);
                const uint8_t* qs = r + b * 24 + 8;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = (qs[j] & 0xF) | (((qh >> j) & 1) << 4);
                    const int x1 = (qs[j] >> 4)  | (((qh >> (j + 16)) & 1) << 4);
                    out[b * 32 + j]      = d * x0 + m;
                    out[b * 32 + j + 16] = d * x1 + m;
                }
            }
        } else if (is_f16) {
            const uint16_t* r = reinterpret_cast<const uint16_t*>(base) + (size_t)row * D;
            for (int j = 0; j < D; ++j) out[j] = (float)*reinterpret_cast<const _Float16*>(&r[j]);
        } else {   // bf16
            const uint16_t* r = reinterpret_cast<const uint16_t*>(base) + (size_t)row * D;
            for (int j = 0; j < D; ++j) {
                uint32_t u = (uint32_t)r[j] << 16;
                std::memcpy(&out[j], &u, 4);
            }
        }
    }
}

int Model::step(int token, int pos) {
    join_commit();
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
    const int NB = hc_nb();
    const int NBU = NB;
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
        if (hc_old()) {
            hc::down_partial(NB, 272, st_, dc, ds, res_, g, a, pending ? blk_ : nullptr, inject_);
            mark("hc down_partial");
            hc::up_mix(NBU, 256, st_, up.codes, up.scales, a, res_, g, mixed_, inject_, acc_of(mix_i + 1), NB);
            mark("hc up_mix");
        } else {
            hc::mix(NB + hc_nu(NBU), 272, st_, dc, ds, up.codes, up.scales, res_, g, a, pending ? blk_ : nullptr, inject_,
                                               mixed_, inject_, acc_of(mix_i + 1), NB);
            mark("hc mix");
        }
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
    if (kvbits_active_)
        HIPCHECK(hipMemsetAsync(kb_->z_raw, 0, kvbits::C * 4, st_));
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
                                                         w->rec, w->rec, w->A_log, w->dt_bias, core, z, w->norm_w, o,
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
                if (kvbits_active_ && w->qsa_idx >= 0) {
                    const int ql = w->qsa_idx;
                    const kvbits::CodecLayer kl = kb_->layer(ql);
                    kvbits::kvbits_prep_all<true><<<qsa::NH + 2 * qsa::NKV + qsa::IH + 1, 256, 0, st_>>>(
                        q, k, v, ix, w->qp, w->qc, kb_->cc, ql, pos_d_, qf_, qgate_, iq_, 0,
                        nullptr, nullptr, 0, nullptr, rope_delta_d_);
                    mark("qsa prep+prep_index");
                    qsa::index_scores_persist_m<1><<<std::min(score_blocks, 512), 256, 0, st_>>>(iq_, w->qc.Ik, pos_d_, score_, 0);
                    mark("qsa index_scores");
                    qsa::launch_select_topk2(opt_.max_ctx / qsa::GS, 1, score_, pos_d_, selg_, nsel_, 0, st_);
                    mark("qsa select");
                    kvbits::kvbits_encode_layer_accum<<<dim3(kvbits::R_LAYER / 8, 1), 256, 0, st_>>>(
                        kb_->cc, ql, kb_->W_enc + (size_t)ql * kvbits::R_LAYER * kvbits::KV_DIM_LAYER,
                        kb_->mu_K + (size_t)ql * kvbits::NKV * kvbits::HD,
                        kb_->mu_V + (size_t)ql * kvbits::NKV * kvbits::HD, pos_d_, kb_->z_raw, 0);
                    kvbits::kvbits_project_q<<<dim3(qsa::NH, kvbits::R_LAYER / 256, 1), 256, 0, st_>>>(
                        qf_, kl, kb_->q_z, kb_->q_bias);
                    kvbits::kvbits_qsa_attn_partial<<<dim3(qsa::NH / 4, KVBitsState::S_DEC, 1), 192, 0, st_>>>(
                        qf_, kb_->q_z, kb_->q_bias, kl, kb_->cc, selg_, nsel_, pos_d_,
                        kb_->pm, kb_->pl_tot, kb_->pl_comp, kb_->pacc_z, kb_->pacc_v);
                    kvbits::kvbits_combine_splits<<<dim3(qsa::NH, kvbits::R_LAYER / 256, 1), 256, 0, st_>>>(
                        kb_->pm, kb_->pl_tot, kb_->pl_comp, kb_->pacc_z, kb_->pacc_v, KVBitsState::S_DEC,
                        kb_->l_tot, kb_->l_comp, kb_->acc_z, kb_->acc_v);
                    kvbits::kvbits_decode_v<<<dim3(qsa::NH, qsa::HD / 8, 1), 256, 0, st_>>>(
                        kb_->acc_z, kb_->acc_v, kb_->l_tot, kb_->l_comp, qgate_, kl, att);
                    mark("qsa attn");
                } else {
                    qsa::prep_all<<<qsa::NH + 2 * qsa::NKV + qsa::IH + 1, 256, 0, st_>>>(q, k, v, ix, w->qp, w->qc, pos_d_, qf_, qgate_, iq_, 0, nullptr, rope_delta_d_);
                    mark("qsa prep+prep_index");
                    qsa::index_scores_persist_m<1><<<std::min(score_blocks, 512), 256, 0, st_>>>(iq_, w->qc.Ik, pos_d_, score_, 0);
                    mark("qsa index_scores");
                    qsa::launch_select_topk2(opt_.max_ctx / qsa::GS, 1, score_, pos_d_, selg_, nsel_, 0, st_);
                    if (kv_stream_) qsa::cache_fetch<<<dim3(qsa::BUDGET_G, 1), 256, 0, st_>>>(w->qc, selg_, nsel_);
                    mark("qsa select");
                    if (kv8_) qsa::attn_partial<true><<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pos_d_, pm_, pl_, pacc_);
                    else qsa::attn_partial<<<dim3(qsa::NKV, 16), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pos_d_, pm_, pl_, pacc_);
                    qsa::attn_combine<<<qsa::NH, 256, 0, st_>>>(pm_, pl_, pacc_, 16, qgate_, att);
                    mark("qsa attn");
                }
            }
            if (!skip("qsao")) gemv(w->o, att, blk_);
            mark("qsa o gemv");
        }
        combine();
        const bool fuse_route = !hc_old() && !moe_old_ && !skip("route");
        if (fuse_route) {   // MLP-side hc mix + router in one launch (kernels/mixroute.h)
            hc::Acc* a = acc_of(mix_i);
            mixroute::mix_route(NB + hc_nu(NBU) + moe2::ROUTE_BLOCKS, 272, st_, 
                w->md_c, w->md_s, w->m_up.codes, w->m_up.scales, res_, w->m_gam, a, pending ? blk_ : nullptr, inject_,
                mixed_, inject_, acc_of(mix_i + 1), NB, hc_nu(NBU), (const __hip_bfloat16*)w->router,
                (const __hip_bfloat16*)w->sgate, rlogits_, route_cnt_, ids_, w_, sgate_);
            mark("hc mix + route");
            ++mix_i;
            pending = false;
        } else {
            hc_mix(w->md_c, w->md_s, w->m_up, w->m_gam);
        }
        if (!moe_old_) {   // MoE, fused: route | gate-up (+ shared gate|up) | down over all 9 experts + combine
            if (!fuse_route && !skip("route")) moe2::route<<<33, 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate, mixed_,
                                             rlogits_, route_cnt_, ids_, w_, sgate_);
            mark("moe2 route");
            if (ids_dump_) {   // debug (SCORIA_DUMP_IDS, non-graph): routed expert ids per layer
                HIPCHECK(hipMemcpyAsync(ids_pin_ + 8 * l, ids_, 32, hipMemcpyDeviceToHost, st_));
            }
            float* sgu = tmp_;
            moe2::gu_fmt(w->gf, w->uf, [&](auto G, auto U) {
                moe2::gateup<moe2::GU_RPW, decltype(U)::value, decltype(G)::value><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                    w->ew_g, w->ew_u, ids_, mixed_, eh_, w->sh_gu.codes, w->sh_gu.scales, sgu);
            });
            mark("moe2 gateup");
            moe2::dn_fmt(w->df, [&](auto D) {
                moe2::down<1, 8, decltype(D)::value><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids_, w_, eh_, w->sh_d.codes,
                                                                              w->sh_d.scales, sgu, sgate_, blk_);
            });
            mark("moe2 down");
        } else {
            if (!w->gu_c || w->df != moe2::FQ4) throw std::runtime_error("SCORIA_MOE_OLD needs merged q4g32 experts");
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
    if (kvbits_active_)
        kvbits::kvbits_quant_pack_pos<<<1, 256, 0, st_>>>(kb_->z_raw, kb_->cc.codes, kb_->cc.alpha, pos_d_);
    {   // final hyper-connection mixer (no inject) + head
        if (mix_i != n_mix) throw std::runtime_error("hc mix count");
        const Mat up = hcup("hyper_connection_mixer.input_mix_weight_up.weight");
        if (hc_old()) {
            hc::down_partial(NB, 272, st_, fin_codes_, fin_scales_, res_, gam_all_, acc_of(n_mix),
                                                   pending ? blk_ : nullptr, inject_);
            mark("final hc down");
            hc::up_mix(NBU, 256, st_, up.codes, up.scales, acc_of(n_mix), res_, gam_all_, mixed_, inject_,
                                            acc_of(n_mix + 1), NB);
            mark("final hc up");
        } else {
            hc::mix(NB + NBU, 272, st_, fin_codes_, fin_scales_, up.codes, up.scales, res_, gam_all_, acc_of(n_mix),
                                               pending ? blk_ : nullptr, inject_, mixed_, inject_, acc_of(n_mix + 1), NB);
            mark("final hc mix");
        }
        if (!skip("head")) gemv_head(mixed_, logits_d_);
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

void Model::gemv_m_q6(const Q6Mat& m, const float* x, int xs, float* y, int ys, int M) {
#define SC_GM6(MM) \
    case MM: \
        if (m.K == 2048) { gemv::q6k_m<2048, 2, MM><<<(m.N + 15) / 16, 256, 0, st_>>>(m.codes, m.hbits, m.scales, x, xs, y, ys, m.N); return; } \
        break;
    switch (M) { SC_GM6(1) SC_GM6(2) SC_GM6(3) SC_GM6(4) SC_GM6(5) SC_GM6(6) SC_GM6(7) SC_GM6(8) }
#undef SC_GM6
    for (int t = 0; t < M; ++t) gemv_q6(m, x + (size_t)t * xs, y + (size_t)t * ys);
}

void Model::gemv_m_head(const float* x, int xs, float* y, int ys, int M) {
    if (head_q6_) gemv_m_q6(lm_head_q6_, x, xs, y, ys, M);
    else gemv_m(lm_head_, x, xs, y, ys, M);
}

void Model::run_graph(std::map<int, hipGraphExec_t>& cache, int key, const std::function<void()>& fn) {
    if (!use_graph_) { fn(); return; }
    hipGraphExec_t& ge = cache[key];
    if (!ge) {
        hipGraph_t g;
        HIPCHECK(hipStreamBeginCapture(st_, hipStreamCaptureModeGlobal));
        fn();
        HIPCHECK(hipStreamEndCapture(st_, &g));
        if (getenv("SCORIA_GRAPH_NODES")) {
            size_t nn = 0;
            HIPCHECK(hipGraphGetNodes(g, nullptr, &nn));
            fprintf(stderr, "graph key %d: %zu nodes\n", key, nn);
        }
        HIPCHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        HIPCHECK(hipGraphDestroy(g));
    }
    HIPCHECK(hipGraphLaunch(ge, st_));
}

static void stage_tokens(const uint16_t* E, const int* tokens, int M, float* emb_pin) {
    for (int t = 0; t < M; ++t) {
        const uint16_t* e = E + (size_t)tokens[t] * hc::NE;
        float* dst = emb_pin + (size_t)t * hc::NE;
        for (int i = 0; i < hc::NE; ++i) { uint32_t u = (uint32_t)e[i] << 16; std::memcpy(&dst[i], &u, 4); }
    }
}

void Model::step_batch(const int* tokens, int M, int pos0, int* out) {
    join_commit();
    if (M < 1 || M > MMAX) throw std::runtime_error("step_batch: M out of range");
    if (pos0 != (int)tokens_.size()) throw std::runtime_error("positions must be fed in order");
    if (pos0 + M > opt_.max_ctx) throw std::runtime_error("context full");
    for (int t = 0; t < M; ++t) tokens_.push_back(tokens[t]);
    logits_valid_ = false;
    blogits_m_ = -1;
    stage_tokens((const uint16_t*)pack_.t("embed_tokens.weight").part("data").host, tokens, M, b_.emb_pin);
    for (int t = 0; t < M; ++t) {
        if (has_ple_) ple_embed_to(pos0 + t, b_.ple_pin + (size_t)t * hc::NE);
        b_.pos_pin[t] = pos0 + t;
    }
    const int parity0 = pos0 & 1;
    const bool keep = vM_ < 0;   // set by step_verify
    run_graph(bgraph_, (M * 2 + parity0) * 2 + keep, [&] { enqueue_batch(M, parity0, keep); });
    HIPCHECK(hipStreamSynchronize(st_));
    if (dflash_ && !keep && df_pf_count_ + M <= 2048) {
        if (df_pf_count_ == 0) df_pf_pos0_ = pos0;
        std::memcpy(df_pf_taps_.data() + (size_t)df_pf_count_ * 5 * hc::NE, df_taps_pin_, (size_t)M * 5 * hc::NE * 2);
        df_pf_count_ += M;
    }
    static const int prof_from = getenv("SCORIA_PROF_FROM") ? atoi(getenv("SCORIA_PROF_FROM")) : 8;
    if (prof_ && pos0 >= prof_from) {
        for (int i = 1; i < pn_; ++i) {
            float ms; HIPCHECK(hipEventElapsedTime(&ms, pev_[i - 1], pev_[i]));
            psum_[plab_[i]] += ms;
            pcnt_[plab_[i]] += 1;
        }
        ++psteps_;
    }
    for (int t = 0; t < M; ++t) out[t] = b_.out_pin[t];
}

void Model::step_verify(const int* tokens, int M, int pos0, int* out) {
    join_commit();
    if (M > spec_m_) throw std::runtime_error("step_verify: window larger than spec_max");
    vM_ = -1;
    try { step_batch(tokens, M, pos0, out); } catch (...) { vM_ = 0; throw; }
    vM_ = M;
    vpos0_ = pos0;
}

// Commit as one launch (no host sync): every GDN layer's state / conv and the PLE state from token a's slots.
struct CopyList {
    const void* src[64];
    float* dst[64];
    int n4[64];   // float4 count
    int bf16[64]; // 0 = FP32 copy, 1 = BF16 -> FP32 expansion
};
__global__ void __launch_bounds__(256) copy_list(CopyList L) {
    const int j = blockIdx.y;
    float4* d = reinterpret_cast<float4*>(L.dst[j]);
    const int begin = blockIdx.x * 256 + threadIdx.x;
    const int step = gridDim.x * 256;
    if (L.bf16[j]) {
        const uint2* s = reinterpret_cast<const uint2*>(L.src[j]);
        for (int i = begin; i < L.n4[j]; i += step) {
            const uint2 v = s[i];
            d[i] = make_float4(
                gdn::rec_from_bf16((uint16_t)v.x),
                gdn::rec_from_bf16((uint16_t)(v.x >> 16)),
                gdn::rec_from_bf16((uint16_t)v.y),
                gdn::rec_from_bf16((uint16_t)(v.y >> 16)));
        }
    } else {
        const float4* s = reinterpret_cast<const float4*>(L.src[j]);
        for (int i = begin; i < L.n4[j]; i += step) d[i] = s[i];
    }
}

void Model::commit(int a) {
    join_commit();
    if (vM_ <= 0 || a < 0 || a >= vM_) throw std::runtime_error("commit: no verify window / bad count");
    const int np = vpos0_ + a + 1;
    CopyList L{};
    int n = 0;
    for (int l = 0; l < n_layers_; ++l) {
        LayerW* w = L_[l];
        if (!w->gdn) continue;
        if (n + 2 > 64) throw std::runtime_error("commit: too many state buffers");
        const int gi = gdn_index_[l];
        L.src[n] = rslot_[gi * spec_m_ + a]; L.dst[n] = w->rec; L.bf16[n] = 1; L.n4[n++] = gdn::NV * gdn::D * gdn::D / 4;
        L.src[n] = cslot_[gi * spec_m_ + a]; L.dst[n] = w->conv[np & 1]; L.bf16[n] = 0; L.n4[n++] = gdn::CONV * 3 / 4;
    }
    if (has_ple_) {
        if (n >= 64) throw std::runtime_error("commit: too many state buffers");
        L.src[n] = pslot_[a]; L.dst[n] = ple_state_; L.bf16[n] = 0; L.n4[n++] = hc::HD * ple::ST / 4;
    }
    if (commit_async_) {
        HIPCHECK(hipEventRecord(ev_vdone_, st_));
        HIPCHECK(hipStreamWaitEvent(cst_, ev_vdone_, 0));
        copy_list<<<dim3(commit_g_, n), 256, 0, cst_>>>(L);
        HIPCHECK(hipGetLastError());
        HIPCHECK(hipEventRecord(ev_commit_, cst_));
        commit_pending_ = true;
    } else {
        copy_list<<<dim3(64, n), 256, 0, st_>>>(L);
        HIPCHECK(hipGetLastError());
    }
    tokens_.resize(np);
    vM_ = 0;
}

const std::vector<float>& Model::batch_logits(int m) {
    join_commit();
    if (blogits_m_ != m) {
        blogits_h_.resize(vocab_);
        HIPCHECK(hipMemcpy(blogits_h_.data(), b_.logits + (size_t)m * vocab_, (size_t)vocab_ * 4, hipMemcpyDeviceToHost));
        blogits_m_ = m;
    }
    return blogits_h_;
}

// hc mix of M tokens (token t's accumulators: 3 per token; mix m uses acc_of(t, m), and zeroes acc_of(t, m + 1))
// experiment: expert ids t*8+k (mode 1, consecutive) or (t*8+k)*31 % 256 (mode 2, scattered)
__global__ void fake_ids(int* ids, int M, int mode) {
    const int i = threadIdx.x;
    if (i < 8 * M) ids[i] = mode == 1 ? i : mode == 3 ? (i & 7) * 29 : (i * 31) % 256;   // 3: every token the same 8
}

void Model::hc_mix_b(Batch& B, int M, int n_mix, int& mix_i, bool& pending, const int8_t* dc, const __half* ds,
                     const Mat& up, const float* g) {
    const int NB = hc_nb();
    auto* A = static_cast<hc::Acc*>(B.acc);
    auto acc_of = [&](int m) { return m == n_mix ? A + 2 : m == n_mix + 1 ? A : A + (m & 1); };   // token 0's; stride 3
    // up_mix blocks per token: any count gives the same result; 384 blocks in all runs ~2.5x slow on gfx1100
    const int NBU = M <= 3 ? 64 : M <= 7 ? 48 : 40;
    if (hc_old() || M > 1) {   // fused mix measured no faster at M = 4 (blocks waiting crowd the down phase)
        if (!skip("hcdown")) hc::down_partial(dim3(NB, M), 272, st_, dc, ds, B.res, g, acc_of(mix_i), pending ? B.blk : nullptr, B.inject);
        mark("hc down");
        if (!skip("hcup")) hc::up_mix(dim3(NBU, M), 256, st_, up.codes, up.scales, acc_of(mix_i), B.res, g, B.mixed, B.inject,
                                                 acc_of(mix_i + 1), NB);
    } else {
        hc::mix(dim3(NB + NBU, M), 272, st_, dc, ds, up.codes, up.scales, B.res, g, acc_of(mix_i), pending ? B.blk : nullptr,
                                                    B.inject, B.mixed, B.inject, acc_of(mix_i + 1), NB);
        mark("hc mix");
    }
    ++mix_i;
    pending = false;
}

// One decoder layer over M tokens. Weight-streaming stages run once for all M; stages that carry state from token to
// token (PLE conv, GDN recurrence + conv, QSA caches) run per token in order. keep: token t's GDN state / conv go to
// slot t (gi = the layer's GDN ordinal) and the PLE state is copied to its slot after token t.
void Model::layer_b(LayerW* w, Batch& B, int M, int parity0, int n_mix, int& mix_i, bool& pending, bool keep, int gi, int tap_idx) {
    constexpr int TS = 16384;
    const int score_blocks = (opt_.max_ctx / qsa::GS + 7) / 8;
    auto R = [&](int t) { return B.res + (size_t)t * hc::HD; };
    auto MX = [&](int t) { return B.mixed + (size_t)t * hc::NE; };
    auto INJ = [&](int t) { return B.inject + (size_t)t * 8; };
    auto BLK = [&](int t) { return B.blk + (size_t)t * hc::NE; };
    auto TMP = [&](int t) { return B.tmp + (size_t)t * TS; };
    auto TMP2 = [&](int t) { return B.tmp2 + (size_t)t * TS; };
    if (w->ple) {
        if (pending) {
            hc::combine<<<dim3(hc::HD / 256, M), 256, 0, st_>>>(R(0), BLK(0), INJ(0));
            pending = false;
        }
        gemv_m(w->pk, B.ple_dev, hc::NE, B.ple_key, hc::HD, M);
        gemv_m(w->pv, B.ple_dev, hc::NE, B.ple_val, hc::NE, M);
        for (int t = 0; t < M; ++t) {
            ple::mix<<<ple::HC, 1024, 0, st_>>>(B.ple_key + (size_t)t * hc::HD, B.ple_val + (size_t)t * hc::NE, R(t),
                                                w->p_wk, w->p_wq, w->p_wc, w->p_cw, ple_state_);
            if (keep) HIPCHECK(hipMemcpyAsync(pslot_[t], ple_state_, (size_t)hc::HD * ple::ST * 4, hipMemcpyDeviceToDevice, st_));
        }
        mark("ple");
    }
    hc_mix_b(B, M, n_mix, mix_i, pending, w->ad_c, w->ad_s, w->a_up, w->a_gam);
    if (tap_idx >= 0 && df_taps_dev_) {
        pack_tap_f16<<<M, 256, 0, st_>>>(B.mixed, df_taps_dev_, tap_idx);
        if (tap_idx == 4)
            HIPCHECK(hipMemcpyAsync(df_taps_pin_, df_taps_dev_, (size_t)M * 5 * hc::NE * 2, hipMemcpyDeviceToHost, st_));
    }
    mark("hc mix");
    if (w->gdn) {
        // per token: qkv = tmp, z = tmp + CONV, ab = tmp2 + 8192, core = tmp2, o = tmp2 + 4096
        if (!skip("qkvz")) gemv_m(w->qkvz, MX(0), hc::NE, TMP(0), TS, M);
        gdn_ab_m<<<dim3(2 * gdn::NV / 8, M), 256, 0, st_>>>(w->pa, MX(0), hc::NE, TMP2(0) + 8192, TS);
        mark("gdn in");
        if (keep) {
            gdn::Slots sl{};
            for (int t = 0; t < M; ++t) { sl.rec[t] = rslot_[gi * spec_m_ + t]; sl.conv[t] = cslot_[gi * spec_m_ + t]; }
            if (!skip("gdncore"))
                gdn::gdn_core_m<<<gdn::NV * 4, 256, 0, st_>>>(M, TMP(0), TS, TMP2(0) + 8192, w->conv_w, w->conv[parity0], w->rec,
                                                              sl, w->A_log, w->dt_bias, TMP2(0), TMP(0) + gdn::CONV, w->norm_w,
                                                              TMP2(0) + 4096, gdn_ssq_, gdn_cnt_);
        } else
        for (int t = 0; t < M; ++t) {
            const int par = parity0 ^ (t & 1);
            float *qkv = TMP(t), *z = TMP(t) + gdn::CONV, *ab = TMP2(t) + 8192, *core = TMP2(t), *o = TMP2(t) + 4096;
            const float* rin = w->rec;
            float* rout = w->rec;
            const float* cin = w->conv[par];
            float* cout = w->conv[par ^ 1];
            if (!skip("gdncore")) gdn::gdn_core<<<gdn::NV * 4, 256, 0, st_>>>(qkv, ab, ab + 32, w->conv_w, cin, cout, rin, rout, w->A_log,
                                                         w->dt_bias, core, z, w->norm_w, o, gdn_ssq_, gdn_cnt_);
        }
        mark("gdn core");
        if (!skip("gdnout")) gemv_m(w->out, TMP2(0) + 4096, TS, BLK(0), hc::NE, M);
        mark("gdn out");
    } else {
        // per token: q = tmp, k = tmp + 8192, v = k + 512, ix = v + 512; att = tmp2
        gemv_m(w->qkvi, MX(0), hc::NE, TMP(0), TS, M);
        mark("qsa in");
        if (!skip("qsaattn")) {   // all M tokens per launch; each reads the caches up to its own position only
            float *q = TMP(0), *k = q + 8192, *v = k + 512, *ix = v + 512;
            const int* pp = B.pos;
            const int ss = opt_.max_ctx / qsa::GS + 1;
            if (kvbits_active_ && w->qsa_idx >= 0) {
                const int ql = w->qsa_idx;
                const kvbits::CodecLayer kl = kb_->layer(ql);
                kvbits::kvbits_prep_all<true><<<dim3(qsa::NH + 2 * qsa::NKV + qsa::IH + 1, M), 256, 0, st_>>>(
                    q, k, v, ix, w->qp, w->qc, kb_->cc, ql, pp, qf_, qgate_, iq_, TS,
                    nullptr, nullptr, 0, nullptr, rope_delta_d_);
                mark("qsa prep");
                if (!skip("qsascore")) {
                    const int pblk = std::min(score_blocks, 512);
                    switch (M) {
                    case 1: qsa::index_scores_persist_m<1><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 2: qsa::index_scores_persist_m<2><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 3: qsa::index_scores_persist_m<3><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 4: qsa::index_scores_persist_m<4><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 5: qsa::index_scores_persist_m<5><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 6: qsa::index_scores_persist_m<6><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 7: qsa::index_scores_persist_m<7><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    default: qsa::index_scores_persist_m<8><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    }
                }
                mark("qsa score");
                if (!skip("qsatopk")) qsa::launch_select_topk2(opt_.max_ctx / qsa::GS, M, score_, pp, selg_, nsel_, ss, st_);
                mark("qsa topk");
                kvbits::kvbits_encode_layer_accum<<<dim3(kvbits::R_LAYER / 8, M), 256, 0, st_>>>(
                    kb_->cc, ql, kb_->W_enc + (size_t)ql * kvbits::R_LAYER * kvbits::KV_DIM_LAYER,
                    kb_->mu_K + (size_t)ql * kvbits::NKV * kvbits::HD,
                    kb_->mu_V + (size_t)ql * kvbits::NKV * kvbits::HD, pp, kb_->z_raw, 0);
                kvbits::kvbits_project_q<<<dim3(qsa::NH, kvbits::R_LAYER / 256, M), 256, 0, st_>>>(
                    qf_, kl, kb_->q_z, kb_->q_bias);
                kvbits::kvbits_qsa_attn_partial<<<dim3(qsa::NH / 4, KVBitsState::S_DEC, M), 192, 0, st_>>>(
                    qf_, kb_->q_z, kb_->q_bias, kl, kb_->cc, selg_, nsel_, pp,
                    kb_->pm, kb_->pl_tot, kb_->pl_comp, kb_->pacc_z, kb_->pacc_v);
                kvbits::kvbits_combine_splits<<<dim3(qsa::NH, kvbits::R_LAYER / 256, M), 256, 0, st_>>>(
                    kb_->pm, kb_->pl_tot, kb_->pl_comp, kb_->pacc_z, kb_->pacc_v, KVBitsState::S_DEC,
                    kb_->l_tot, kb_->l_comp, kb_->acc_z, kb_->acc_v);
                kvbits::kvbits_decode_v<<<dim3(qsa::NH, qsa::HD / 8, M), 256, 0, st_>>>(
                    kb_->acc_z, kb_->acc_v, kb_->l_tot, kb_->l_comp, qgate_, kl, TMP2(0), TS);
            } else {
                qsa::prep_all<<<dim3(qsa::NH + 2 * qsa::NKV + qsa::IH + 1, M), 256, 0, st_>>>(q, k, v, ix, w->qp, w->qc, pp, qf_, qgate_, iq_, TS, nullptr, rope_delta_d_);
                mark("qsa prep");
                if (!skip("qsascore")) {
                    const int pblk = std::min(score_blocks, 512);
                    switch (M) {
                    case 1: qsa::index_scores_persist_m<1><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 2: qsa::index_scores_persist_m<2><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 3: qsa::index_scores_persist_m<3><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 4: qsa::index_scores_persist_m<4><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 5: qsa::index_scores_persist_m<5><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 6: qsa::index_scores_persist_m<6><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    case 7: qsa::index_scores_persist_m<7><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    default: qsa::index_scores_persist_m<8><<<pblk, 256, 0, st_>>>(iq_, w->qc.Ik, pp, score_, ss); break;
                    }
                }
                mark("qsa score");
                if (!skip("qsatopk")) qsa::launch_select_topk2(opt_.max_ctx / qsa::GS, M, score_, pp, selg_, nsel_, ss, st_);
                if (kv_stream_) qsa::cache_fetch<<<dim3(qsa::BUDGET_G, M), 256, 0, st_>>>(w->qc, selg_, nsel_);
                mark("qsa topk");
                if (kv8_) qsa::attn_partial<true><<<dim3(qsa::NKV, 16, M), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pp, pm_, pl_, pacc_);
                else qsa::attn_partial<<<dim3(qsa::NKV, 16, M), 256, 0, st_>>>(qf_, w->qc, selg_, nsel_, pp, pm_, pl_, pacc_);
                qsa::attn_combine<<<dim3(qsa::NH, M), 256, 0, st_>>>(pm_, pl_, pacc_, 16, qgate_, TMP2(0), TS);
            }
        }
        mark("qsa attn");
        gemv_m(w->o, TMP2(0), TS, BLK(0), hc::NE, M);
        mark("qsa out");
    }
    pending = true;
    hc_mix_b(B, M, n_mix, mix_i, pending, w->md_c, w->md_s, w->m_up, w->m_gam);
    mark("hc mix");
    if (getenv("SCORIA_FAKE_IDS")) fake_ids<<<1, 64, 0, st_>>>(B.ids, M, atoi(getenv("SCORIA_FAKE_IDS")));
    else if (!skip("route")) moe2::route<<<dim3(33, M), 256, 0, st_>>>((const __hip_bfloat16*)w->router, (const __hip_bfloat16*)w->sgate, MX(0),
                                              B.rlogits, route_cnt_, B.ids, B.w, B.sgate);
    mark("route");
    if (moe_per_token_) {
        for (int t = 0; t < M; ++t) {
            int* ids = B.ids + 8 * t;
            float *wt = B.w + 8 * t, *sg = B.sgate + t, *sgu = TMP(t);
            __half* eh = B.eh + (size_t)t * 8 * moe::F;
            moe2::gu_fmt(w->gf, w->uf, [&](auto G, auto U) {
                moe2::gateup<moe2::GU_RPW, decltype(U)::value, decltype(G)::value><<<moe2::GU_BLOCKS + moe2::SH_BLOCKS, 128, 0, st_>>>(
                    w->ew_g, w->ew_u, ids, MX(t), eh, w->sh_gu.codes, w->sh_gu.scales, sgu);
            });
            moe2::dn_fmt(w->df, [&](auto D) {
                moe2::down<1, 8, decltype(D)::value><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, ids, wt, eh, w->sh_d.codes,
                                                                              w->sh_d.scales, sgu, sg, BLK(t));
            });
        }
    } else {

#define GUR(MM) ((MM) >= 3 ? 2 : 1)
// IQ5 gate/up: 2 rows per wave is 3.5x slower (moe2_cold: 213 vs 62 us/layer at M=3), so they keep 1
#define GURF(MM, G, U) (moe2::uses_iq5<G, U> ? 1 : GUR(MM))
// and 2 waves per block from M = 3 (58.5 vs 62.2 us/layer at M = 3, 80.3 vs 85.9 at M = 4; Q5_K: no gain)
#define GUWF(MM, G, U) (moe2::uses_iq5<G, U> && (MM) >= 3 ? 2 : GUW(MM))
#ifndef GUW_SEL
#define GUW_SEL 4
#endif
#define GUW(MM) GUW_SEL   // waves per gateup_m block
#define DNY(MM) false   // token-parallel down (2D grid of moe2::down): measured slower than down_m
#define SPLIT(MM) false   // shared expert as its own launch: measured slower

#define SC_MOE(MM) \
        case MM: \
            if (SPLIT(MM)) moe2::shared_gateup_m<MM><<<moe2::SH_BLOCKS, 128, 0, st_>>>(MX(0), hc::NE, w->sh_gu.codes, \
                w->sh_gu.scales, TMP(0), TS); \
            if (!skip("moegu")) moe2::gu_fmt(w->gf, w->uf, [&](auto G, auto U) { \
                constexpr int R_ = GURF(MM, decltype(G)::value, decltype(U)::value); \
                constexpr int W_ = GUWF(MM, decltype(G)::value, decltype(U)::value); \
                moe2::gateup_m<MM, decltype(U)::value, R_, SPLIT(MM), W_, decltype(G)::value><<<8 * MM * (moe::F / (W_ * R_)) + (SPLIT(MM) ? 0 : moe2::GUM_SH_BLOCKS<W_>), 32 * W_, 0, st_>>>( \
                    w->ew_g, w->ew_u, B.ids, MX(0), hc::NE, B.eh, w->sh_gu.codes, w->sh_gu.scales, TMP(0), TS); }); \
            mark("moe gateup"); \
            if (!skip("moedn")) moe2::dn_fmt(w->df, [&](auto D) { \
                if (DNY(MM)) moe2::down<1, 8, decltype(D)::value><<<dim3(moe::H / 8, MM), 256, 0, st_>>>(w->ew_d, B.ids, \
                    B.w, B.eh, w->sh_d.codes, w->sh_d.scales, TMP(0), B.sgate, BLK(0), TS, hc::NE); \
                else moe2::down_m<MM, decltype(D)::value><<<moe::H / 8, 256, 0, st_>>>(w->ew_d, B.ids, B.w, B.eh, \
                    w->sh_d.codes, w->sh_d.scales, TMP(0), TS, B.sgate, BLK(0), hc::NE); }); \
            break;
        switch (M) { SC_MOE(1) SC_MOE(2) SC_MOE(3) SC_MOE(4) SC_MOE(5) SC_MOE(6) SC_MOE(7) SC_MOE(8) }
#undef SC_MOE
    }
    mark("moe");
    pending = true;
}

// The M-token main-model step (see layer_b), final mixer, head and argmax.
void Model::enqueue_batch(int M, int parity0, bool keep) {
    const int NB = hc_nb();
    Batch& B = b_;
    auto* A = static_cast<hc::Acc*>(B.acc);
    const int n_mix = 2 * n_layers_;
    int mix_i = 0;
    bool pending = false;
    auto acc_of = [&](int t, int m) { hc::Acc* a = A + 4 * t; return m == n_mix ? a + 2 : m == n_mix + 1 ? a : a + (m & 1); };
    pn_ = 0;
    mark("(start)");
    HIPCHECK(hipMemcpyAsync(B.pos, B.pos_pin, M * 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(B.emb, B.emb_pin, (size_t)M * hc::NE * 4, hipMemcpyHostToDevice, st_));
    if (has_ple_) HIPCHECK(hipMemcpyAsync(B.ple_dev, B.ple_pin, (size_t)M * hc::NE * 4, hipMemcpyHostToDevice, st_));
    for (int t = 0; t < M; ++t) bcast4<<<hc::HD / 256, 256, 0, st_>>>(B.emb + (size_t)t * hc::NE, B.res + (size_t)t * hc::HD);
    mark("io/embed");
    if (kvbits_active_)
        HIPCHECK(hipMemsetAsync(kb_->z_raw, 0, (size_t)M * kvbits::C * 4, st_));
    for (int l = 0; l < n_layers_; ++l) layer_b(L_[l], B, M, parity0, n_mix, mix_i, pending, keep, gdn_index_[l], df_tap_map_[l]);
    if (kvbits_active_)
        kvbits::kvbits_quant_pack_pos<<<M, 256, 0, st_>>>(kb_->z_raw, kb_->cc.codes, kb_->cc.alpha, B.pos);
    if (mix_i != n_mix) throw std::runtime_error("hc mix count");
    const Mat up = hcup("hyper_connection_mixer.input_mix_weight_up.weight");
    if (hc_old() || M > 1) {
        hc::down_partial(dim3(NB, M), 272, st_, fin_codes_, fin_scales_, B.res, gam_all_, acc_of(0, n_mix),
                                                        pending ? B.blk : nullptr, B.inject);
        hc::up_mix(dim3(M <= 3 ? 64 : M <= 7 ? 48 : 40, M), 256, st_, up.codes, up.scales, acc_of(0, n_mix), B.res, gam_all_, B.mixed, B.inject,
                                                 acc_of(0, n_mix + 1), NB);
    } else {
        hc::mix(dim3(NB + (M <= 3 ? 64 : M <= 7 ? 48 : 40), M), 272, st_, fin_codes_, fin_scales_, up.codes, up.scales, B.res,
            gam_all_, acc_of(0, n_mix), pending ? B.blk : nullptr, B.inject, B.mixed, B.inject, acc_of(0, n_mix + 1), NB);
    }
    mark("final hc");
    gemv_m_head(B.mixed, hc::NE, B.logits, vocab_, M);
    mark("lm_head");
    gemv::argmax_m<<<M, 1024, 0, st_>>>(B.logits, (size_t)vocab_, vocab_, B.argmax);
    HIPCHECK(hipMemcpyAsync(B.out_pin, B.argmax, M * 4, hipMemcpyDeviceToHost, st_));
    mark("argmax/out");
}

// MTP input: en = rmsnorm(e) * we, hn = rmsnorm(h over all 8192) * wh. grid M, block 1024.
__global__ void __launch_bounds__(1024) mtp_norm(const float* __restrict__ e, const float* __restrict__ h,
                                                 const float* __restrict__ we, const float* __restrict__ wh,
                                                 float* __restrict__ en, float* __restrict__ hn) {
    __shared__ float red[2][32];
    const int t = blockIdx.x;
    const float* et = e + (size_t)t * hc::NE;
    const float* ht = h + (size_t)t * hc::HD;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < hc::NE; i += 1024) se += et[i] * et[i];
    for (int i = threadIdx.x; i < hc::HD; i += 1024) sh += ht[i] * ht[i];
    for (int o = 16; o; o >>= 1) { se += __shfl_xor(se, o, 32); sh += __shfl_xor(sh, o, 32); }
    if ((threadIdx.x & 31) == 0) { red[0][threadIdx.x >> 5] = se; red[1][threadIdx.x >> 5] = sh; }
    __syncthreads();
    se = 0.f; sh = 0.f;
    for (int i = 0; i < 32; ++i) { se += red[0][i]; sh += red[1][i]; }
    const float re = rsqrtf(se / hc::NE + hc::EPS), rh = rsqrtf(sh / hc::HD + hc::EPS);
    for (int i = threadIdx.x; i < hc::NE; i += 1024) en[(size_t)t * hc::NE + i] = et[i] * re * we[i];
    for (int i = threadIdx.x; i < hc::HD; i += 1024) hn[(size_t)t * hc::HD + i] = ht[i] * rh * wh[i];
}
// MTP chunked prefill input norm: reads raw bf16 e (n * 2048) and fp32 h (n * 8192). grid n, block 1024.
__global__ void __launch_bounds__(1024) mtp_norm_pf(const uint16_t* __restrict__ e, const float* __restrict__ h,
                                                    const float* __restrict__ we, const float* __restrict__ wh,
                                                    float* __restrict__ en, float* __restrict__ hn) {
    __shared__ float red[2][32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const uint16_t* et = e + (size_t)t * hc::NE;
    const float* ht = h + (size_t)t * hc::HD;
    const float e0 = __uint_as_float((uint32_t)et[tid] << 16);
    const float e1 = __uint_as_float((uint32_t)et[tid + 1024] << 16);
    float se = e0 * e0 + e1 * e1;
    float sh = 0.f;
    for (int i = tid; i < hc::HD; i += 1024) { const float v = ht[i]; sh += v * v; }
    for (int o = 16; o; o >>= 1) { se += __shfl_xor(se, o, 32); sh += __shfl_xor(sh, o, 32); }
    if ((tid & 31) == 0) { red[0][tid >> 5] = se; red[1][tid >> 5] = sh; }
    __syncthreads();
    se = 0.f; sh = 0.f;
    for (int i = 0; i < 32; ++i) { se += red[0][i]; sh += red[1][i]; }
    const float re = rsqrtf(se / hc::NE + hc::EPS), rh = rsqrtf(sh / hc::HD + hc::EPS);
    en[(size_t)t * hc::NE + tid]        = e0 * re * we[tid];
    en[(size_t)t * hc::NE + tid + 1024] = e1 * re * we[tid + 1024];
    for (int i = tid; i < hc::HD; i += 1024) hn[(size_t)t * hc::HD + i] = ht[i] * rh * wh[i];
}
// res[t][s*2048 + i] = ye[t][i] + yh[t*4 + s][i]. grid M*HD/256, block 256.
__global__ void mtp_join(const float* __restrict__ ye, const float* __restrict__ yh, float* __restrict__ res) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, t = k / hc::HD, j = k % hc::HD;
    res[k] = ye[(size_t)t * hc::NE + j % hc::NE] + yh[k];
    (void)t;
}

// chained draft i: the embedding of the previous draft (draft-vocab index *am), its position, and the draft recorded
__global__ void __launch_bounds__(256) chain_prep(const uint16_t* __restrict__ E, const int* __restrict__ am,
                                                  const int* __restrict__ cpos, int i, float* __restrict__ emb,
                                                  int* __restrict__ pos, int* __restrict__ out) {
    const int a = *am;
    const uint16_t* e = E + (size_t)a * hc::NE;
    for (int j = threadIdx.x; j < hc::NE; j += 256) emb[j] = __uint_as_float((uint32_t)e[j] << 16);
    if (threadIdx.x == 0) { pos[0] = cpos[i]; out[i - 1] = a; }
}
__global__ void copy_int(const int* __restrict__ s, int* __restrict__ d) { *d = *s; }

void Model::mtp_chain(const int* tokens, int M, int pos0, int k, int* drafts) {
    if (!mtp_) throw std::runtime_error("mtp_chain: model loaded without MTP");
    bor_restore();
    if (M < 1 || M > MMAX || k < 1 || k > MMAX || pos0 + M + k > opt_.max_ctx) throw std::runtime_error("mtp_chain: bad window");
    stage_tokens((const uint16_t*)pack_.t("embed_tokens.weight").part("data").host, tokens, M, mb_.emb_pin);
    for (int t = 0; t < M; ++t) mb_.pos_pin[t] = pos0 + t;
    for (int i = 1; i < k; ++i) chain_pos_pin_[i] = pos0 + M - 1 + i;
    Batch& B = mb_;
    run_graph(mgraph_, 1000 + M * 16 + k, [&] {
        HIPCHECK(hipMemcpyAsync(chain_pos_, chain_pos_pin_, MMAX * 4, hipMemcpyHostToDevice, st_));
        HIPCHECK(hipMemcpyAsync(mtp_hin_, b_.res, (size_t)M * hc::HD * 4, hipMemcpyDeviceToDevice, st_));
        enqueue_mtp(M, false);
        for (int i = 1; i < k; ++i) {
            const int last = i == 1 ? M - 1 : 0;
            HIPCHECK(hipMemcpyAsync(mtp_hin_, B.res + (size_t)last * hc::HD, hc::HD * 4, hipMemcpyDeviceToDevice, st_));
            chain_prep<<<1, 256, 0, st_>>>(dvemb_, B.argmax + last, chain_pos_, i, B.emb, B.pos, chain_out_);
            enqueue_mtp(1, false, false);
        }
        copy_int<<<1, 1, 0, st_>>>(B.argmax + (k == 1 ? M - 1 : 0), chain_out_ + k - 1);
        HIPCHECK(hipMemcpyAsync(chain_out_pin_, chain_out_, k * 4, hipMemcpyDeviceToHost, st_));
    });
    HIPCHECK(hipStreamSynchronize(st_));
    mtp_last_ = k == 1 ? M - 1 : 0;
    for (int i = 0; i < k; ++i) drafts[i] = dvocab_[chain_out_pin_[i]];
}

void Model::enqueue_mtp(int M, bool topk, bool staged) {
    const int NB = hc_nb();
    Batch& B = mb_;
    auto* A = static_cast<hc::Acc*>(B.acc);
    const int n_mix = 2;
    int mix_i = 0;
    bool pending = false;
    auto acc_of = [&](int t, int m) { hc::Acc* a = A + 4 * t; return m == n_mix ? a + 2 : m == n_mix + 1 ? a : a + (m & 1); };
    if (staged) {
        HIPCHECK(hipMemcpyAsync(B.pos, B.pos_pin, M * 4, hipMemcpyHostToDevice, st_));
        HIPCHECK(hipMemcpyAsync(B.emb, B.emb_pin, (size_t)M * hc::NE * 4, hipMemcpyHostToDevice, st_));
    }
    mtp_norm<<<M, 1024, 0, st_>>>(B.emb, mtp_hin_, mtp_we_, mtp_wh_, mtp_en_, mtp_hn_);
    gemv_m(mtp_fe_, mtp_en_, hc::NE, mtp_ye_, hc::NE, M);
    for (int r = 0; r < 4 * M; r += MMAX)   // fc_hidden on every hc stream: 4M rows of 2048
        gemv_m(mtp_fh_, mtp_hn_ + (size_t)r * hc::NE, hc::NE, mtp_yh_ + (size_t)r * hc::NE, hc::NE, std::min((int)MMAX, 4 * M - r));
    mtp_join<<<M * hc::HD / 256, 256, 0, st_>>>(mtp_ye_, mtp_yh_, B.res);
    layer_b(mtp_, B, M, 0, n_mix, mix_i, pending, false, -1);
    if (hc_old() || M > 1) {
        hc::down_partial(dim3(NB, M), 272, st_, mtp_hc_codes_, mtp_hc_scales_, B.res, mtp_hc_gam_, acc_of(0, n_mix),
                                                        pending ? B.blk : nullptr, B.inject);
        hc::up_mix(dim3(M <= 3 ? 64 : M <= 7 ? 48 : 40, M), 256, st_, mtp_hc_up_.codes, mtp_hc_up_.scales, acc_of(0, n_mix), B.res, mtp_hc_gam_,
                                                 B.mixed, B.inject, acc_of(0, n_mix + 1), NB);
    } else {
        hc::mix(dim3(NB + (M <= 3 ? 64 : M <= 7 ? 48 : 40), M), 272, st_, mtp_hc_codes_, mtp_hc_scales_, mtp_hc_up_.codes,
            mtp_hc_up_.scales, B.res, mtp_hc_gam_, acc_of(0, n_mix), pending ? B.blk : nullptr, B.inject, B.mixed, B.inject,
            acc_of(0, n_mix + 1), NB);
    }
    if (head_q6_) gemv_m_q6(dhead_q6_, B.mixed, hc::NE, B.logits, dhead_q6_.N, M);
    else gemv_m(dhead_, B.mixed, hc::NE, B.logits, dhead_.N, M);
    gemv::argmax_m<<<M, 1024, 0, st_>>>(B.logits, (size_t)dhead_.N, dhead_.N, B.argmax);
    HIPCHECK(hipMemcpyAsync(B.out_pin, B.argmax, M * 4, hipMemcpyDeviceToHost, st_));
    if (topk) {   // the last pair's top 64 over the draft head
        using namespace sample;
        const float* x = B.logits + (size_t)(M - 1) * dhead_.N;
        topk_part<<<dim3(TK_PARTS, 1), 1024, 0, st_>>>(x, (size_t)dhead_.N, dhead_.N, mtk_pv_, mtk_pi_);
        topk_merge<<<1, 1024, 0, st_>>>(mtk_pv_, mtk_pi_, mtk_ov_, mtk_oi_);
        HIPCHECK(hipMemcpyAsync(mtk_hv_, mtk_ov_, TK * 4, hipMemcpyDeviceToHost, st_));
        HIPCHECK(hipMemcpyAsync(mtk_hi_, mtk_oi_, TK * 4, hipMemcpyDeviceToHost, st_));
    }
}

void Model::warmup() {
    join_commit();
    std::vector<int> t(MMAX, 11), out(MMAX);
    for (int par = 0; par < 2; ++par)
        for (int M = 1; M <= (int)MMAX; ++M) {
            reset();
            if (par) step(11, 0);
            step_batch(t.data(), M, par, out.data());
            if (mtp_) {
                mtp_draft(true, 0, t.data(), M, par + 1);
                mtp_draft(true, 0, t.data(), M, par + 1, true);
                for (int k = 1; k < spec_m_ && par == 0; ++k) mtp_chain(t.data(), M, 1, k, out.data());
            }
            if (M <= spec_m_ && M > 1) {
                step_verify(t.data(), M, par + M, out.data());
                commit(0);
            }
        }
    reset();
}

int Model::mtp_draft(bool from_main, int row0, const int* tokens, int M, int pos0, bool want_topk) {
    if (!mtp_) throw std::runtime_error("mtp_draft: model loaded without MTP");
    bor_restore();
    if (want_topk && !mtk_pv_) {
        using namespace sample;
        mtk_pv_ = dalloc<float>(TK_PARTS * TK);
        mtk_pi_ = dalloc<int>(TK_PARTS * TK);
        mtk_ov_ = dalloc<float>(TK);
        mtk_oi_ = dalloc<int>(TK);
        HIPCHECK(hipHostMalloc(&mtk_hv_, TK * 4));
        HIPCHECK(hipHostMalloc(&mtk_hi_, TK * 4));
        mtk_id_.resize(TK);
    }
    if (M < 1 || M > MMAX || pos0 + M > opt_.max_ctx) throw std::runtime_error("mtp_draft: bad window");
    const float* src = from_main ? b_.res + (size_t)row0 * hc::HD : mb_.res + (size_t)mtp_last_ * hc::HD;
    HIPCHECK(hipMemcpyAsync(mtp_hin_, src, (size_t)M * hc::HD * 4, hipMemcpyDeviceToDevice, st_));
    stage_tokens((const uint16_t*)pack_.t("embed_tokens.weight").part("data").host, tokens, M, mb_.emb_pin);
    for (int t = 0; t < M; ++t) mb_.pos_pin[t] = pos0 + t;
    run_graph(mgraph_, M + (want_topk ? 100 : 0), [&] { enqueue_mtp(M, want_topk); });
    HIPCHECK(hipStreamSynchronize(st_));
    mtp_last_ = M - 1;
    if (want_topk) for (int i = 0; i < sample::TK; ++i) mtk_id_[i] = dvocab_[mtk_hi_[i]];
    return dvocab_[mb_.out_pin[M - 1]];
}

const std::vector<float>& Model::logits() {
    join_commit();
    if (!logits_valid_) {
        HIPCHECK(hipMemcpy(logits_h_.data(), logits_d_, vocab_ * 4, hipMemcpyDeviceToHost));
        logits_valid_ = true;
    }
    return logits_h_;
}

// ---- Chunked prefill: WMMA dense GEMMs, grouped MoE WMMA, chunked WY/UT GDN, batched QSA ----
// A prefill call takes up to `cap` tokens (the macro batch U) and runs layer-major over them: every layer's
// attention / GDN / hyper-connection / router / shared-expert work runs on sub-chunks of up to `sub` tokens
// (S, working buffers sized S), while the routed experts run once over all U tokens (so each expert sees ~U/32
// tokens: 32 at U = 1024, 256 at U = 8192). Per-token state that must live across a layer's sub-chunks is U-wide:
// the residual streams (res), blk, inject, the fp16 MoE input, routing, eh and moe_y (in `ks` column slices).
struct Model::PrefillBuf {
    static constexpr int TS = 12288;   // max dense projection output width (qkvz = 12288)
    static constexpr size_t SCRATCH_FLOATS = 9ull * 1024 * 1024;  // 36 MB shared scratch (GDN fp16 28MB at S=1024, QSA scores)
    // The U-wide buffers (and the long-context KV staging buffer). Two sets may exist: `own` in the prefill's own
    // VRAM, and `big` carved out of the MTP layer's routed-expert weights (bor_), which the prefill never reads:
    // long prompts borrow that region (more tokens per call, KV staging), the experts are copied back before the
    // next MTP draft (bor_restore).
    struct UW {
        int cap = 0;     // U: tokens per prefill_chunk call
        int ks = 1;      // moe_y column slices (moe_y holds cap * 8 rows of moe::H / ks)
        float *res = nullptr, *blk = nullptr, *inject = nullptr;
        __half *mixed_h = nullptr, *moe_eh = nullptr, *moe_y = nullptr;
        uint16_t *emb = nullptr;   // aliases moe_y (only read before the first layer's MoE and by the MTP prefill)
        float *w = nullptr, *sgate = nullptr;
        int *ids = nullptr, *pos = nullptr, *pos3 = nullptr;
        int *sorted_tok = nullptr, *sorted_slot = nullptr, *n_tiles = nullptr;
        float *sorted_w = nullptr;
        pf::MoETile *tiles = nullptr;
        // KV streaming: VRAM copy of one QSA layer's whole K/V (rows [0, pos)), so long-context prefill attention
        // reads VRAM instead of mapped host RAM (null when it did not fit or SCORIA_PF_STAGE=0)
        void *stK = nullptr, *stV = nullptr, *stKs = nullptr, *stVs = nullptr;
    };
    UW own, big;
    bool has_big = false, big_on = false;   // big set exists / is active (chosen by prefill_max)
    bool stage_only = false;   // own set + the big set's KV staging buffer (short prompts past the GPU KV cache)
    // the active set (a copy of own or big)
    int cap = 512;   // U: tokens per prefill_chunk call
    int sub = 512;   // S: tokens per sub-chunk (<= cap)
    int ks = 1;
    float *res, *blk, *inject;
    __half *mixed_h, *moe_eh, *moe_y;
    uint16_t *emb;
    float *w, *sgate;
    int *ids, *pos;
    int *sorted_tok, *sorted_slot, *n_tiles;
    float *sorted_w;
    pf::MoETile *tiles;
    int *pos3 = nullptr;
    void *stK = nullptr, *stV = nullptr, *stKs = nullptr, *stVs = nullptr;
    void use(const UW& u) {
        cap = u.cap; ks = u.ks; res = u.res; blk = u.blk; inject = u.inject; mixed_h = u.mixed_h; moe_eh = u.moe_eh;
        moe_y = u.moe_y; emb = u.emb; w = u.w; sgate = u.sgate; ids = u.ids; pos = u.pos; pos3 = u.pos3;
        sorted_tok = u.sorted_tok; sorted_slot = u.sorted_slot; n_tiles = u.n_tiles; sorted_w = u.sorted_w;
        tiles = u.tiles; stK = u.stK; stV = u.stV; stKs = u.stKs; stVs = u.stVs;
    }
    // S-wide
    float *xn, *mixed, *tmp, *tmp2, *lo_raw, *lo;
    float *ple_dev, *ple_val;
    float *ab, *rlogits, *scratch;
    float *iq;
    int *selg, *nsel;
    float* kv_zraw = nullptr;
    int kv_zcap = 0;
    bool uses_rslot = false;
    size_t kv_score_floats = 0;
    kvbits::PFWorkspace kv_ws{};
    // host staging (max U-wide)
    uint16_t *emb_pin;
    float *ple_pin;
    int *pos_pin;
    int *pos3_pin = nullptr;
    uint16_t* pipe_d = nullptr;
    uint16_t* pipe_h[2] = {nullptr, nullptr};
    int pipe_seq = 0;
    hipEvent_t ev_io = nullptr;
    bool io_pending = false;
    // long-context staging of rows [0, pos0) runs on cs for the next QSA layer while the GDN layers in between compute
    hipStream_t cs = nullptr;
    hipEvent_t ev_st_free = nullptr, ev_st_ready = nullptr;
};

int Model::prefill_max(int prompt_len, int from) {
    alloc_prefill();
    PrefillBuf* p = pf_;
    // long prompts (SCORIA_PF_BORROW_MIN tokens, default 4096; < 0: never) borrow the MTP experts' VRAM
    // (5060M pipeline: its calls stay at S tokens, so only when the KV staging is needed: past the GPU KV cache)
    const bool pipe = cuda_ && (prompt_len <= 0 || (from == 0 && prompt_len <= cuda_max_ctx_));
    const int bmin = getenv("SCORIA_PF_BORROW_MIN") ? atoi(getenv("SCORIA_PF_BORROW_MIN")) : 4096;
    const bool big_stages = p->has_big && p->big.stK && !p->own.stK;   // staging lives only in the borrowed set
    const bool past_cache = prompt_len > kv_cache_g_ * qsa::GS;
    p->big_on = p->has_big && bmin >= 0 && prompt_len - from >= bmin && (!pipe || (big_stages && past_cache));
    // shorter prompts past the GPU KV cache borrow only the staging buffer: the attention reads VRAM instead of
    // mapped host RAM (a 300-token turn at 20K context: 880 -> ~130 ms), and only the staged rows are copied back
    p->stage_only = !p->big_on && !pipe && big_stages && past_cache && bmin >= 0;
    p->use(p->big_on ? p->big : p->own);
    if (p->stage_only) { p->stK = p->big.stK; p->stV = p->big.stV; p->stKs = p->big.stKs; p->stVs = p->big.stVs; }
    // the 5060M two-stage pipeline (cold prompts up to cuda_max_ctx_) takes sub-chunk-sized calls
    if (pipe) return kvbits_active_ ? std::min(p->sub, KVBitsState::MAX_PF) : p->sub;
    return kvbits_active_ ? std::min(p->cap, KVBitsState::MAX_PF) : p->cap;
}

void Model::bor_restore_async() {
    if (!bor_dirty_) return;
    HIPCHECK(hipEventRecord(ev_bor_rel_, st_));
    HIPCHECK(hipStreamWaitEvent(cst_, ev_bor_rel_, 0));
    if (bor_full_) {
        HIPCHECK(hipMemcpyAsync(bor_, bor_host_, bor_used_, hipMemcpyHostToDevice, cst_));
    } else if (bor_hi_ > bor_lo_) {   // only the staging rows written: the K, V (and scale) buffers' row ranges
        const PrefillBuf* p = pf_;
        const size_t kv_row = (size_t)qsa::NKV * qsa::HD * (kv8_ ? 1 : 2), sc_row = (size_t)qsa::NKV * qsa::KVNG * 2;
        auto put = [&](const void* buf, size_t row) {
            if (!buf) return;
            const size_t off = (const uint8_t*)buf - bor_ + bor_lo_ * row, n = (size_t)(bor_hi_ - bor_lo_) * row;
            HIPCHECK(hipMemcpyAsync(bor_ + off, (const uint8_t*)bor_host_ + off, n, hipMemcpyHostToDevice, cst_));
        };
        put(p->big.stK, kv_row);
        put(p->big.stV, kv_row);
        if (kv8_) { put(p->big.stKs, sc_row); put(p->big.stVs, sc_row); }
    }
    HIPCHECK(hipEventRecord(ev_bor_done_, cst_));
    bor_restoring_ = true;
    bor_dirty_ = bor_full_ = false;
    bor_lo_ = bor_hi_ = 0;
}

void Model::bor_wait() const {
    if (!bor_restoring_) return;
    HIPCHECK(hipStreamWaitEvent(st_, ev_bor_done_, 0));
    bor_restoring_ = false;
}

void Model::bor_restore() {
    bor_restore_async();
    bor_wait();
}

void Model::bor_mark_stage(int r0, int r1) {
    if (!pf_ || !pf_->stage_only || r1 <= r0) return;
    if (!bor_dirty_ || bor_hi_ <= bor_lo_) { bor_lo_ = r0; bor_hi_ = r1; }
    else { bor_lo_ = std::min(bor_lo_, r0); bor_hi_ = std::max(bor_hi_, r1); }
    bor_dirty_ = true;
}

void Model::alloc_prefill() {
    if (pf_) return;
    if (const char* b = getenv("SCORIA_VRAM_BALLAST_MB"); b && atoi(b) > 0) {   // experiment: hold N MiB to mimic a bigger pack
        void* p = nullptr;
        HIPCHECK(hipMalloc(&p, (size_t)atoi(b) << 20));
        HIPCHECK(hipMemset(p, 0, (size_t)atoi(b) << 20));
    }
    size_t vfree = 0, vtot = 0;
    HIPCHECK(hipMemGetInfo(&vfree, &vtot));
    // device bytes per sub-chunk token (S-wide) and per macro-batch token (U-wide, moe_y in ks = 4 column slices).
    // Grouped MoE runs strictly after each layer's S-wide sub-chunk loop, so moe_eh + moe_y can overlay the
    // S-wide tmp/tmp2/scratch arena (76 MiB at S=512 -> Ub=4096 fits inside the 432 MiB borrowed region!).
    constexpr int KS = 4;
    auto align256 = [](size_t b) { return (b + 255) / 256 * 256; };
    const bool ks_forced = getenv("SCORIA_PF_KS") != nullptr;
    const int ks_env = ks_forced ? std::max(1, std::min(8, atoi(getenv("SCORIA_PF_KS")))) : KS;
    auto s_arena_bytes = [&](int S) {
        return align256((size_t)S * PrefillBuf::TS * 4) + align256((size_t)S * 8192 * 4) +
               align256(PrefillBuf::SCRATCH_FLOATS * 4);
    };
    const size_t s_tok = 4ull * (hc::HD + hc::NE + PrefillBuf::TS + 8192 + hc::NOP + hc::LR + 2 * hc::NE
                                 + 2 * gdn::NV + 256 + qsa::IH * qsa::ID + qsa::BUDGET_G + 1)
                         + (cuda_ ? 2ull * hc::HD : 0);
    auto u_core_bytes = [&](int U) {
        return align256((size_t)U * hc::HD * 4) + align256((size_t)U * hc::NE * 4);
    };
    auto u_aux_bytes = [&](int U) {
        const int max_tiles = (U * 8 + 63) / 64 + 256;
        return align256((size_t)U * 4 * 4) + align256((size_t)U * hc::NE * 2) +
               align256((size_t)U * 8 * 4) + align256((size_t)U * 4) +
               align256((size_t)U * 8 * 4) + align256((size_t)U * 4) +
               align256((size_t)U * 3 * 4) + align256((size_t)U * 8 * 4) +
               align256((size_t)U * 8 * 4) + align256((size_t)U * 8 * 4) +
               align256((size_t)max_tiles * sizeof(pf::MoETile)) + align256(4);
    };
    auto u_moe_bytes = [&](int U, int ks) {
        return align256((size_t)U * 8 * moe::F * 2) + align256((size_t)U * 8 * (moe::H / ks) * 2);
    };
    auto pick_ks = [&](int U, size_t arena_b, bool& overlay) {
        if (u_moe_bytes(U, ks_env) <= arena_b) { overlay = true; return ks_env; }
        if (!ks_forced && ks_env < 8 && u_moe_bytes(U, 8) <= arena_b) { overlay = true; return 8; }
        overlay = false; return ks_env;
    };
    auto u_bytes = [&](int U, int S) {
        bool ov = false;
        const int ks = pick_ks(U, s_arena_bytes(S), ov);
        return u_core_bytes(U) + u_aux_bytes(U) + (ov ? 0 : u_moe_bytes(U, ks));
    };
    // kept free: the server's prompt snapshot of the recurrent state (allocated on the first request, if not yet)
    // plus slack, at least 64 MiB. When KVBits is active, Snap stores its buffers in pinned host RAM (0 VRAM).
    size_t snap = 0;
    if (!kvbits_active_ && snaps_.empty())
        for (auto& [ptr, n] : state_bufs()) snap += n * 4;
    const size_t reserve = std::max<size_t>(64ull << 20, snap + (8ull << 20));
    constexpr size_t KVB_Z4096 = (size_t)KVBitsState::MAX_PF * kvbits::C * sizeof(float);
    const bool kv_slot_overlay = kvbits_active_ && rslot_arena_ != nullptr &&
                                 rslot_bytes_ >= KVB_Z4096 + s_arena_bytes(256);
    // long-context KV staging buffer: budgeted before growing U past S
    size_t stage_b = 0, kv_b = 0, sc_b = 0;
    const bool want_stage = kv_stream_ && !kvbits_active_ && !(getenv("SCORIA_PF_STAGE") && atoi(getenv("SCORIA_PF_STAGE")) == 0);
    if (want_stage) {
        const size_t rows = (size_t)opt_.max_ctx * qsa::NKV, eb = kv8_ ? 1 : 2;
        kv_b = align256(rows * qsa::HD * eb);
        sc_b = kv8_ ? align256(rows * qsa::KVNG * 2) : 0;
        stage_b = 2 * (kv_b + sc_b);
    }
    auto need = [&](int S, int U) {
        const size_t arena_b = s_arena_bytes(S);
        const size_t other_s = (s_tok - (size_t)(PrefillBuf::TS + 8192) * sizeof(float)) * S;
        const size_t arena_cost = kv_slot_overlay ? 0 : arena_b;
        const size_t z_cost = (kvbits_active_ && !kv_slot_overlay)
            ? align256((size_t)U * kvbits::C * sizeof(float))
            : 0;
        return reserve + other_s + arena_cost + z_cost + u_bytes(U, S);
    };
    int S = (vfree > (400ull << 20)) ? 1024 : 512;
    if (const char* e = getenv("SCORIA_PF_SUB"); e && atoi(e) >= 16) S = std::min(atoi(e), PMAX);
    if (kv_slot_overlay) S = std::min(S, 256);
    while (S > 64 && need(S, S) > vfree) S /= 2;
    if (need(S, S) > vfree)   // fail before allocating anything (no half-built PrefillBuf)
        throw std::runtime_error("not enough VRAM for the prefill buffers: " + std::to_string(vfree >> 20) +
                                 " MiB free, " + std::to_string(need(S, S) >> 20) + " MiB needed");
    // macro batch: the largest U = S * 2^k <= UMAX that fits with the KV staging buffer
    int umax = 8192;
    if (const char* e = getenv("SCORIA_PF_UB"); e && atoi(e) > 0) umax = atoi(e);
    if (kvbits_active_) umax = std::min(umax, KVBitsState::MAX_PF);
    int own_umax = umax;
    if (kv_slot_overlay && bor_) own_umax = S;
    int U = S;
    for (int u = S * 2; u <= own_umax; u *= 2) {
        if (need(S, u) + stage_b > vfree) break;
        U = u;
    }
    if (kvbits_active_ && !kv_slot_overlay) umax = std::min(umax, U);
    const size_t s_ar_b = s_arena_bytes(S);
    bool own_moe_ov = false;
    const int own_ks = pick_ks(U, s_ar_b, own_moe_ov);
    const bool own_stage = want_stage && need(S, U) + stage_b <= vfree;
    const size_t own_ar_b = (own_stage ? stage_b : 0) + u_core_bytes(U) + u_aux_bytes(U) + (own_moe_ov ? 0 : u_moe_bytes(U, own_ks));
    // borrowed set (MTP experts' VRAM): KV staging if the own memory has none, and a larger U if it fits
    int Ub = 0, big_ks = ks_env;
    bool big_stage = false, big_moe_ov = false, big_aux_in_own = false;
    if (bor_ && !(getenv("SCORIA_PF_BORROW") && atoi(getenv("SCORIA_PF_BORROW")) == 0)) {
        big_stage = want_stage && !own_stage && stage_b <= bor_bytes_;
        const size_t room = bor_bytes_ - (big_stage ? stage_b : 0);
        for (int u = S; u <= umax; u *= 2) {
            bool ov = false;
            const int ksu = pick_ks(u, s_ar_b, ov);
            const size_t core_b = u_core_bytes(u);
            const size_t aux_b = u_aux_bytes(u);
            const size_t moe_b = ov ? 0 : u_moe_bytes(u, ksu);
            if (core_b + aux_b + moe_b <= room) {
                Ub = u; big_ks = ksu; big_moe_ov = ov; big_aux_in_own = false;
            } else if (ov && core_b <= room && aux_b <= own_ar_b) {
                Ub = u; big_ks = ksu; big_moe_ov = true; big_aux_in_own = true;
            }
        }
        if (Ub <= U && !big_stage) Ub = 0;   // nothing gained over the own set
        if (big_stage && Ub == 0) big_stage = false;
    }
    const int cap_max = std::max(U, Ub);
    if (getenv("SCORIA_VERBOSE") || S < 512 || kvbits_active_)
        fprintf(stderr, "prefill buffers: %d tokens/call in %d-token sub-chunks (%.0f MiB; %.0f MiB VRAM free)%s%s%s\n", U,
                S, (need(S, U) - reserve) / 1048576.0, vfree / 1048576.0, own_stage ? ", KV staging" : "",
                own_moe_ov ? ", MoE overlaid" : "", kv_slot_overlay ? ", rslot overlay" : "");
    if (Ub && (getenv("SCORIA_VERBOSE") || S < 512 || kvbits_active_))
        fprintf(stderr, "prefill: long prompts borrow the MTP experts' %.0f MiB: %d tokens/call (ks=%d)%s%s%s\n",
                bor_bytes_ / 1048576.0, Ub, big_ks, big_stage ? " + KV staging" : "",
                big_moe_ov ? ", MoE overlaid" : "", big_aux_in_own ? ", aux in own" : "");
    auto* p = new PrefillBuf{};
    p->sub = S;
    uint8_t* s_arena = nullptr;
    if (kv_slot_overlay) {
        uint8_t* base = reinterpret_cast<uint8_t*>(rslot_arena_);
        if (KVB_Z4096 + s_ar_b > rslot_bytes_)
            throw std::runtime_error("prefill: rollback overlay overflow");
        p->uses_rslot = true;
        p->kv_zraw = reinterpret_cast<float*>(base);
        p->kv_zcap = KVBitsState::MAX_PF;
        s_arena = base + KVB_Z4096;
    } else {
        s_arena = dalloc<uint8_t>(s_ar_b);
        if (kvbits_active_) {
            p->kv_zraw = dalloc<float>((size_t)U * kvbits::C);
            p->kv_zcap = U;
        }
    }
    {
        size_t o = 0;
        p->tmp = reinterpret_cast<float*>(s_arena + o); o += align256((size_t)S * PrefillBuf::TS * 4);
        p->tmp2 = reinterpret_cast<float*>(s_arena + o); o += align256((size_t)S * 8192 * 4);
        p->scratch = reinterpret_cast<float*>(s_arena + o);
    }
    uint8_t* own_arena = dalloc<uint8_t>(own_ar_b);
    // one U-wide set from allocators (core/stage, aux, moe)
    auto make_set = [&](PrefillBuf::UW& u, int cap, int ks, bool stage, bool moe_ov,
                        const std::function<void*(size_t)>& get_core,
                        const std::function<void*(size_t)>& get_aux) {
        const int max_tiles = (cap * 8 + 63) / 64 + 256;
        u.cap = cap; u.ks = ks;
        if (stage) {   // first (largest pieces)
            u.stK = get_core(kv_b); u.stV = get_core(kv_b);
            if (sc_b) { u.stKs = get_core(sc_b); u.stVs = get_core(sc_b); }
        }
        u.res = (float*)get_core((size_t)cap * hc::HD * 4);
        u.blk = (float*)get_core((size_t)cap * hc::NE * 4);
        u.inject = (float*)get_aux((size_t)cap * 4 * 4);
        u.mixed_h = (__half*)get_aux((size_t)cap * hc::NE * 2);
        u.w = (float*)get_aux((size_t)cap * 8 * 4);
        u.sgate = (float*)get_aux((size_t)cap * 4);
        u.ids = (int*)get_aux((size_t)cap * 8 * 4);
        u.pos = (int*)get_aux((size_t)cap * 4);
        u.pos3 = (int*)get_aux((size_t)cap * 3 * 4);
        u.sorted_tok = (int*)get_aux((size_t)cap * 8 * 4);
        u.sorted_slot = (int*)get_aux((size_t)cap * 8 * 4);
        u.sorted_w = (float*)get_aux((size_t)cap * 8 * 4);
        u.tiles = (pf::MoETile*)get_aux((size_t)max_tiles * sizeof(pf::MoETile));
        u.n_tiles = (int*)get_aux(4);
        if (moe_ov) {
            const size_t eh_b = align256((size_t)cap * 8 * moe::F * 2);
            u.moe_eh = reinterpret_cast<__half*>(s_arena);
            u.moe_y = reinterpret_cast<__half*>(s_arena + eh_b);
        } else {
            u.moe_eh = (__half*)get_core((size_t)cap * 8 * moe::F * 2);
            u.moe_y = (__half*)get_core((size_t)cap * 8 * (moe::H / u.ks) * 2);
        }
        // Safe lifetime: emb is read only by bcast4_pf (before layer 0 MoE writes mixed_h) and by mtp_prefill_chunk (no MoE).
        u.emb = reinterpret_cast<uint16_t*>(u.mixed_h);
    };
    {
        size_t o_own = 0;
        auto get_own = [&](size_t b) {
            void* r = own_arena + o_own;
            o_own += align256(b);
            if (o_own > own_ar_b) throw std::runtime_error("prefill: own set overflows own_arena");
            return r;
        };
        make_set(p->own, U, own_ks, own_stage, own_moe_ov, get_own, get_own);
    }
    if (Ub) {
        size_t off = 0, o_aux = 0;
        auto get_bor = [&](size_t b) {
            void* r = bor_ + off;
            off += align256(b);
            if (off > bor_bytes_) throw std::runtime_error("prefill: borrowed set overflows the MTP expert region");
            return r;
        };
        auto get_own_aux = [&](size_t b) {
            void* r = own_arena + o_aux;
            o_aux += align256(b);
            if (o_aux > own_ar_b) throw std::runtime_error("prefill: borrowed aux overflows own_arena");
            return r;
        };
        make_set(p->big, Ub, big_ks, big_stage, big_moe_ov, get_bor,
                 big_aux_in_own ? std::function<void*(size_t)>(get_own_aux) : std::function<void*(size_t)>(get_bor));
        bor_used_ = off;
        if (!big_stage) {   // the own staging buffer serves both sets
            p->big.stK = p->own.stK; p->big.stV = p->own.stV; p->big.stKs = p->own.stKs; p->big.stVs = p->own.stVs;
        }
        // the experts' saved copy (pinned host RAM), filled from VRAM before the first borrow
        HIPCHECK(hipHostMalloc(&bor_host_, bor_used_));
        HIPCHECK(hipMemcpy(bor_host_, bor_, bor_used_, hipMemcpyDeviceToHost));
        p->has_big = true;
    }
    p->use(p->own);
    p->xn      = dalloc<float>((size_t)S * hc::HD);
    p->mixed   = dalloc<float>((size_t)S * hc::NE);
    p->lo_raw  = dalloc<float>((size_t)S * hc::NOP);
    p->lo      = dalloc<float>((size_t)S * hc::LR);
    p->ple_dev = dalloc<float>((size_t)S * hc::NE);
    p->ple_val = dalloc<float>((size_t)S * hc::NE);
    p->ab      = dalloc<float>((size_t)S * 2 * gdn::NV);
    p->rlogits = dalloc<float>((size_t)S * 256);
    p->iq      = dalloc<float>((size_t)S * qsa::IH * qsa::ID);
    p->selg    = dalloc<int>((size_t)S * qsa::BUDGET_G);
    p->nsel    = dalloc<int>(S);
    HIPCHECK(hipHostMalloc(&p->emb_pin, (size_t)cap_max * hc::NE * 2));
    HIPCHECK(hipHostMalloc(&p->ple_pin, (size_t)cap_max * hc::NE * 4));
    HIPCHECK(hipHostMalloc(&p->pos_pin, cap_max * 4));
    HIPCHECK(hipHostMalloc(&p->pos3_pin, (size_t)cap_max * 3 * 4));
    if (cuda_) {
        p->pipe_d = dalloc<uint16_t>((size_t)S * hc::HD);
        HIPCHECK(hipHostMalloc(&p->pipe_h[0], (size_t)S * hc::HD * 2));
        HIPCHECK(hipHostMalloc(&p->pipe_h[1], (size_t)S * hc::HD * 2));
    }
    HIPCHECK(hipEventCreateWithFlags(&p->ev_io, hipEventDisableTiming));
    HIPCHECK(hipEventCreateWithFlags(&p->ev_st_free, hipEventDisableTiming));
    HIPCHECK(hipEventCreateWithFlags(&p->ev_st_ready, hipEventDisableTiming));
    HIPCHECK(hipStreamCreateWithFlags(&p->cs, hipStreamNonBlocking));
    if (want_stage && !own_stage && !big_stage)
        fprintf(stderr, "prefill KV staging off: needs %.0f MiB, %.0f MiB VRAM free (long-context prefill reads "
                        "host RAM directly)\n", stage_b / 1048576.0, vfree / 1048576.0);
    if (kvbits_active_) {
        constexpr size_t SCR = PrefillBuf::SCRATCH_FLOATS * sizeof(float);
        const size_t chunk_b = align256((size_t)p->kv_zcap * kvbits::NKV * kvbits::HD * sizeof(__half));
        const size_t scalar_b = align256((size_t)S * kvbits::NH * sizeof(float));
        if (2 * chunk_b + 3 * scalar_b >= SCR)
            throw std::runtime_error("prefill: insufficient KVBits scratch");
        uint8_t* scratch = reinterpret_cast<uint8_t*>(p->scratch);
        size_t off = SCR;
        off -= chunk_b;  p->kv_ws.chunk_V = reinterpret_cast<__half*>(scratch + off);
        off -= chunk_b;  p->kv_ws.chunk_K = reinterpret_cast<__half*>(scratch + off);
        off -= scalar_b; p->kv_ws.l_comp  = reinterpret_cast<float*>(scratch + off);
        off -= scalar_b; p->kv_ws.l_tot   = reinterpret_cast<float*>(scratch + off);
        off -= scalar_b; p->kv_ws.q_bias  = reinterpret_cast<float*>(scratch + off);
        p->kv_score_floats = off / sizeof(float);
        p->kv_ws.z_raw = p->kv_zraw;
        p->kv_ws.z = reinterpret_cast<__half*>(p->tmp);
        p->kv_ws.acc_v = p->tmp2 + (size_t)S * kvbits::NH * kvbits::HD;
    }
    pf_ = p;
    if (kvbits_active_ || getenv("SCORIA_VERBOSE")) {
        size_t vf2 = 0, vt2 = 0;
        HIPCHECK(hipMemGetInfo(&vf2, &vt2));
        fprintf(stderr, "prefill ready: %.1f MiB VRAM free / %.1f MiB total (kv_zcap=%d, score_floats=%zu, rslot_ov=%d)\n",
                vf2 / 1048576.0, vt2 / 1048576.0, p->kv_zcap, p->kv_score_floats, (int)p->uses_rslot);
    }
}

void Model::gemm_pf(const Mat& m, const float* x, int xs, float* y, int ys, int M) {
    pf::gemm_i8g64<<<dim3((m.N + 63) / 64, (M + 127) / 128), 256, 0, st_>>>(
        m.codes, m.scales, x, xs, y, ys, M, m.N, m.K);
}

// Hyper-connection mix for M tokens at macro-batch rows r0..r0+M-1 (res / blk / inject rows; xn, lo, mixed rows 0..M-1)
void Model::hc_mix_pf(int M, bool& pending, const int8_t* dc, const __half* ds, const Mat& up, const float* g, int r0) {
    PrefillBuf* p = pf_;
    __half* xnh = reinterpret_cast<__half*>(p->xn);
    float* inj = p->inject + (size_t)r0 * 4;
    pf::hc_norm_combine_pf<<<dim3(hc::HC, M), 256, 0, st_>>>(
        p->res + (size_t)r0 * hc::HD, g, xnh, pending ? p->blk + (size_t)r0 * hc::NE : nullptr, inj);
    pf::hc_down_pf<<<dim3((hc::NO + 31) / 32, (M + 31) / 32), 128, 0, st_>>>(
        dc, ds, xnh, p->lo, inj, M, true);
    pf::hc_up_mix_pf<<<dim3(hc::NE / 64, (M + 127) / 128), 256, 0, st_>>>(
        up.codes, up.scales, p->lo, xnh, p->mixed, M);
    pending = false;
}

// KV streaming prefill: copy K/V rows [r0, r1) between a VRAM buffer (absolute rows) and the host store (SDMA)
static void kv_copy_rows(void* dK, void* dV, void* dKs, void* dVs, const void* sK, const void* sV, const void* sKs,
                         const void* sVs, bool kv8, int r0, int r1, hipMemcpyKind kind, hipStream_t st) {
    if (r1 <= r0) return;
    const size_t eb = kv8 ? 1 : 2, o = (size_t)r0 * qsa::NKV, rows = (size_t)(r1 - r0) * qsa::NKV;
    HIPCHECK(hipMemcpyAsync((char*)dK + o * qsa::HD * eb, (const char*)sK + o * qsa::HD * eb, rows * qsa::HD * eb, kind, st));
    HIPCHECK(hipMemcpyAsync((char*)dV + o * qsa::HD * eb, (const char*)sV + o * qsa::HD * eb, rows * qsa::HD * eb, kind, st));
    if (kv8) {
        HIPCHECK(hipMemcpyAsync((char*)dKs + o * qsa::KVNG * 2, (const char*)sKs + o * qsa::KVNG * 2, rows * qsa::KVNG * 2, kind, st));
        HIPCHECK(hipMemcpyAsync((char*)dVs + o * qsa::KVNG * 2, (const char*)sVs + o * qsa::KVNG * 2, rows * qsa::KVNG * 2, kind, st));
    }
}
// the cache c with its host-store pointers moved to the VRAM buffers (prep_all then writes the rows there)
static qsa::Cache kv_redirect(qsa::Cache c, void* K, void* V, void* Ks, void* Vs, bool kv8) {
    if (kv8) { c.H_K8 = (int8_t*)K; c.H_V8 = (int8_t*)V; c.H_Ks = (__half*)Ks; c.H_Vs = (__half*)Vs; }
    else { c.H_K = (__half*)K; c.H_V = (__half*)V; }
    return c;
}
// direct staged VRAM view (no hot-cache tag lookup or host fallback)
static qsa::Cache kv_direct(qsa::Cache c, void* K, void* V, void* Ks, void* Vs, bool kv8) {
    if (kv8) {
        c.K8 = (int8_t*)K; c.V8 = (int8_t*)V; c.Ks = (__half*)Ks; c.Vs = (__half*)Vs;
        c.H_K8 = nullptr; c.H_V8 = nullptr; c.H_Ks = nullptr; c.H_Vs = nullptr;
    } else {
        c.K = (__half*)K; c.V = (__half*)V;
        c.H_K = nullptr; c.H_V = nullptr;
    }
    return c;
}
// copy n_rows from compact local spill buffers (offset 0) to host store rows [dst_r0, dst_r0 + n_rows)
static void kv_spill_to_host(void* dK, void* dV, void* dKs, void* dVs, int dst_r0,
                             const void* sK, const void* sV, const void* sKs, const void* sVs,
                             int n_rows, bool kv8, hipStream_t st) {
    if (n_rows <= 0) return;
    const size_t eb = kv8 ? 1 : 2, o = (size_t)dst_r0 * qsa::NKV, rows = (size_t)n_rows * qsa::NKV;
    HIPCHECK(hipMemcpyAsync((char*)dK + o * qsa::HD * eb, sK, rows * qsa::HD * eb, hipMemcpyDeviceToHost, st));
    HIPCHECK(hipMemcpyAsync((char*)dV + o * qsa::HD * eb, sV, rows * qsa::HD * eb, hipMemcpyDeviceToHost, st));
    if (kv8) {
        HIPCHECK(hipMemcpyAsync((char*)dKs + o * qsa::KVNG * 2, sKs, rows * qsa::KVNG * 2, hipMemcpyDeviceToHost, st));
        HIPCHECK(hipMemcpyAsync((char*)dVs + o * qsa::KVNG * 2, sVs, rows * qsa::KVNG * 2, hipMemcpyDeviceToHost, st));
    }
}

int Model::prefill_chunk(const int* tokens, int n, int pos0, bool want_logits, int prompt_len) {
    join_commit();
    bor_wait();
    alloc_prefill();
    if (n < 1 || n > pf_->cap) throw std::runtime_error("prefill_chunk: n out of range");
    if (pos0 != (int)tokens_.size()) throw std::runtime_error("prefill_chunk: positions must be fed in order");
    if (pos0 + n > opt_.max_ctx) throw std::runtime_error("prefill_chunk: context full");
    PrefillBuf* p = pf_;
    if (p->uses_rslot && vM_ != 0)
        throw std::runtime_error("prefill: uncommitted verify window owns rollback arena");
    if (kvbits_active_ && (n > KVBitsState::MAX_PF || n > p->kv_zcap))
        throw std::runtime_error("KVBits prefill: macro batch too large");
    if (p->big_on) bor_dirty_ = bor_full_ = true;   // the MTP experts' VRAM is overwritten; bor_restore() before the next draft
    // staging only: rows [0, pos0 + n) at most (the prefix copy and the new rows)
    bor_mark_stage(0, pos0 + n);
    for (int t = 0; t < n; ++t) tokens_.push_back(tokens[t]);
    logits_valid_ = false;
    blogits_m_ = -1;

    // Wait only for previous chunk's H2D copies so CPU staging overlaps with GPU compute of previous chunk!
    if (p->io_pending) {
        HIPCHECK(hipEventSynchronize(p->ev_io));
        p->io_pending = false;
    }

    // Host staging: raw bf16 token embeddings (with optional 5060M vision overrides) + PLE n-gram rows
    const uint16_t* E = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host;
    const int n_vis = (int)(vis_embeds_.size() / hc::NE);
    const bool use_pos3 = (!vis_pos3_.empty() && (pos0 + n) * 3 <= (int)vis_pos3_.size());
    for (int t = 0; t < n; ++t) {
        if (tokens[t] == IMAGE_TOKEN_ID && vis_cursor_ < n_vis) {
            const float* src = vis_embeds_.data() + (size_t)(vis_cursor_++) * hc::NE;
            uint16_t* dst = p->emb_pin + (size_t)t * hc::NE;
            for (int i = 0; i < hc::NE; ++i) {
                uint32_t u; std::memcpy(&u, &src[i], 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                dst[i] = (uint16_t)(u >> 16);
            }
        } else {
            std::memcpy(p->emb_pin + (size_t)t * hc::NE, E + (size_t)tokens[t] * hc::NE, hc::NE * 2);
        }
        p->pos_pin[t] = pos0 + t;
        if (use_pos3) {
            p->pos3_pin[t * 3 + 0] = vis_pos3_[(pos0 + t) * 3 + 0];
            p->pos3_pin[t * 3 + 1] = vis_pos3_[(pos0 + t) * 3 + 1];
            p->pos3_pin[t * 3 + 2] = vis_pos3_[(pos0 + t) * 3 + 2];
        }
    }
    if (has_ple_) {
        std::vector<int> segs(n);
        int seg = 0;
        for (int j = pos0 - 1; j >= 0; --j)
            if (tokens_[j] == eos_) { seg = j + 1; break; }
        for (int t = 0; t < n; ++t) {
            segs[t] = seg;
            if (tokens_[pos0 + t] == eos_) seg = pos0 + t + 1;
        }
        if (n >= 64) {
            constexpr int NT = 8;
            std::thread th[NT];
            for (int w = 0; w < NT; ++w) {
                const int t0 = n * w / NT, t1 = n * (w + 1) / NT;
                th[w] = std::thread([&, t0, t1]() {
                    for (int t = t0; t < t1; ++t)
                        ple_embed_to(pos0 + t, p->ple_pin + (size_t)t * hc::NE, segs[t]);
                });
            }
            for (int w = 0; w < NT; ++w) th[w].join();
        } else {
            for (int t = 0; t < n; ++t) ple_embed_to(pos0 + t, p->ple_pin + (size_t)t * hc::NE, segs[t]);
        }
    }

    pn_ = 0;
    mark("(start)");
    const int S = p->sub;
    int last_ple = -1;
    if (has_ple_) for (int l = 0; l < n_layers_; ++l) if (L_[l]->ple) last_ple = l;
    HIPCHECK(hipMemcpyAsync(p->pos, p->pos_pin, n * 4, hipMemcpyHostToDevice, st_));
    if (use_pos3) HIPCHECK(hipMemcpyAsync(p->pos3, p->pos3_pin, (size_t)n * 3 * 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(p->emb, p->emb_pin, (size_t)n * hc::NE * 2, hipMemcpyHostToDevice, st_));
    if (has_ple_ && n <= S) HIPCHECK(hipMemcpyAsync(p->ple_dev, p->ple_pin, (size_t)n * hc::NE * 4, hipMemcpyHostToDevice, st_));
    if (n <= S || last_ple < 0) {
        HIPCHECK(hipEventRecord(p->ev_io, st_));
        p->io_pending = true;
    }
    pf::bcast4_pf<<<dim3(hc::HD / 256, n), 256, 0, st_>>>(p->emb, p->res);
    mark("pf io/embed");

    const int max_tiles = (n * 8 + 63) / 64 + 256;
    bool pending = false;

    // Engage 5060M 2-stage pipeline only for cold prefills that fit within cuda_max_ctx_.
    // Prefix-cache tail resumes (pos0 > 0 with !cuda_pipe_active_) and >cuda_max_ctx_ prompts run directly on XTX!
    const int eff_len = prompt_len > 0 ? prompt_len : (pos0 + n);
    if (pos0 == 0) cuda_pipe_active_ = (cuda_ != nullptr && eff_len <= cuda_max_ctx_);
    const bool use_cuda = cuda_ && cuda_pipe_active_ && (pos0 + n <= cuda_max_ctx_);
    if (use_cuda && n > S) throw std::runtime_error("prefill_chunk: 5060M pipeline calls take at most prefill_max() tokens");
    const int end_layer = use_cuda ? cuda_->split_layer() : n_layers_;
    constexpr int TS = PrefillBuf::TS;
    // Long context in streaming mode: tokens outside the GPU hot-group cache are read from mapped host RAM,
    // once per (query token, selected token): ~20 MiB over PCIe per prompt token at 100K+. When that is more
    // than the layer's whole K/V, the attention reads a VRAM copy instead: rows [0, pos0) copied once per call
    // (on p->cs, for the next QSA layer as soon as the previous one's attention is done, overlapping the GDN layers
    // in between), each sub-chunk's own rows written there by its prep_all (or staged after it).
    const int tot_end = pos0 + n;
    const bool stage_call = kv_stream_ && !kvbits_active_ && p->stK && tot_end > kv_cache_g_ * qsa::GS &&
                            (int64_t)n * std::min(tot_end, qsa::BUDGET_G * qsa::GS) > (int64_t)tot_end;
    if (kvbits_active_) {
        if (n > p->kv_zcap) throw std::runtime_error("KVBits prefill exceeds z_raw capacity");
        HIPCHECK(hipMemsetAsync(p->kv_ws.z_raw, 0, (size_t)n * kvbits::C * sizeof(float), st_));
    }
    auto next_qsa = [&](int l) { while (l < end_layer && L_[l]->gdn) ++l; return l; };
    auto stage_prefetch = [&](int lq) {   // rows [0, pos0) of QSA layer lq -> staging buffer, on p->cs
        if (!stage_call || pos0 == 0 || lq >= end_layer) return;
        LayerW* q = L_[lq];
        HIPCHECK(hipEventRecord(p->ev_st_free, st_));
        HIPCHECK(hipStreamWaitEvent(p->cs, p->ev_st_free, 0));
        kv_copy_rows(p->stK, p->stV, p->stKs, p->stVs, q->hK, q->hV, q->hKs, q->hVs, kv8_, 0, pos0,
                     hipMemcpyHostToDevice, p->cs);
        HIPCHECK(hipEventRecord(p->ev_st_ready, p->cs));
    };
    stage_prefetch(next_qsa(0));
    for (int l = 0; l < end_layer; ++l) {
        LayerW* w = L_[l];
        qsa::Cache aqc{};
        bool stage = false;
        auto stage_rows = [&](int r0, int r1) {
            kv_copy_rows(p->stK, p->stV, p->stKs, p->stVs, w->hK, w->hV, w->hKs, w->hVs, kv8_, r0, r1,
                         hipMemcpyHostToDevice, st_);
        };
        // streaming: prep_all writes the sub-chunk's K/V rows into the staging buffer (VRAM, absolute rows) instead
        // of byte-wise into mapped host RAM (1.15 ms -> 0.1 ms per 1024 tokens), then one SDMA copy per sub-chunk
        // takes them to the host store
        qsa::Cache pqc{};
        const bool spill = kv_stream_ && !kvbits_active_ && p->stK && !w->gdn;
        auto spill_rows = [&](int r0, int r1) {
            kv_copy_rows(w->hK, w->hV, w->hKs, w->hVs, p->stK, p->stV, p->stKs, p->stVs, kv8_, r0, r1,
                         hipMemcpyDeviceToHost, st_);
        };
        if (!w->gdn) {
            pqc = spill ? kv_redirect(w->qc, p->stK, p->stV, p->stKs, p->stVs, kv8_) : w->qc;
            aqc = w->qc;
            if (stage_call) {
                stage = true;
                aqc = kv_direct(aqc, p->stK, p->stV, p->stKs, p->stVs, kv8_);
            }
        }
        for (int s0 = 0; s0 < n; s0 += S) {
            const int m = std::min(S, n - s0);
            const int sp0 = pos0 + s0;   // first position of the sub-chunk
            float* res_s = p->res + (size_t)s0 * hc::HD;
            float* blk_s = p->blk + (size_t)s0 * hc::NE;
            bool pend_s = pending;   // the previous layer's MoE output is still to be added to these rows
            if (w->ple) {
                if (pend_s) {
                    pf::hc_combine_pf<<<dim3(hc::HD / 256, m), 256, 0, st_>>>(res_s, blk_s, p->inject + (size_t)s0 * 4);
                    pend_s = false;
                }
                if (n > S) {
                    HIPCHECK(hipMemcpyAsync(p->ple_dev, p->ple_pin + (size_t)s0 * hc::NE, (size_t)m * hc::NE * 4,
                                            hipMemcpyHostToDevice, st_));
                    if (l == last_ple && s0 + m >= n) {
                        HIPCHECK(hipEventRecord(p->ev_io, st_));
                        p->io_pending = true;
                    }
                }
                gemm_pf(w->pk, p->ple_dev, hc::NE, p->tmp, hc::HD, m);
                gemm_pf(w->pv, p->ple_dev, hc::NE, p->ple_val, hc::NE, m);
                pf::ple_mix_pf<<<ple::HC, 1024, 0, st_>>>(m, p->tmp, hc::HD, p->ple_val, hc::NE, res_s,
                                                          w->p_wk, w->p_wq, w->p_wc, w->p_cw, ple_state_);
                mark("pf ple");
            }
            hc_mix_pf(m, pend_s, w->ad_c, w->ad_s, w->a_up, w->a_gam, s0);
            if (dflash_ && df_tap_map_[l] >= 0) {
                const int plen = prompt_len > 0 ? prompt_len : (pos0 + n);
                const int keep_from = std::max(0, plen - 2048);
                const int r_lo = std::max(sp0, keep_from);
                const int r_hi = sp0 + m;
                if (r_hi > r_lo) {
                    const int cnt = r_hi - r_lo;
                    const int local0 = r_lo - sp0;
                    pack_rows_f16<<<cnt, 256, 0, st_>>>(p->mixed + (size_t)local0 * hc::NE, df_pf_dev_, cnt);
                    std::vector<uint16_t> tmp((size_t)cnt * hc::NE);
                    HIPCHECK(hipMemcpyAsync(tmp.data(), df_pf_dev_, tmp.size() * 2, hipMemcpyDeviceToHost, st_));
                    HIPCHECK(hipStreamSynchronize(st_));
                    const int tidx = df_tap_map_[l];
                    if (df_pf_count_ == 0) df_pf_pos0_ = keep_from;
                    for (int r = 0; r < cnt; ++r) {
                        const int dst_row = (r_lo + r) - keep_from;
                        std::memcpy(df_pf_taps_.data() + ((size_t)dst_row * 5 + tidx) * hc::NE,
                                    tmp.data() + (size_t)r * hc::NE, hc::NE * 2);
                    }
                    df_pf_count_ = std::max(df_pf_count_, r_hi - keep_from);
                }
            }
            mark("pf hc attn");

            if (w->gdn) {
                const int par_in = sp0 & 1;
                const int par_out = (sp0 + m) & 1;
                const int n_chunks = (m + pf::GDN_C - 1) / pf::GDN_C;
                gemm_pf(w->qkvz, p->mixed, hc::NE, p->tmp, TS, m);
                mark("pf gdn in");
                pf::gemm_bf16<<<dim3((2 * gdn::NV + 31) / 32, (m + 31) / 32), 128, 0, st_>>>(
                    w->pa, p->mixed, hc::NE, p->ab, 2 * gdn::NV, m, 2 * gdn::NV, hc::NE);
                mark("pf gdn ab");

                // Alias GDN scratch inside xn (32 KB / token) and scratch (36 MB): fp16 W/U/Ksc/P
                float* gq = p->xn;
                float* gk = gq + (size_t)m * gdn::KD;
                float* gv = gk + (size_t)m * gdn::KD;
                __half* gW = reinterpret_cast<__half*>(p->scratch);
                __half* gU = gW + (size_t)n_chunks * gdn::NV * pf::GDN_C * gdn::D;
                __half* gKsc = gU + (size_t)n_chunks * gdn::NV * pf::GDN_C * gdn::D;
                __half* gP = gKsc + (size_t)n_chunks * gdn::NV * pf::GDN_C * gdn::D;
                float* gG = reinterpret_cast<float*>(gP + (size_t)n_chunks * gdn::NV * pf::GDN_C * pf::GDN_C);
                float* gg = gG + (size_t)n_chunks * gdn::NV * pf::GDN_C;
                float* gb = gg + (size_t)m * gdn::NV;
                float* go = p->tmp2;
                float* gy = p->tmp2 + (size_t)m * gdn::VD;

                const int conv_dst = par_in ^ 1;
                pf::gdn_conv_pf<<<dim3(gdn::CONV / 256, m), 256, 0, st_>>>(
                    m, p->tmp, TS, w->conv_w, w->conv[par_in], w->conv[conv_dst], gq, gk, gv);
                if (conv_dst != par_out)
                    HIPCHECK(hipMemcpyAsync(w->conv[par_out], w->conv[conv_dst], gdn::CONV * 3 * 4, hipMemcpyDeviceToDevice, st_));
                mark("pf gdn conv");
                pf::gdn_l2_gate_pf<<<dim3(2 * gdn::NK + 1, m), 128, 0, st_>>>(
                    gq, gk, p->ab, 2 * gdn::NV, w->A_log, w->dt_bias, gg, gb);
                pf::gdn_chunk_prep_pf<<<dim3(gdn::NV, n_chunks), 128, 0, st_>>>(
                    m, gq, gk, gv, gg, gb, gP, gW, gU, gKsc, gG);
                mark("pf gdn prep");
                pf::gdn_chunk_state_pf<<<dim3(gdn::NV, 4), 128, 0, st_>>>(
                    m, n_chunks, gq, gP, gW, gU, gKsc, gG, w->rec, go);
                pf::gdn_norm_gate_pf<<<dim3(gdn::NV, m), 128, 0, st_>>>(
                    go, p->tmp + gdn::CONV, TS, w->norm_w, gy, gdn::VD);
                mark("pf gdn core");

                gemm_pf(w->out, gy, gdn::VD, blk_s, hc::NE, m);
                mark("pf gdn out");
            } else {
                int* pos_s = p->pos + s0;
                gemm_pf(w->qkvi, p->mixed, hc::NE, p->tmp, TS, m);
                mark("pf qsa in");

                float* q = p->tmp;
                float* k = q + 8192;
                float* v = k + 512;
                float* ix = v + 512;
                float* qf = p->xn;
                float* qgate = p->xn + (size_t)m * qsa::NH * qsa::HD;
                float* att = p->tmp2;

                const bool use_kvb = kvbits_active_ && w->qsa_idx >= 0;
                if (use_kvb) {
                    const int ql = w->qsa_idx;
                    const kvbits::CodecLayer kl = kb_->layer(ql);
                    const kvbits::PFWorkspace& ws = p->kv_ws;
                    kvbits::kvbits_prep_all<false><<<dim3(qsa::NH + 2 * qsa::NKV + qsa::IH, m), 256, 0, st_>>>(
                        q, k, v, ix, w->qp, w->qc, kb_->cc, ql, pos_s, qf, qgate, p->iq, TS,
                        ws.chunk_K, ws.chunk_V, pos0,
                        use_pos3 ? p->pos3 + (size_t)s0 * 3 : nullptr, rope_delta_d_);
                    qsa::prep_ik<<<((sp0 + m - 1) >> 2) - (sp0 >> 2) + 1, 256, 0, st_>>>(
                        ix, w->qp, w->qc, pos_s, m, TS, use_pos3 ? p->pos3 + (size_t)s0 * 3 : nullptr, rope_delta_d_);
                    qsa::prep_ik_tail<<<1, qsa::ID, 0, st_>>>(ix, w->qc, pos_s, m, TS);
                    mark("pf kvb prep");
                    kvbits::PFEncode enc{
                        kb_->W_enc + (size_t)ql * kvbits::R_LAYER * kvbits::KV_DIM_LAYER,
                        kl.mu_K, kl.mu_V, ws.chunk_K, ws.chunk_V, ws.z_raw, ql, s0, m
                    };
                    kvbits::kvbits_encode_layer_accum_pf<<<dim3(kvbits::R_LAYER / 64, (m + 63) / 64), 256, 0, st_>>>(enc);
                    mark("pf kvb encode");
                    const int max_ng = (sp0 + m) / qsa::GS;
                    const int ss = max_ng + 1;
                    if ((size_t)ss > p->kv_score_floats)
                        throw std::runtime_error("KVBits score workspace overflow");
                    const int sb = std::max(1, std::min(m, (int)(p->kv_score_floats / std::max(1, ss))));
                    for (int off = 0; off < m; off += sb) {
                        const int m_sub = std::min(sb, m - off);
                        if (max_ng > qsa::BUDGET_G) {
                            const int sblk = (max_ng + 7) / 8;
                            qsa::index_scores_multiq<4><<<dim3(sblk, (m_sub + 3) / 4), 256, 0, st_>>>(
                                p->iq + (size_t)off * qsa::IH * qsa::ID, w->qc.Ik, pos_s + off, p->scratch, m_sub, ss);
                        }
                        qsa::launch_select_topk2(max_ng, m_sub, p->scratch, pos_s + off,
                                                 p->selg + (size_t)off * qsa::BUDGET_G, p->nsel + off, ss, st_);
                    }
                    mark("pf kvb select");
                    // QKVI in tmp is now dead; ws.z aliases tmp.
                    kvbits::PFProject proj{qf, kl, ws.z, ws.q_bias, m};
                    kvbits::kvbits_project_q_pf<<<dim3(kvbits::R_LAYER / 64, (m * kvbits::QH + 63) / 64, kvbits::NKV), 256, 0, st_>>>(proj);
                    mark("pf kvb project");
                    kvbits::PFAttn ap{
                        qf, ws.z, ws.q_bias, kl, kb_->cc, p->selg, p->nsel, pos_s,
                        ws.chunk_K, ws.chunk_V, pos0, ws.l_tot, ws.l_comp, ws.acc_v
                    };
                    kvbits::kvbits_qsa_attn_pf<<<dim3(kvbits::NKV, m), 256, 0, st_>>>(ap);
                    mark("pf kvb attn");
                    kvbits::PFDecode dec{ws.z, ws.acc_v, ws.l_tot, ws.l_comp, qgate, kl, att, m, qsa::NH * qsa::HD};
                    kvbits::kvbits_decode_v_pf<<<dim3(kvbits::HD / 64, (m * kvbits::QH + 63) / 64, kvbits::NKV), 256, 0, st_>>>(dec);
                    mark("pf kvb decode");
                    // Commit exact ring only after the final sub-chunk of this QSA layer finishes attention.
                    if (s0 + m == n)
                        kvbits::kvbits_commit_exact<<<n, 256, 0, st_>>>(kb_->cc, ql, ws.chunk_K, ws.chunk_V, pos0, n);
                    gemm_pf(w->o, att, qsa::NH * qsa::HD, blk_s, hc::NE, m);
                    mark("pf kvb out");
                } else {
                qsa::prep_all<<<dim3(qsa::NH + 2 * qsa::NKV + qsa::IH, m), 256, 0, st_>>>(q, k, v, ix, w->qp, pqc, pos_s, qf, qgate, p->iq, TS,
                                                                                          use_pos3 ? p->pos3 + (size_t)s0 * 3 : nullptr, rope_delta_d_);
                qsa::prep_ik<<<((sp0 + m - 1) >> 2) - (sp0 >> 2) + 1, 256, 0, st_>>>(
                    ix, w->qp, w->qc, pos_s, m, TS, use_pos3 ? p->pos3 + (size_t)s0 * 3 : nullptr, rope_delta_d_);
                qsa::prep_ik_tail<<<1, qsa::ID, 0, st_>>>(ix, w->qc, pos_s, m, TS);
                if (dump_q_enabled_ && w->qsa_idx >= 0 && w->qsa_idx < 10) {
                    const int plen = prompt_len > 0 ? prompt_len : (pos0 + n);
                    const int keep_from = std::max(0, plen - dump_q_cap_);
                    const int r_lo = std::max(sp0, keep_from);
                    const int r_hi = sp0 + m;
                    if (r_hi > r_lo) {
                        const int cnt = r_hi - r_lo;
                        const size_t qd = (size_t)qsa::NH * qsa::HD;
                        std::vector<float> qtmp((size_t)cnt * qd);
                        HIPCHECK(hipMemcpyAsync(qtmp.data(), qf + (size_t)(r_lo - sp0) * qd, qtmp.size() * 4, hipMemcpyDeviceToHost, st_));
                        HIPCHECK(hipStreamSynchronize(st_));
                        dump_q_pos0_ = keep_from;
                        for (int r = 0; r < cnt; ++r) {
                            const int dr = (r_lo + r) - keep_from;
                            __half* dst = dump_q_buf_.data() + ((size_t)dr * 10 + w->qsa_idx) * qd;
                            for (size_t i = 0; i < qd; ++i) dst[i] = __float2half(qtmp[(size_t)r * qd + i]);
                        }
                        dump_q_n_ = std::max(dump_q_n_, r_hi - keep_from);
                    }
                }
                mark("pf qsa prep");
                if (spill) {   // the host store: for decode, and for this sub-chunk's cache fetch / unstaged attention
                    spill_rows(sp0, sp0 + m);
                    mark("pf qsa spill");
                }

                const int max_ng = (sp0 + m) / qsa::GS;
                const int ss = max_ng + 1;
                const int sb = std::max(1, std::min(m, (int)(PrefillBuf::SCRATCH_FLOATS / std::max(1, ss))));
                for (int off = 0; off < m; off += sb) {
                    const int m_sub = std::min(sb, m - off);
                    if (max_ng > qsa::BUDGET_G) {
                        const int sblk = (max_ng + 7) / 8;
                        qsa::index_scores_multiq<4><<<dim3(sblk, (m_sub + 3) / 4), 256, 0, st_>>>(
                            p->iq + (size_t)off * qsa::IH * qsa::ID, w->qc.Ik, pos_s + off, p->scratch, m_sub, ss);
                    }
                    qsa::launch_select_topk2(max_ng, m_sub, p->scratch, pos_s + off,
                                             p->selg + (size_t)off * qsa::BUDGET_G, p->nsel + off, ss, st_);
                }
                if (kv_stream_ && !stage) {
                    if (sp0 + m <= kv_cache_g_ * qsa::GS) {
                        qsa::cache_fetch_pf<<<std::min(m, 256), 256, 0, st_>>>(w->qc, p->selg, p->nsel, m);
                    } else {
                        // Context exceeds GPU hot-group cache: populate hot groups from evenly spaced tokens
                        // (avoiding 256-block direct-mapped slot thrashing while covering the chunk's working set).
                        const int n_samp = std::min(m, std::max(1, kv_cache_g_ / (qsa::BUDGET_G * 2)));
                        for (int s = 0; s < n_samp; ++s) {
                            const int idx = (n_samp == 1) ? (m - 1) : (s * (m - 1) / (n_samp - 1));
                            qsa::cache_fetch<<<dim3(qsa::BUDGET_G, 1), 256, 0, st_>>>(
                                w->qc, p->selg + (size_t)idx * qsa::BUDGET_G, p->nsel + idx);
                        }
                    }
                }
                mark("pf qsa select");

                if (!spill && stage) {
                    stage_rows(sp0, sp0 + m);
                    mark("pf qsa stage");
                }
                if (stage && s0 == 0 && pos0 > 0) {
                    HIPCHECK(hipStreamWaitEvent(st_, p->ev_st_ready, 0));   // rows [0, pos0) are in
                    mark("pf qsa stage wait");
                }
                if (stage && kv_stream_ && s0 + m >= n) {
                    // Seed GPU hot-group cache directly from staged VRAM for the final query (zero PCIe read!)
                    const qsa::Cache seed_c = kv_redirect(w->qc, p->stK, p->stV, p->stKs, p->stVs, kv8_);
                    qsa::cache_fetch<<<dim3(qsa::BUDGET_G, 1), 256, 0, st_>>>(
                        seed_c, p->selg + (size_t)(m - 1) * qsa::BUDGET_G, p->nsel + (m - 1));
                }
                if (stage) {
                    if (kv8_) pf::qsa_attn_pf<true, true><<<dim3(qsa::NKV, m), 128, 0, st_>>>(qf, aqc, p->selg, p->nsel, pos_s, qgate, att, qsa::NH * qsa::HD);
                    else pf::qsa_attn_pf<false, true><<<dim3(qsa::NKV, m), 128, 0, st_>>>(qf, aqc, p->selg, p->nsel, pos_s, qgate, att, qsa::NH * qsa::HD);
                } else {
                    if (kv8_) pf::qsa_attn_pf<true, false><<<dim3(qsa::NKV, m), 128, 0, st_>>>(qf, aqc, p->selg, p->nsel, pos_s, qgate, att, qsa::NH * qsa::HD);
                    else pf::qsa_attn_pf<false, false><<<dim3(qsa::NKV, m), 128, 0, st_>>>(qf, aqc, p->selg, p->nsel, pos_s, qgate, att, qsa::NH * qsa::HD);
                }
                mark("pf qsa attn");

                gemm_pf(w->o, att, qsa::NH * qsa::HD, blk_s, hc::NE, m);
                mark("pf qsa out");
                } // end !use_kvb
            }
            pend_s = true;

            hc_mix_pf(m, pend_s, w->md_c, w->md_s, w->m_up, w->m_gam, s0);
            mark("pf hc mlp");

            // Router (bf16 GEMM + top-8 + shared_expert_gate)
            pf::gemm_bf16<<<dim3(256 / 32, (m + 31) / 32), 128, 0, st_>>>(
                w->router, p->mixed, hc::NE, p->rlogits, 256, m, 256, hc::NE);
            pf::router_topk_pf<<<m, 32, 0, st_>>>(p->rlogits, 256, w->sgate, p->mixed, hc::NE, p->ids + (size_t)s0 * 8,
                                                  p->w + (size_t)s0 * 8, p->sgate + s0);
            // the routed experts' input for the whole call: fp16 (what the grouped GEMM rounds the f32 rows to)
            pf::f32_to_fp16_pf<<<(m * hc::NE + 255) / 256, 256, 0, st_>>>(
                p->mixed, reinterpret_cast<uint16_t*>(p->mixed_h + (size_t)s0 * hc::NE), m * hc::NE);
            mark("pf route+bucket");

            // Shared expert (WMMA GEMMs) -> blk rows (moe_reduce_pf adds the routed experts in place)
            gemm_pf(w->sh_gu, p->mixed, hc::NE, p->tmp, 2 * moe::F, m);
            pf::shexp_silu_pf<<<dim3(moe::F / 256, m), 256, 0, st_>>>(p->tmp, 2 * moe::F, p->tmp2, moe::F);
            gemm_pf(w->sh_d, p->tmp2, moe::F, blk_s, hc::NE, m);
            mark("pf shexp");
        }
        pending = true;
        if (!w->gdn && !kvbits_active_) stage_prefetch(next_qsa(l + 1));

        // Routed experts: one grouped WMMA GEMM over all n tokens (128-token tiles from ~64 tokens per expert)
        const bool t128 = n >= moe_t128_;
        if (t128)
            pf::bucket_experts_pf<128><<<1, 256, 0, st_>>>(n, p->ids, p->w, p->sorted_tok, p->sorted_slot, p->sorted_w, p->tiles, p->n_tiles);
        else
            pf::bucket_experts_pf<64><<<1, 256, 0, st_>>>(n, p->ids, p->w, p->sorted_tok, p->sorted_slot, p->sorted_w, p->tiles, p->n_tiles);
        mark("pf route+bucket");
        moe2::gu_fmt(w->gf, w->uf, [&](auto G, auto U) {
            if (t128)
                pf::moe_gateup_pf128<decltype(G)::value, decltype(U)::value><<<dim3(moe::F / 64, max_tiles), 256, 0, st_>>>(
                    w->ew_g, w->ew_u, reinterpret_cast<const _Float16*>(p->mixed_h), hc::NE, p->sorted_tok, p->tiles,
                    p->n_tiles, p->moe_eh);
            else
                pf::moe_gateup_pf<decltype(G)::value, decltype(U)::value, true><<<dim3(moe::F / 32, max_tiles), 256, 0, st_>>>(
                    w->ew_g, w->ew_u, p->mixed_h, hc::NE, p->sorted_tok, p->tiles, p->n_tiles, p->moe_eh);
        });
        mark("pf moe gateup");
        const int cw = moe::H / p->ks;
        for (int c0 = 0; c0 < moe::H; c0 += cw) {
            moe2::dn_fmt(w->df, [&](auto D) {
                if (t128)
                    pf::moe_down_pf128<decltype(D)::value><<<dim3(cw / 128, max_tiles), 256, 0, st_>>>(
                        w->ew_d, p->moe_eh, p->sorted_tok, p->sorted_slot, p->sorted_w, p->tiles, p->n_tiles, p->moe_y, c0, cw);
                else
                    pf::moe_down_pf<decltype(D)::value><<<dim3(cw / 128, max_tiles), 256, 0, st_>>>(
                        w->ew_d, p->moe_eh, p->sorted_tok, p->sorted_slot, p->sorted_w, p->tiles, p->n_tiles, p->moe_y, c0, cw);
            });
            pf::moe_reduce_pf<<<dim3(cw / 256, n), 256, 0, st_>>>(p->moe_y, p->blk, hc::NE, p->sgate, p->blk, c0, cw);
        }
        mark("pf moe down");
    }

    // Apply final pending residual combine for all n tokens (so pf_.res holds final h for MTP)
    if (kvbits_active_)
        kvbits::kvbits_quant_pack_pos<<<n, 256, 0, st_>>>(p->kv_ws.z_raw, kb_->cc.codes, kb_->cc.alpha, p->pos);
    if (pending) {
        pf::hc_combine_pf<<<dim3(hc::HD / 256, n), 256, 0, st_>>>(p->res, p->blk, p->inject);
        pending = false;
    }

    if (use_cuda) {
        // Stage 1 -> Stage 2 handoff: convert res[n, 8192] to fp16, copy to pinned host slot, submit async to 5060M
        const int slot = (p->pipe_seq++) & 1;
        const int nel = n * hc::HD;
        pf::f32_to_fp16_pf<<<(nel + 255) / 256, 256, 0, st_>>>(p->res, p->pipe_d, nel);
        cuda_->wait_slot_free(slot);
        HIPCHECK(hipMemcpyAsync(p->pipe_h[slot], p->pipe_d, (size_t)nel * 2, hipMemcpyDeviceToHost, st_));
        HIPCHECK(hipStreamSynchronize(st_));
        p->io_pending = false;
        cuda_->submit_chunk(slot, p->pipe_h[slot], n, pos0, use_pos3 ? p->pos3_pin : nullptr, rope_delta_);

        if (!want_logits) return -1;

        // Final chunk: drain 5060M, pull last token res + offloaded GDN/QSA states back to XTX
        std::vector<float> last_res(hc::HD);
        cuda_->finish_and_get_last_res(last_res.data());
        HIPCHECK(hipMemcpyAsync(b_.res, last_res.data(), hc::HD * 4, hipMemcpyHostToDevice, st_));
        HIPCHECK(hipMemcpyAsync(p->res + (size_t)(n - 1) * hc::HD, last_res.data(), hc::HD * 4, hipMemcpyHostToDevice, st_));

        const int total_pos = pos0 + n;
        std::vector<float> h_rec(gdn::NV * gdn::D * gdn::D), h_conv(gdn::CONV * 3), h_tail(qsa::GS * qsa::ID);
        std::vector<uint16_t> h_K, h_V, h_Ik;
        std::vector<int8_t> h_K8, h_V8;
        std::vector<__half> h_Ks, h_Vs;
        auto quant_kv_f16_to_i8 = [](const uint16_t* src, int rows, int8_t* dst, __half* sc) {
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < qsa::KVNG; ++g) {
                    float buf[qsa::KVG], am = 0.f;
                    for (int j = 0; j < qsa::KVG; ++j) {
                        __half hh; std::memcpy(&hh, src + (size_t)r * qsa::HD + g * qsa::KVG + j, 2);
                        buf[j] = __half2float(hh);
                        am = std::max(am, fabsf(buf[j]));
                    }
                    __half sh = __float2half(am > 0.f ? am / 127.f : 1.f);
                    float s = __half2float(sh);
                    sc[(size_t)r * qsa::KVNG + g] = sh;
                    for (int j = 0; j < qsa::KVG; ++j) {
                        int q = (int)std::lrintf(buf[j] / s);
                        dst[(size_t)r * qsa::HD + g * qsa::KVG + j] = (int8_t)std::max(-127, std::min(127, q));
                    }
                }
            }
        };
        for (int l = cuda_->split_layer(); l < n_layers_; ++l) {
            LayerW* w = L_[l];
            if (w->gdn) {
                cuda_->export_gdn_state(l, h_rec.data(), h_conv.data());
                HIPCHECK(hipMemcpyAsync(w->rec, h_rec.data(), h_rec.size() * 4, hipMemcpyHostToDevice, st_));
                HIPCHECK(hipMemcpyAsync(w->conv[total_pos & 1], h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice, st_));
            } else {
                h_K.resize((size_t)total_pos * qsa::NKV * qsa::HD);
                h_V.resize((size_t)total_pos * qsa::NKV * qsa::HD);
                h_Ik.resize((size_t)(total_pos / qsa::GS + 1) * qsa::ID);
                cuda_->export_qsa_cache(l, total_pos, h_K.data(), h_V.data(), h_Ik.data(), h_tail.data());
    if (kv_stream_) {
                    if (!kv8_) {
                        std::memcpy(w->qc.H_K, h_K.data(), h_K.size() * 2);
                        std::memcpy(w->qc.H_V, h_V.data(), h_V.size() * 2);
                    } else {
                        const int rows = total_pos * qsa::NKV;
                        quant_kv_f16_to_i8(h_K.data(), rows, w->qc.H_K8, w->qc.H_Ks);
                        quant_kv_f16_to_i8(h_V.data(), rows, w->qc.H_V8, w->qc.H_Vs);
                    }
                    HIPCHECK(hipMemsetAsync(w->qc.tag, -1, (size_t)kv_cache_g_ * 4, st_));
                } else if (!kv8_) {
                    HIPCHECK(hipMemcpyAsync(w->qc.K, h_K.data(), h_K.size() * 2, hipMemcpyHostToDevice, st_));
                    HIPCHECK(hipMemcpyAsync(w->qc.V, h_V.data(), h_V.size() * 2, hipMemcpyHostToDevice, st_));
                } else {
                    const int rows = total_pos * qsa::NKV;
                    h_K8.resize((size_t)rows * qsa::HD); h_V8.resize((size_t)rows * qsa::HD);
                    h_Ks.resize((size_t)rows * qsa::KVNG); h_Vs.resize((size_t)rows * qsa::KVNG);
                    quant_kv_f16_to_i8(h_K.data(), rows, h_K8.data(), h_Ks.data());
                    quant_kv_f16_to_i8(h_V.data(), rows, h_V8.data(), h_Vs.data());
                    HIPCHECK(hipMemcpyAsync(w->qc.K8, h_K8.data(), h_K8.size(), hipMemcpyHostToDevice, st_));
                    HIPCHECK(hipMemcpyAsync(w->qc.V8, h_V8.data(), h_V8.size(), hipMemcpyHostToDevice, st_));
                    HIPCHECK(hipMemcpyAsync(w->qc.Ks, h_Ks.data(), h_Ks.size() * 2, hipMemcpyHostToDevice, st_));
                    HIPCHECK(hipMemcpyAsync(w->qc.Vs, h_Vs.data(), h_Vs.size() * 2, hipMemcpyHostToDevice, st_));
                }
                if (total_pos >= qsa::GS)
                    HIPCHECK(hipMemcpyAsync(w->qc.Ik, h_Ik.data(), (size_t)(total_pos / qsa::GS) * qsa::ID * 2, hipMemcpyHostToDevice, st_));
                HIPCHECK(hipMemcpyAsync(w->qc.tail, h_tail.data(), h_tail.size() * 4, hipMemcpyHostToDevice, st_));
            }
        }
        cuda_pipe_active_ = false;
    } else {
        // Copy last token's res into b_.res[0] so Generator::generate() can draft from it
        HIPCHECK(hipMemcpyAsync(b_.res, p->res + (size_t)(n - 1) * hc::HD, hc::HD * 4, hipMemcpyDeviceToDevice, st_));
    }

    int argmax = -1;
    if (want_logits) {
        // Run final hc mixer + lm_head on ONLY the last token (n - 1)
        const Mat up = hcup("hyper_connection_mixer.input_mix_weight_up.weight");
        __half* xnh = reinterpret_cast<__half*>(p->xn);
        pf::hc_norm_combine_pf<<<dim3(hc::HC, 1), 256, 0, st_>>>(
            p->res + (size_t)(n - 1) * hc::HD, gam_all_, xnh, nullptr, nullptr);
        pf::hc_down_pf<<<dim3((hc::LR + 31) / 32, 1), 128, 0, st_>>>(
            fin_codes_, fin_scales_, xnh, p->lo, p->inject, 1, false);
        pf::hc_up_mix_pf<<<dim3(hc::NE / 64, 1), 256, 0, st_>>>(
            up.codes, up.scales, p->lo, xnh, p->mixed, 1);
        gemv_head(p->mixed, logits_d_);
        gemv::argmax<<<1, 1024, 0, st_>>>(logits_d_, vocab_, argmax_d_, nullptr);
        HIPCHECK(hipMemcpyAsync(out_pin_, argmax_d_, 4, hipMemcpyDeviceToHost, st_));
        mark("pf final+head");
        // In stage_only mode (or without MTP), bor_ is dead now and mtp_prefill_chunk uses p->own + p->tmp2!
        if (!mtp_ || p->stage_only) bor_restore_async();
    }
    if (want_logits || prof_) {
        HIPCHECK(hipStreamSynchronize(st_));
        p->io_pending = false;
    }
    if (prof_) {
        for (int i = 1; i < pn_; ++i) {
            float ms; HIPCHECK(hipEventElapsedTime(&ms, pev_[i - 1], pev_[i]));
            psum_[plab_[i]] += ms;
            pcnt_[plab_[i]] += 1;
        }
        ++psteps_;
    }
    if (want_logits) argmax = *out_pin_;
    return argmax;
}

int Model::mtp_prefill_from_pf(int row0, const int* tokens, int M, int pos0) {
    join_commit();
    if (!mtp_) throw std::runtime_error("mtp_prefill_from_pf: model loaded without MTP");
    if (!pf_) throw std::runtime_error("mtp_prefill_from_pf: no prefill buffer");
    if (M < 1 || M > MMAX || pos0 + M > opt_.max_ctx) throw std::runtime_error("mtp_prefill_from_pf: bad window");
    HIPCHECK(hipMemcpyAsync(mtp_hin_, pf_->res + (size_t)row0 * hc::HD, (size_t)M * hc::HD * 4, hipMemcpyDeviceToDevice, st_));
    bor_restore();   // after reading pf_->res (which may sit in the borrowed region)
    stage_tokens((const uint16_t*)pack_.t("embed_tokens.weight").part("data").host, tokens, M, mb_.emb_pin);
    for (int t = 0; t < M; ++t) mb_.pos_pin[t] = pos0 + t;
    run_graph(mgraph_, M, [&] { enqueue_mtp(M, false); });
    HIPCHECK(hipStreamSynchronize(st_));
    mtp_last_ = M - 1;
    return dvocab_[mb_.out_pin[M - 1]];
}

void Model::mtp_prefill_chunk(int row0, const int* tokens, int n, int pos0) {
    join_commit();
    if (!mtp_) throw std::runtime_error("mtp_prefill_chunk: model loaded without MTP");
    if (!pf_) throw std::runtime_error("mtp_prefill_chunk: no prefill buffer");
    if (n < 1 || row0 < 0 || row0 + n > pf_->cap || pos0 + n > opt_.max_ctx)
        throw std::runtime_error("mtp_prefill_chunk: bad window");
    PrefillBuf* p = pf_;
    if (p->uses_rslot && vM_ != 0)
        throw std::runtime_error("mtp_prefill_chunk: uncommitted verify window owns rollback arena");
    if (p->io_pending) {
        HIPCHECK(hipEventSynchronize(p->ev_io));
        p->io_pending = false;
    }
    const uint16_t* E = (const uint16_t*)pack_.t("embed_tokens.weight").part("data").host;
    for (int t = 0; t < n; ++t) {
        std::memcpy(p->emb_pin + (size_t)t * hc::NE, E + (size_t)tokens[t] * hc::NE, hc::NE * 2);
        p->pos_pin[t] = pos0 + t;
    }
    HIPCHECK(hipMemcpyAsync(p->pos, p->pos_pin, n * 4, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipMemcpyAsync(p->emb, p->emb_pin, (size_t)n * hc::NE * 2, hipMemcpyHostToDevice, st_));
    HIPCHECK(hipEventRecord(p->ev_io, st_));
    p->io_pending = true;

    // Per sub-chunk of up to S pairs (S-wide work buffers; res / emb / pos rows are macro-batch rows):
    // 1. MTP input projection: norm(emb), norm(res) -> fc_emb, fc_hidden -> join into p->res
    // 2. Attention hyper-connection mix -> K/V/Ik-only projection (skips 88.3% unused Q/gate/Iq rows!)
    //    -> compact spill in p->tmp2 -> prep_kv_only + prep_ik<0> + prep_ik_tail<0>.
    auto slice_mat_rows = [](const Mat& w, int first, int count) {
        return Mat{w.codes + (size_t)first * w.K, w.scales + (size_t)first * (w.K / 64), count, w.K};
    };
    const Mat mtp_kv = slice_mat_rows(mtp_->qkvi, 8192, 1024);
    const Mat mtp_ik = slice_mat_rows(mtp_->qkvi, 9728, 128);
    constexpr int KVS = 1152;
    auto align256 = [](size_t b) { return (b + 255) / 256 * 256; };
    for (int s0 = 0; s0 < n; s0 += p->sub) {
        const int m = std::min(p->sub, n - s0);
        const int sp0 = pos0 + s0;
        mtp_norm_pf<<<m, 1024, 0, st_>>>(p->emb + (size_t)s0 * hc::NE, p->res + (size_t)(row0 + s0) * hc::HD, mtp_we_,
                                         mtp_wh_, p->mixed, p->xn);
        float* blk_s = p->blk + (size_t)s0 * hc::NE;
        gemm_pf(mtp_fe_, p->mixed, hc::NE, blk_s, hc::NE, m);
        gemm_pf(mtp_fh_, p->xn, hc::NE, p->tmp2, hc::NE, 4 * m);
        mtp_join<<<(int)((size_t)m * hc::HD / 256), 256, 0, st_>>>(blk_s, p->tmp2, p->res + (size_t)s0 * hc::HD);

        bool pending = false;
        hc_mix_pf(m, pending, mtp_->ad_c, mtp_->ad_s, mtp_->a_up, mtp_->a_gam, s0);
        gemm_pf(mtp_kv, p->mixed, hc::NE, p->tmp, KVS, m);
        gemm_pf(mtp_ik, p->mixed, hc::NE, p->tmp + 1024, KVS, m);
        float* k = p->tmp;
        float* v = k + 512;
        float* ix = v + 512;
        const bool spill = kv_stream_;
        uint8_t* sp_base = reinterpret_cast<uint8_t*>(p->tmp2);
        const size_t sp_kv_b = align256((size_t)m * qsa::NKV * qsa::HD * (kv8_ ? 1 : 2));
        const size_t sp_sc_b = kv8_ ? align256((size_t)m * qsa::NKV * qsa::KVNG * 2) : 0;
        void* spK = sp_base;
        void* spV = sp_base + sp_kv_b;
        void* spKs = kv8_ ? (sp_base + 2 * sp_kv_b) : nullptr;
        void* spVs = kv8_ ? (sp_base + 2 * sp_kv_b + sp_sc_b) : nullptr;
        const qsa::Cache pqc = spill ? kv_redirect(mtp_->qc, spK, spV, spKs, spVs, kv8_) : mtp_->qc;
        qsa::prep_kv_only<<<dim3(2 * qsa::NKV, m), 256, 0, st_>>>(k, v, mtp_->qp, pqc, p->pos + s0, KVS, spill ? sp0 : -1);
        if (spill)
            kv_spill_to_host(mtp_->hK, mtp_->hV, mtp_->hKs, mtp_->hVs, sp0, spK, spV, spKs, spVs, m, kv8_, st_);
        qsa::prep_ik<0><<<((sp0 + m - 1) >> 2) - (sp0 >> 2) + 1, 256, 0, st_>>>(ix, mtp_->qp, mtp_->qc, p->pos + s0, m, KVS);
        qsa::prep_ik_tail<0><<<1, qsa::ID, 0, st_>>>(ix, mtp_->qc, p->pos + s0, m, KVS);
    }
    if (pos0 + n == (int)tokens_.size()) bor_restore_async();
}

}  // namespace scoria
