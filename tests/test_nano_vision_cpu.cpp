// Pure-CPU numerical test for libscoria_nano_vision_cpu.so and pure-CPU NVRTC compile check
// for libscoria_nano_vision_5060m.so (ZERO GPU runtime/driver calls!).
#include "nano_vision_preproc.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace scoria::nano_vis;

namespace {

void wu32(std::vector<uint8_t>& b, uint32_t v) { size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4); }
void wu64(std::vector<uint8_t>& b, uint64_t v) { size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8); }
void wf32(std::vector<uint8_t>& b, float v)    { size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4); }
void wstr(std::vector<uint8_t>& b, const std::string& s) { wu64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
void kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) { wstr(b, k); wu32(b, 8); wstr(b, v); }
void kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) { wstr(b, k); wu32(b, 4); wu32(b, v); }
void kv_f32(std::vector<uint8_t>& b, const std::string& k, float v)    { wstr(b, k); wu32(b, 6); wf32(b, v); }
void kv_bool(std::vector<uint8_t>& b, const std::string& k, bool v)    { wstr(b, k); wu32(b, 7); b.push_back(v ? 1 : 0); }
void kv_f32_arr(std::vector<uint8_t>& b, const std::string& k, const std::vector<float>& vals) {
    wstr(b, k); wu32(b, 9); wu32(b, 6); wu64(b, vals.size());
    for (float x : vals) wf32(b, x);
}

struct SynTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type; // 0 = F32, 30 = BF16
    std::vector<float> f32;
};

struct TinyModel {
    static constexpr int D = 64;
    static constexpr int H = 4;
    static constexpr int DH = 16;
    static constexpr int L = 2;
    static constexpr int FF = 96;
    static constexpr int P = 14;
    static constexpr int M = 2;
    static constexpr int W = 48;
    static constexpr float EPS = 1e-5f;
    static constexpr float THETA = 10000.0f;
    float mean[3] = {0.48f, 0.45f, 0.40f};
    float stdv[3] = {0.26f, 0.26f, 0.27f};

    std::vector<SynTensor> tensors;

    const SynTensor& find(const std::string& name) const {
        for (const auto& t : tensors) if (t.name == name) return t;
        std::fprintf(stderr, "missing synthetic tensor %s\n", name.c_str());
        std::exit(1);
    }

    void build(bool use_bf16) {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        auto add = [&](const std::string& name, std::vector<uint64_t> ne, bool weight_2d, float norm_val = 0.0f) {
            uint64_t n = 1;
            for (uint64_t d : ne) n *= d;
            SynTensor t;
            t.name = name;
            t.ne = std::move(ne);
            t.type = (use_bf16 && weight_2d) ? 30 : 0;
            t.f32.resize(static_cast<size_t>(n));
            if (norm_val != 0.0f) {
                for (auto& x : t.f32) x = norm_val + nd(rng) * 0.2f;
            } else {
                for (auto& x : t.f32) {
                    float v = nd(rng);
                    x = (t.type == 30) ? bf16_to_f32(f32_to_bf16(v)) : v;
                }
            }
            tensors.push_back(std::move(t));
        };
        add("v.patch_embd.weight", {P, P, 3, D}, true);
        add("v.pre_ln.weight", {D}, false, 1.0f);
        for (int l = 0; l < L; ++l) {
            std::string p = "v.blk." + std::to_string(l) + ".";
            add(p + "ln1.weight", {D}, false, 1.0f);
            add(p + "ln2.weight", {D}, false, 1.0f);
            add(p + "attn_q.weight", {D, D}, true);
            add(p + "attn_k.weight", {D, D}, true);
            add(p + "attn_v.weight", {D, D}, true);
            add(p + "attn_out.weight", {D, D}, true);
            add(p + "ffn_gate.weight", {D, FF}, true);
            add(p + "ffn_up.weight", {D, FF}, true);
            add(p + "ffn_down.weight", {FF, D}, true);
        }
        add("mm.input_norm.weight", {D}, false, 1.0f);
        add("mm.patch_merger.weight", {D * M * M, D}, true);
        add("mm.1.weight", {D, W}, true);
        add("mm.2.weight", {W, W}, true);
        add("v.token_embd.img_break", {W}, false);
    }

    void write_gguf(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        wu32(hdr, 3);
        wu64(hdr, tensors.size());
        wu64(hdr, 15);
        kv_str(hdr, "general.architecture", "clip");
        kv_str(hdr, "clip.projector_type", "pixtral");
        kv_u32(hdr, "clip.vision.embedding_length", D);
        kv_u32(hdr, "clip.vision.feed_forward_length", FF);
        kv_u32(hdr, "clip.vision.block_count", L);
        kv_u32(hdr, "clip.vision.attention.head_count", H);
        kv_u32(hdr, "clip.vision.patch_size", P);
        kv_u32(hdr, "clip.vision.spatial_merge_size", M);
        kv_u32(hdr, "clip.vision.projection_dim", W);
        kv_u32(hdr, "clip.vision.preproc_image_size", 1540);
        kv_str(hdr, "clip.vision.image_resize_algo", "bicubic_opencv");
        kv_f32(hdr, "clip.vision.attention.layer_norm_epsilon", EPS);
        kv_f32(hdr, "clip.rope.freq_base", THETA);
        kv_bool(hdr, "clip.use_silu", true);
        kv_f32_arr(hdr, "clip.vision.image_mean", {mean[0], mean[1], mean[2]});
        // Add image_std too (update n_kv to 16)
        uint64_t nkv = 16;
        std::memcpy(hdr.data() + 16, &nkv, 8);
        kv_f32_arr(hdr, "clip.vision.image_std", {stdv[0], stdv[1], stdv[2]});

        std::vector<uint8_t> data;
        for (const auto& t : tensors) {
            while (data.size() % 32 != 0) data.push_back(0);
            uint64_t off = data.size();
            wstr(hdr, t.name);
            wu32(hdr, static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) wu64(hdr, d);
            wu32(hdr, t.type);
            wu64(hdr, off);
            if (t.type == 0) {
                size_t o = data.size();
                data.resize(o + t.f32.size() * 4);
                std::memcpy(data.data() + o, t.f32.data(), t.f32.size() * 4);
            } else {
                size_t o = data.size();
                data.resize(o + t.f32.size() * 2);
                for (size_t i = 0; i < t.f32.size(); ++i) {
                    uint16_t b = f32_to_bf16(t.f32[i]);
                    std::memcpy(data.data() + o + i * 2, &b, 2);
                }
            }
        }
        while (hdr.size() % 32 != 0) hdr.push_back(0);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }

    static std::vector<float> mm(const std::vector<float>& A, const std::vector<float>& Wmat, int M_, int N_, int K_) {
        std::vector<float> Y(static_cast<size_t>(M_) * N_, 0.0f);
        for (int m = 0; m < M_; ++m) {
            for (int n = 0; n < N_; ++n) {
                double s = 0.0;
                for (int k = 0; k < K_; ++k) s += static_cast<double>(A[m * K_ + k]) * Wmat[n * K_ + k];
                Y[m * N_ + n] = static_cast<float>(s);
            }
        }
        return Y;
    }

    static std::vector<float> rms(const std::vector<float>& X, const std::vector<float>& w, int N_, int D_) {
        std::vector<float> Y(X.size());
        for (int m = 0; m < N_; ++m) {
            double sq = 0.0;
            for (int d = 0; d < D_; ++d) sq += X[m * D_ + d] * X[m * D_ + d];
            float inv = static_cast<float>(1.0 / std::sqrt(sq / D_ + EPS));
            for (int d = 0; d < D_; ++d) Y[m * D_ + d] = X[m * D_ + d] * inv * w[d];
        }
        return Y;
    }

    std::vector<float> ref_forward(const uint8_t* rgb, int img_w, int img_h, int& n_out) const {
        NanoHparams hp;
        hp.patch_size = P;
        hp.spatial_merge_size = M;
        hp.preproc_image_size = 1540;
        hp.image_resize_algo = "bicubic_opencv";
        ImageSize sz = pixtral_target_size(img_w, img_h, hp);
        int gw = sz.width / P, gh = sz.height / P, N = gw * gh;
        std::vector<float> chw(3 * sz.width * sz.height);
        resize_bicubic_opencv(rgb, img_w, img_h, sz.width, sz.height, chw.data(), mean, stdv);
        int kp = 3 * P * P;
        std::vector<float> patches(N * kp);
        extract_patches(chw.data(), gw, gh, P, kp, patches.data());
        std::vector<int32_t> ph, pw;
        build_pos_hw(gw, gh, ph, pw);

        auto x = mm(patches, find("v.patch_embd.weight").f32, N, D, kp);
        x = rms(x, find("v.pre_ln.weight").f32, N, D);
        for (int l = 0; l < L; ++l) {
            std::string p = "v.blk." + std::to_string(l) + ".";
            auto xn = rms(x, find(p + "ln1.weight").f32, N, D);
            auto q = mm(xn, find(p + "attn_q.weight").f32, N, D, D);
            auto k = mm(xn, find(p + "attn_k.weight").f32, N, D, D);
            auto v = mm(xn, find(p + "attn_v.weight").f32, N, D, D);
            // Pixtral 2D RoPE
            for (int m = 0; m < N; ++m) {
                for (int pp = 0; pp < DH / 4; ++pp) {
                    float fh = std::pow(THETA, -4.0f * pp / DH);
                    float fw = std::pow(THETA, -(4.0f * pp + 2.0f) / DH);
                    float ch = std::cos(ph[m] * fh), sh = std::sin(ph[m] * fh);
                    float cw = std::cos(pw[m] * fw), sw = std::sin(pw[m] * fw);
                    for (int h = 0; h < H; ++h) {
                        int i0 = m * D + h * DH + 2 * pp;
                        int j0 = m * D + h * DH + DH / 2 + 2 * pp;
                        float q0 = q[i0], q1 = q[i0 + 1], k0 = k[i0], k1 = k[i0 + 1];
                        q[i0] = q0 * ch - q1 * sh; q[i0 + 1] = q0 * sh + q1 * ch;
                        k[i0] = k0 * ch - k1 * sh; k[i0 + 1] = k0 * sh + k1 * ch;
                        q0 = q[j0]; q1 = q[j0 + 1]; k0 = k[j0]; k1 = k[j0 + 1];
                        q[j0] = q0 * cw - q1 * sw; q[j0 + 1] = q0 * sw + q1 * cw;
                        k[j0] = k0 * cw - k1 * sw; k[j0 + 1] = k0 * sw + k1 * cw;
                    }
                }
            }
            // Exact softmax attention
            std::vector<float> att(N * D, 0.0f);
            float scale = 1.0f / std::sqrt(static_cast<float>(DH));
            for (int h = 0; h < H; ++h) {
                for (int qi = 0; qi < N; ++qi) {
                    std::vector<float> sc(N);
                    float mx = -1e30f;
                    for (int kj = 0; kj < N; ++kj) {
                        float dot = 0.0f;
                        for (int d = 0; d < DH; ++d) dot += q[qi * D + h * DH + d] * k[kj * D + h * DH + d];
                        sc[kj] = dot * scale;
                        mx = std::max(mx, sc[kj]);
                    }
                    float sm = 0.0f;
                    for (int kj = 0; kj < N; ++kj) { sc[kj] = std::exp(sc[kj] - mx); sm += sc[kj]; }
                    for (int kj = 0; kj < N; ++kj) {
                        float wt = sc[kj] / sm;
                        for (int d = 0; d < DH; ++d) att[qi * D + h * DH + d] += wt * v[kj * D + h * DH + d];
                    }
                }
            }
            auto o = mm(att, find(p + "attn_out.weight").f32, N, D, D);
            for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];

            xn = rms(x, find(p + "ln2.weight").f32, N, D);
            auto g = mm(xn, find(p + "ffn_gate.weight").f32, N, FF, D);
            auto u = mm(xn, find(p + "ffn_up.weight").f32, N, FF, D);
            for (size_t i = 0; i < g.size(); ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            auto dn = mm(g, find(p + "ffn_down.weight").f32, N, D, FF);
            for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
        }
        auto xn = rms(x, find("mm.input_norm.weight").f32, N, D);
        int px = gw / M, py = gh / M, ntok = px * py;
        std::vector<float> unf(ntok * D * M * M);
        for (int oy = 0; oy < py; ++oy)
            for (int ox = 0; ox < px; ++ox)
                for (int c = 0; c < D; ++c)
                    for (int ky = 0; ky < M; ++ky)
                        for (int kx = 0; kx < M; ++kx)
                            unf[(oy * px + ox) * D * M * M + c * M * M + ky * M + kx] =
                                xn[((oy * M + ky) * gw + (ox * M + kx)) * D + c];
        auto m0 = mm(unf, find("mm.patch_merger.weight").f32, ntok, D, D * M * M);
        auto m1 = mm(m0, find("mm.1.weight").f32, ntok, W, D);
        for (auto& z : m1) z = 0.5f * z * (1.0f + std::tanh(0.7978845608028654f * (z + 0.044715f * z * z * z)));
        auto m2 = mm(m1, find("mm.2.weight").f32, ntok, W, W);

        const auto& ib = find("v.token_embd.img_break").f32;
        n_out = px * py + py - 1;
        std::vector<float> out(n_out * W);
        int dst = 0;
        for (int oy = 0; oy < py; ++oy) {
            std::memcpy(out.data() + dst * W, m2.data() + oy * px * W, px * W * 4);
            dst += px;
            if (oy + 1 < py) {
                std::memcpy(out.data() + dst * W, ib.data(), W * 4);
                dst += 1;
            }
        }
        return out;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path exe_dir = std::filesystem::canonical(argv[0]).parent_path();
    std::string cpu_lib = (exe_dir / "libscoria_nano_vision_cpu.so").string();
    void* h = dlopen(cpu_lib.c_str(), RTLD_NOW);
    if (!h) { std::fprintf(stderr, "dlopen %s failed: %s\n", cpu_lib.c_str(), dlerror()); return 1; }

    using InitFn = void* (*)(const char*, const char*, bool, int*);
    using EncFn  = const float* (*)(void*, int, int, const unsigned char*, int*);
    using FreeFn = void (*)(void*);
    using ErrFn  = const char* (*)();

    auto init = reinterpret_cast<InitFn>(dlsym(h, "nano_vision_init"));
    auto enc  = reinterpret_cast<EncFn>(dlsym(h, "nano_vision_encode"));
    auto fre  = reinterpret_cast<FreeFn>(dlsym(h, "nano_vision_free"));
    auto err  = reinterpret_cast<ErrFn>(dlsym(h, "nano_vision_error"));
    assert(init && enc && fre && err);

    std::vector<uint8_t> rgb(84 * 56 * 3);
    for (int y = 0; y < 56; ++y)
        for (int x = 0; x < 84; ++x) {
            size_t i = (y * 84 + x) * 3;
            rgb[i + 0] = static_cast<uint8_t>((x * 3 + y * 5) & 255);
            rgb[i + 1] = static_cast<uint8_t>((x * 7 + y * 2) & 255);
            rgb[i + 2] = static_cast<uint8_t>((x * 11 + y * 13) & 255);
        }

    for (bool bf16 : {true, false}) {
        TinyModel tm;
        tm.build(bf16);
        std::string gpath = "/tmp/test_nano_vis_cpu_" + std::string(bf16 ? "bf16" : "f32") + "_" + std::to_string(getpid()) + ".gguf";
        tm.write_gguf(gpath);

        // Verify gpu=true is cleanly rejected on CPU lib
        int wbad = 0;
        assert(init("", gpath.c_str(), true, &wbad) == nullptr);

        int width = 0;
        void* ctx = init("", gpath.c_str(), false, &width);
        if (!ctx) { std::fprintf(stderr, "init failed: %s\n", err()); return 1; }
        assert(width == TinyModel::W);

        int n_got = 0, n_ref = 0;
        const float* got = enc(ctx, 84, 56, rgb.data(), &n_got);
        if (!got) { std::fprintf(stderr, "encode failed: %s\n", err()); return 1; }
        auto ref = tm.ref_forward(rgb.data(), 84, 56, n_ref);
        assert(n_got == n_ref);

        double max_diff = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
        for (int i = 0; i < n_got * width; ++i) {
            double g = got[i], r = ref[i];
            max_diff = std::max(max_diff, std::fabs(g - r));
            dot += g * r;
            ng += g * g;
            nr += r * r;
        }
        double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
        std::printf("[PASS] synthetic %s forward: n_out=%d width=%d max_diff=%.6g cos_sim=%.8f\n",
                    bf16 ? "BF16" : "F32", n_got, width, max_diff, cos_sim);
        // Note: for F32 GGUF, CPU lib converts weights to BF16 once on load.
        assert(max_diff < 5e-3 && cos_sim > 0.9999);
        fre(ctx);
        std::remove(gpath.c_str());
    }

    // Pure-CPU NVRTC compilation check for libscoria_nano_vision_5060m.so (NO GPU touch!)
    std::filesystem::path cu_lib = exe_dir / "libscoria_nano_vision_5060m.so";
    if (std::filesystem::exists(cu_lib)) {
        void* hc = dlopen(cu_lib.c_str(), RTLD_NOW);
        if (!hc) { std::fprintf(stderr, "dlopen %s failed: %s\n", cu_lib.c_str(), dlerror()); return 1; }
        using CheckFn = int (*)(char*, int);
        auto check_nvrtc = reinterpret_cast<CheckFn>(dlsym(hc, "nano_vision_5060m_check_nvrtc"));
        assert(check_nvrtc != nullptr);
        char ebuf[4096] = {};
        int rc = check_nvrtc(ebuf, sizeof(ebuf));
        if (rc != 0) {
            std::fprintf(stderr, "FAIL nano_vision_5060m_check_nvrtc rc=%d: %s\n", rc, ebuf);
            return 1;
        }
        std::puts("[PASS] libscoria_nano_vision_5060m.so NVRTC compile-only check (pure CPU, no GPU touch)");
        dlclose(hc);
    } else {
        std::puts("[SKIP] libscoria_nano_vision_5060m.so not built");
    }

    dlclose(h);
    std::puts("ALL test_nano_vision_cpu tests PASSED");
    return 0;
}
