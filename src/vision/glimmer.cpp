// Glimmer ViT with Vulkan projections and windowed attention.
#include "../glimmer_vision_preproc.h"
#include "vulkan.h"
#include <memory>
#include <map>

namespace {
using namespace scoria::glimmer_vis;
using Vec = std::vector<float>;
using std::string;
constexpr int D = 1536, Head = 96, Heads = D / Head, Patch = 608;
thread_local string error;

void gelu(Vec &a) {
#pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++)
        a[i] *= 0.5f * (1 + erff(a[i] * 0.70710678f));
}

struct Encoder {
    GlimmerMmprojGguf file;
    VulkanVision gpu;
    std::map<string, Vec> small;
    std::map<string, bool> packed;
    Vec rows;
    int side, width;

    explicit Encoder(const char *path) {
        file.open(path);
        auto &hp = file.hparams;
        if (hp.n_embd != D || hp.n_head != Heads || hp.n_layer != 50 || hp.patch_size != 14 ||
            hp.spatial_merge_size != 2 || hp.sparse_factor <= 0 || hp.n_ff != 8960)
            throw std::runtime_error("Unsupported Glimmer geometry");
        auto count = file.require("v.position_embd.weight").ne.at(1);
        side = std::lround(std::sqrt(double(count)));
        if (side <= 0 || side * side != count)
            throw std::runtime_error("Bad Glimmer position grid");
        width = file.require("mm.2.weight").ne.at(1);
        if (width != 6656)
            throw std::runtime_error("Bad Glimmer output width");
    }
    const float *get(const string &name, size_t count) {
        auto &v = small[name];
        if (v.empty())
            v = file.dequant_f32(name);
        if (v.size() != count)
            throw std::runtime_error("Wrong tensor size: " + name);
        return v.data();
    }
    Vec norm(const Vec &x, const string &name) {
        auto w = get(name + ".weight", D), b = get(name + ".bias", D);
        Vec y(x.size());
#pragma omp parallel for
        for (size_t r = 0; r < x.size(); r += D) {
            float sum = 0, sq = 0;
#pragma omp simd reduction(+ : sum, sq)
            for (int j = 0; j < D; j++) {
                float a = x[r + j];
                sum += a;
                sq += a * a;
            }
            float mean = sum / D,
                  inv = 1 / std::sqrt(std::max(0.f, sq / D - mean * mean) + file.hparams.layer_norm_eps);
            for (int j = 0; j < D; j++)
                y[r + j] = (x[r + j] - mean) * inv * w[j] + b[j];
        }
        return y;
    }
    Vec project(const string &name, const Vec &x, int k, int n, const float *residual = nullptr) {
        auto &ready = packed[name];
        Vec w;
        if (!ready) {
            w = file.dequant_f32(name + ".weight");
            int cols = k == Patch ? 588 : k;
            if (w.size() != size_t(n) * cols)
                throw std::runtime_error("Wrong projection size: " + name);
            if (cols != k) {
                Vec padded(size_t(n) * k);
                for (int i = 0; i < n; i++)
                    std::copy_n(w.data() + i * cols, cols, padded.data() + i * k);
                w.swap(padded);
            }
        }
        const float *bias = file.tensors.count(name + ".bias") ? get(name + ".bias", n) : nullptr;
        int m = x.size() / k;
        Vec y(size_t(m) * n);
        gpu.linear(x.data(), w.data(), false, y.data(), m, n, k, bias, residual, &ready);
        ready = true;
        return y;
    }
    Vec attention(const string &name, const Vec &x, const GlimmerPerms &perm, const Vec &cs, const Vec &sn,
                  bool global) {
        auto q = project(name + "attn_q", x, D, D);
        auto k = project(name + "attn_k", x, D, D);
        auto v = project(name + "attn_v", x, D, D);
        int N = perm.n_tok;
        Vec out(x.size());
#pragma omp parallel for
        for (int i = 0; i < N * Heads; i++) {
            for (int j = 0; j < Head / 2; j++) {
                int t = (i / Heads) * 48 + j, off = i * Head + j * 2;
                for (auto a : {q.data(), k.data()}) {
                    float u = a[off], z = a[off + 1];
                    a[off] = u * cs[t] - z * sn[t];
                    a[off + 1] = u * sn[t] + z * cs[t];
                }
            }
        }
        int start = 0;
        for (int len : global ? std::vector<int>{N} : perm.sp_slens) {
            int off = start * D;
            if (gpu.attention(q.data() + off, k.data() + off, v.data() + off, out.data() + off, len, Heads,
                              Head)) {
                start += len;
                continue;
            }
#pragma omp parallel
            {
                Vec scores(len);
#pragma omp for
                for (int i = start * Heads; i < (start + len) * Heads; i++) {
                    int h = i % Heads;
                    float peak = -INFINITY;
                    for (int j = 0; j < len; j++) {
                        float dot = 0;
                        int off = (start + j) * D + h * Head;
#pragma omp simd reduction(+ : dot)
                        for (int c = 0; c < Head; c++)
                            dot += q[i * Head + c] * k[off + c];
                        scores[j] = dot * 0.1020620726f;
                        peak = std::max(peak, scores[j]);
                    }
                    float sum = 0;
                    float *dst = out.data() + i * Head;
                    for (int j = 0; j < len; j++) {
                        float a = expf(scores[j] - peak);
                        sum += a;
                        auto src = v.data() + (start + j) * D + h * Head;
#pragma omp simd
                        for (int c = 0; c < Head; c++)
                            dst[c] += a * src[c];
                    }
                    for (int c = 0; c < Head; c++)
                        dst[c] /= sum;
                }
            }
            start += len;
        }
        return out;
    }
    void encode(int w, int h, const unsigned char *rgb, int *count) {
        auto &hp = file.hparams;
        auto sz = muse_glimmer_grid_size(w, h, 28, hp.max_tokens);
        int gw = sz.width / 14, gh = sz.height / 14, N = gw * gh;
        auto perm = build_glimmer_perms(gw, gh, side, 2);
        Vec img(3 * sz.width * sz.height), patches(N * Patch), pos(N * D);
        lanczos3_resize_rgb(rgb, w, h, sz.width, sz.height, img.data(), hp.image_mean, hp.image_std);
        extract_patches_padded(img.data(), gw, gh, 14, Patch, patches.data());
        resize_pos_embd_glimmer(get("v.position_embd.weight", side * side * D), D, gw, gh, pos.data(), side);
        auto embed = project("v.patch_embd", patches, Patch, D);
        Vec x(N * D), cs(N * 48), sn(N * 48);
        for (int i = 0; i < N; i++) {
            int r = perm.sp_perm[i] * D;
            for (int j = 0; j < D; j++)
                x[i * D + j] = embed[r + j] + pos[r + j];
            for (int j = 0; j < 48; j++) {
                float t = (j < 24 ? perm.pos_w[i] : perm.pos_h[i]) * powf(hp.rope_theta, -(j % 24) / 24.f);
                cs[i * 48 + j] = cosf(t);
                sn[i * 48 + j] = sinf(t);
            }
        }
        x = norm(x, "v.pre_ln");
        for (int i = 0; i < hp.n_layer; i++) {
            string p = "v.blk." + std::to_string(i) + ".";
            auto att = attention(p, norm(x, p + "ln1"), perm, cs, sn,
                                 i + 1 == hp.n_layer || (i + 1) % hp.sparse_factor == 0);
            x = project(p + "attn_out", att, D, D, x.data());
            auto ff = project(p + "ffn_up", norm(x, p + "ln2"), D, hp.n_ff);
            gelu(ff);
            x = project(p + "ffn_down", ff, hp.n_ff, D, x.data());
        }
        x = norm(x, "v.post_ln");
        Vec shuffled(N * D);
        for (int i = 0; i < N; i++)
            for (int j = 0; j < D; j++)
                shuffled[(i / 4 * D + j) * 4 + i % 4] = x[perm.ds_in_sp[i] * D + j];
        auto a = project("mm.0", shuffled, D * 4, 4096);
        gelu(a);
        auto b = project("mm.1", a, 4096, 4096);
        gelu(b);
        rows = project("mm.2", b, 4096, width);
        *count = perm.n_out;
    }
};
} // namespace
extern "C" const char *glimmer_vision_error() {
    return error.c_str();
}
extern "C" void glimmer_vision_free(Encoder *e) {
    delete e;
}
extern "C" Encoder *glimmer_vision_init(const char *, const char *path, bool, int *width) {
    try {
        auto e = std::make_unique<Encoder>(path);
        *width = e->width;
        return e.release();
    } catch (const std::exception &ex) {
        error = ex.what();
        return nullptr;
    }
}
extern "C" const float *glimmer_vision_encode(Encoder *e, int w, int h, const unsigned char *rgb, int *n) {
    try {
        e->encode(w, h, rgb, n);
        return e->rows.data();
    } catch (const std::exception &ex) {
        error = ex.what();
        return nullptr;
    }
}
