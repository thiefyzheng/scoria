#pragma once
// Pure-CPU C++20 preprocessing and GGUF mmproj parser for Muse Glimmer 1.5 vision.
// Zero CUDA / HIP / llama.cpp dependencies so it can be unit-tested on CPU alone.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace scoria::glimmer_vis {

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline void dequant_q8_0_row(const uint8_t* src, int64_t n_elem, float* dst) {
    if (n_elem % 32 != 0) throw std::runtime_error("Q8_0 row length not divisible by 32");
    const int64_t n_blocks = n_elem / 32;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, 2);
        const float d = f16_to_f32(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            out[i] = static_cast<float>(qs[i]) * d;
        }
    }
}

struct GgufTensor {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = 0; // 0 = F32, 1 = F16, 8 = Q8_0
    uint64_t offset = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        return n;
    }

    int64_t row_bytes() const {
        const int64_t k = ne.empty() ? 0 : ne[0];
        if (type == 0) return k * 4;
        if (type == 1) return k * 2;
        if (type == 8) return (k / 32) * 34;
        throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(type) + " for " + name);
    }
};

struct GlimmerHparams {
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layer = 50;
    int n_head = 16;
    int patch_size = 14;
    int spatial_merge_size = 2;
    int projection_dim = 6656;
    int image_size = 896;
    int sparse_factor = 4;
    int max_tokens = 1024;
    float layer_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3]  = {0.5f, 0.5f, 0.5f};
    std::string arch;
    std::string projector_type;
};

class GlimmerMmprojGguf {
public:
    GlimmerHparams hparams;
    std::unordered_map<std::string, GgufTensor> tensors;

    GlimmerMmprojGguf() = default;
    ~GlimmerMmprojGguf() { close(); }
    GlimmerMmprojGguf(const GlimmerMmprojGguf&) = delete;
    GlimmerMmprojGguf& operator=(const GlimmerMmprojGguf&) = delete;

    void close() {
        if (map_ && map_ != MAP_FAILED) {
            ::munmap(const_cast<uint8_t*>(map_), file_size_);
            map_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        data_offset_ = 0;
    }

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot open mmproj GGUF: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 24) {
            close();
            throw std::runtime_error("invalid mmproj GGUF size: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        map_ = static_cast<const uint8_t*>(::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            close();
            throw std::runtime_error("mmap failed for mmproj GGUF: " + path);
        }

        size_t pos = 0;
        auto need = [&](size_t n) {
            if (n > file_size_ || pos > file_size_ - n)
                throw std::runtime_error("truncated GGUF file: " + path);
        };
        auto read_u8  = [&]() -> uint8_t  { need(1); uint8_t v = map_[pos]; pos += 1; return v; };
        auto read_u32 = [&]() -> uint32_t { need(4); uint32_t v; std::memcpy(&v, map_ + pos, 4); pos += 4; return v; };
        auto read_i32 = [&]() -> int32_t  { need(4); int32_t v;  std::memcpy(&v, map_ + pos, 4); pos += 4; return v; };
        auto read_f32 = [&]() -> float    { need(4); float v;    std::memcpy(&v, map_ + pos, 4); pos += 4; return v; };
        auto read_u64 = [&]() -> uint64_t { need(8); uint64_t v; std::memcpy(&v, map_ + pos, 8); pos += 8; return v; };
        auto read_f64 = [&]() -> double   { need(8); double v;   std::memcpy(&v, map_ + pos, 8); pos += 8; return v; };
        auto read_str = [&]() -> std::string {
            uint64_t len = read_u64();
            need(static_cast<size_t>(len));
            std::string s(reinterpret_cast<const char*>(map_ + pos), static_cast<size_t>(len));
            pos += static_cast<size_t>(len);
            return s;
        };

        need(4);
        if (std::memcmp(map_, "GGUF", 4) != 0) throw std::runtime_error("bad GGUF magic: " + path);
        pos = 4;
        uint32_t version = read_u32();
        if (version != 2 && version != 3)
            throw std::runtime_error("unsupported GGUF version " + std::to_string(version));
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();

        std::unordered_map<std::string, uint64_t> kv_u64;
        std::unordered_map<std::string, float> kv_f32;
        std::unordered_map<std::string, std::string> kv_str;
        std::unordered_map<std::string, std::vector<float>> kv_f32_arr;

        auto skip_scalar = [&](uint32_t vtype) {
            switch (vtype) {
                case 0: case 1: case 7: need(1); pos += 1; break;
                case 2: case 3:         need(2); pos += 2; break;
                case 4: case 5: case 6: need(4); pos += 4; break;
                case 10: case 11: case 12: need(8); pos += 8; break;
                case 8: (void)read_str(); break;
                default: throw std::runtime_error("unknown GGUF KV type " + std::to_string(vtype));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vtype = read_u32();
            switch (vtype) {
                case 0: kv_u64[key] = read_u8(); break;
                case 1: need(1); pos += 1; break;
                case 2: { need(2); uint16_t v; std::memcpy(&v, map_ + pos, 2); pos += 2; kv_u64[key] = v; } break;
                case 3: need(2); pos += 2; break;
                case 4: kv_u64[key] = read_u32(); break;
                case 5: kv_u64[key] = static_cast<uint64_t>(read_i32()); break;
                case 6: kv_f32[key] = read_f32(); break;
                case 7: kv_u64[key] = read_u8(); break;
                case 8: kv_str[key] = read_str(); break;
                case 9: {
                    uint32_t etype = read_u32();
                    uint64_t count = read_u64();
                    if (etype == 6) {
                        std::vector<float> arr;
                        arr.reserve(static_cast<size_t>(count));
                        for (uint64_t j = 0; j < count; ++j) arr.push_back(read_f32());
                        kv_f32_arr[key] = std::move(arr);
                    } else if (etype == 12) {
                        std::vector<float> arr;
                        arr.reserve(static_cast<size_t>(count));
                        for (uint64_t j = 0; j < count; ++j) arr.push_back(static_cast<float>(read_f64()));
                        kv_f32_arr[key] = std::move(arr);
                    } else {
                        for (uint64_t j = 0; j < count; ++j) skip_scalar(etype);
                    }
                } break;
                case 10: kv_u64[key] = read_u64(); break;
                case 11: kv_u64[key] = read_u64(); break;
                case 12: kv_f32[key] = static_cast<float>(read_f64()); break;
                default: throw std::runtime_error("unknown GGUF KV type " + std::to_string(vtype));
            }
        }

        uint64_t alignment = 32;
        if (auto it = kv_u64.find("general.alignment"); it != kv_u64.end() && it->second > 0)
            alignment = it->second;

        auto get_s = [&](const char* k, std::string& out) {
            if (auto it = kv_str.find(k); it != kv_str.end()) out = it->second;
        };
        auto get_i = [&](const char* k, int& out) {
            if (auto it = kv_u64.find(k); it != kv_u64.end()) out = static_cast<int>(it->second);
        };
        auto get_f = [&](const char* k, float& out) {
            if (auto it = kv_f32.find(k); it != kv_f32.end()) out = it->second;
        };

        get_s("general.architecture", hparams.arch);
        get_s("clip.vision.projector_type", hparams.projector_type);
        get_i("clip.vision.embedding_length", hparams.n_embd);
        get_i("clip.vision.feed_forward_length", hparams.n_ff);
        get_i("clip.vision.block_count", hparams.n_layer);
        get_i("clip.vision.attention.head_count", hparams.n_head);
        get_i("clip.vision.patch_size", hparams.patch_size);
        get_i("clip.vision.spatial_merge_size", hparams.spatial_merge_size);
        get_i("clip.vision.projection_dim", hparams.projection_dim);
        get_i("clip.vision.image_size", hparams.image_size);
        get_f("clip.vision.attention.layer_norm_epsilon", hparams.layer_norm_eps);
        get_f("clip.vision.rope_theta", hparams.rope_theta);
        if (auto it = kv_f32_arr.find("clip.vision.image_mean"); it != kv_f32_arr.end() && it->second.size() >= 3) {
            for (int c = 0; c < 3; ++c) hparams.image_mean[c] = it->second[c];
        }
        if (auto it = kv_f32_arr.find("clip.vision.image_std"); it != kv_f32_arr.end() && it->second.size() >= 3) {
            for (int c = 0; c < 3; ++c) hparams.image_std[c] = it->second[c];
        }

        tensors.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            t.name = read_str();
            uint32_t n_dims = read_u32();
            t.ne.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) t.ne[d] = static_cast<int64_t>(read_u64());
            t.type = read_u32();
            t.offset = read_u64();
            tensors.emplace(t.name, std::move(t));
        }

        data_offset_ = (pos + static_cast<size_t>(alignment) - 1) & ~(static_cast<size_t>(alignment) - 1);
        if (data_offset_ > file_size_) throw std::runtime_error("GGUF data offset past EOF: " + path);
    }

    const GgufTensor& require(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing mmproj tensor: " + name);
        return it->second;
    }

    const uint8_t* raw_ptr(const GgufTensor& t) const {
        const size_t off = data_offset_ + static_cast<size_t>(t.offset);
        if (off > file_size_) throw std::runtime_error("tensor offset past EOF: " + t.name);
        return map_ + off;
    }

    void dequant_row_f32(const GgufTensor& t, int64_t row, float* dst) const {
        const int64_t k = t.ne.at(0);
        const int64_t rb = t.row_bytes();
        const size_t off = data_offset_ + static_cast<size_t>(t.offset) + static_cast<size_t>(row) * static_cast<size_t>(rb);
        if (off + static_cast<size_t>(rb) > file_size_)
            throw std::runtime_error("tensor read past EOF: " + t.name);
        const uint8_t* src = map_ + off;
        if (t.type == 0) {
            std::memcpy(dst, src, static_cast<size_t>(k) * 4);
        } else if (t.type == 1) {
            for (int64_t i = 0; i < k; ++i) {
                uint16_t h;
                std::memcpy(&h, src + i * 2, 2);
                dst[i] = f16_to_f32(h);
            }
        } else if (t.type == 8) {
            dequant_q8_0_row(src, k, dst);
        } else {
            throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(t.type) + " for " + t.name);
        }
    }

    std::vector<float> dequant_f32(const GgufTensor& t) const {
        const int64_t n = t.numel();
        std::vector<float> out(static_cast<size_t>(n));
        if (t.type == 0) {
            const size_t bytes = static_cast<size_t>(n) * 4;
            const size_t off = data_offset_ + static_cast<size_t>(t.offset);
            if (off + bytes > file_size_) throw std::runtime_error("tensor read past EOF: " + t.name);
            std::memcpy(out.data(), map_ + off, bytes);
            return out;
        }
        const int64_t k = t.ne.at(0);
        const int64_t rows = n / k;
        for (int64_t r = 0; r < rows; ++r) {
            dequant_row_f32(t, r, out.data() + static_cast<size_t>(r) * static_cast<size_t>(k));
        }
        return out;
    }

    std::vector<float> dequant_f32(const std::string& name) const {
        return dequant_f32(require(name));
    }

private:
    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* map_ = nullptr;
    size_t data_offset_ = 0;
};

struct ImageSize {
    int width = 0;
    int height = 0;
};

// Exact port of llama.cpp tools/mtmd/mtmd-image.cpp muse_glimmer_grid_size.
inline ImageSize muse_glimmer_grid_size(int img_w, int img_h, int patch_hw = 28, int max_tokens = 1024) {
    if (img_w <= 0 || img_h <= 0 || patch_hw <= 0 || max_tokens <= 0)
        throw std::runtime_error("invalid arguments to muse_glimmer_grid_size");
    double i_nph = static_cast<double>(img_h) / patch_hw;
    double i_npw = static_cast<double>(img_w) / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = { static_cast<int>(std::floor(i_nph)), static_cast<int>(std::ceil(i_nph)) };
    const int ws[2] = { static_cast<int>(std::floor(i_npw)), static_cast<int>(std::ceil(i_npw)) };
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int n_tokens = nph * npw;
            const int best_n_tokens = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
        best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
    }
    return ImageSize{ best_npw * patch_hw, best_nph * patch_hw };
}

// Separable 2-pass Lanczos-3 (a=3) stretch resize matching Pillow / llama.cpp mtmd PRECISION_BITS=22,
// outputting normalized planar CHW floats: (v / 255.0f - mean[c]) / stdv[c].
inline void lanczos3_resize_rgb(
    const uint8_t* src, int sw, int sh,
    int dw, int dh,
    float* dst_chw,
    const float mean[3], const float stdv[3])
{
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0)
        throw std::runtime_error("invalid image dimensions in lanczos3_resize_rgb");

    auto clip8 = [](int v) -> uint8_t {
        if (v < 0) return 0;
        if (v > 255) return 255;
        return static_cast<uint8_t>(v);
    };

    const uint8_t* rgb_final = src;
    std::vector<uint8_t> resized;

    if (sw != dw || sh != dh) {
        constexpr int PRECISION_BITS = 22;
        constexpr double FILTER_SUPPORT = 3.0;
        constexpr double PI = 3.141592653589793238462643383279502884;

        auto lanczos3 = [&](double x) -> double {
            if (x < -3.0 || x >= 3.0) return 0.0;
            auto sinc = [&](double v) -> double {
                if (v == 0.0) return 1.0;
                const double pv = v * PI;
                return std::sin(pv) / pv;
            };
            return sinc(x) * sinc(x / 3.0);
        };

        auto precompute = [&](int in_sz, int out_sz, std::vector<int>& bounds, std::vector<int32_t>& weights) -> int {
            const double scale = static_cast<double>(in_sz) / out_sz;
            const double filterscale = scale < 1.0 ? 1.0 : scale;
            const double support = FILTER_SUPPORT * filterscale;
            const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            const double ss = 1.0 / filterscale;
            const double fxp_scale = std::ldexp(1.0, PRECISION_BITS);

            bounds.assign(static_cast<size_t>(out_sz) * 2, 0);
            weights.assign(static_cast<size_t>(out_sz) * static_cast<size_t>(ksize), 0);
            std::vector<double> tmp(static_cast<size_t>(ksize), 0.0);

            for (int xx = 0; xx < out_sz; ++xx) {
                const double center = (xx + 0.5) * scale;
                int xmin = static_cast<int>(center - support + 0.5);
                if (xmin < 0) xmin = 0;
                int xmax = static_cast<int>(center + support + 0.5);
                if (xmax > in_sz) xmax = in_sz;
                const int xcnt = xmax - xmin;

                double ww = 0.0;
                for (int x = 0; x < xcnt; ++x) {
                    const double w = lanczos3((x + xmin - center + 0.5) * ss);
                    tmp[x] = w;
                    ww += w;
                }
                for (int x = 0; x < xcnt; ++x) {
                    const double wn = (ww != 0.0) ? (tmp[x] / ww) : 0.0;
                    const double rounded = wn * fxp_scale + (wn < 0.0 ? -0.5 : 0.5);
                    weights[static_cast<size_t>(xx) * ksize + x] = static_cast<int32_t>(rounded);
                }
                bounds[xx * 2 + 0] = xmin;
                bounds[xx * 2 + 1] = xcnt;
            }
            return ksize;
        };

        const uint8_t* hbuf = src;
        std::vector<uint8_t> tmp_h;
        if (sw != dw) {
            std::vector<int> bounds;
            std::vector<int32_t> weights;
            const int ksize = precompute(sw, dw, bounds, weights);
            tmp_h.resize(static_cast<size_t>(dw) * static_cast<size_t>(sh) * 3);
            for (int yy = 0; yy < sh; ++yy) {
                const uint8_t* srow = src + static_cast<size_t>(yy) * sw * 3;
                uint8_t* drow = tmp_h.data() + static_cast<size_t>(yy) * dw * 3;
                for (int xx = 0; xx < dw; ++xx) {
                    const int xmin = bounds[xx * 2 + 0];
                    const int xcnt = bounds[xx * 2 + 1];
                    const int32_t* k = &weights[static_cast<size_t>(xx) * ksize];
                    const uint8_t* p = srow + static_cast<size_t>(xmin) * 3;
                    int32_t s0 = 1 << (PRECISION_BITS - 1);
                    int32_t s1 = s0, s2 = s0;
                    for (int x = 0; x < xcnt; ++x) {
                        s0 += p[0] * k[x];
                        s1 += p[1] * k[x];
                        s2 += p[2] * k[x];
                        p += 3;
                    }
                    drow[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
                    drow[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                    drow[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
                }
            }
            hbuf = tmp_h.data();
        }

        if (sh != dh) {
            std::vector<int> bounds;
            std::vector<int32_t> weights;
            const int ksize = precompute(sh, dh, bounds, weights);
            resized.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3);
            for (int yy = 0; yy < dh; ++yy) {
                const int ymin = bounds[yy * 2 + 0];
                const int ycnt = bounds[yy * 2 + 1];
                const int32_t* k = &weights[static_cast<size_t>(yy) * ksize];
                uint8_t* drow = resized.data() + static_cast<size_t>(yy) * dw * 3;
                for (int xx = 0; xx < dw; ++xx) {
                    int32_t s0 = 1 << (PRECISION_BITS - 1);
                    int32_t s1 = s0, s2 = s0;
                    for (int y = 0; y < ycnt; ++y) {
                        const uint8_t* p = hbuf + (static_cast<size_t>(ymin + y) * dw + xx) * 3;
                        const int32_t w = k[y];
                        s0 += p[0] * w;
                        s1 += p[1] * w;
                        s2 += p[2] * w;
                    }
                    drow[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
                    drow[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                    drow[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
                }
            }
            rgb_final = resized.data();
        } else {
            rgb_final = hbuf;
        }
    }

    const size_t plane = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    const float inv_std[3] = { 1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2] };
    for (size_t i = 0; i < plane; ++i) {
        dst_chw[i]             = (static_cast<float>(rgb_final[i * 3 + 0]) * (1.0f / 255.0f) - mean[0]) * inv_std[0];
        dst_chw[plane + i]     = (static_cast<float>(rgb_final[i * 3 + 1]) * (1.0f / 255.0f) - mean[1]) * inv_std[1];
        dst_chw[2 * plane + i] = (static_cast<float>(rgb_final[i * 3 + 2]) * (1.0f / 255.0f) - mean[2]) * inv_std[2];
    }
}

// Extract patches from planar CHW image [3][H][W] into [n_tok, k_pad] in [c][py][px] order.
inline void extract_patches_padded(
    const float* img_chw, int grid_w, int grid_h,
    int patch_size, int k_pad, float* out)
{
    const int W = grid_w * patch_size;
    const int H = grid_h * patch_size;
    const size_t plane = static_cast<size_t>(W) * static_cast<size_t>(H);
    const int p2 = patch_size * patch_size;
    const int k_in = 3 * p2;
    if (k_pad < k_in) throw std::runtime_error("k_pad smaller than patch dim");

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const int tok = gy * grid_w + gx;
            float* dst = out + static_cast<size_t>(tok) * static_cast<size_t>(k_pad);
            for (int c = 0; c < 3; ++c) {
                const float* ch = img_chw + static_cast<size_t>(c) * plane;
                for (int py = 0; py < patch_size; ++py) {
                    const float* row = ch + static_cast<size_t>(gy * patch_size + py) * W + (gx * patch_size);
                    std::memcpy(dst + c * p2 + py * patch_size, row, static_cast<size_t>(patch_size) * 4);
                }
            }
            if (k_pad > k_in) {
                std::memset(dst + k_in, 0, static_cast<size_t>(k_pad - k_in) * 4);
            }
        }
    }
}

// Resize 32x32 learned pos_embd [1024, n_embd] to [grid_h * grid_w, n_embd] matching
// llama.cpp muse-glimmer.cpp:37-42 (height & width intentionally swapped, pixel_offset=0.5f).
inline void resize_pos_embd_glimmer(
    const float* pos_32x32, int n_embd,
    int grid_w, int grid_h,
    float* out, int n_per_side = 32)
{
    const float sf0 = static_cast<float>(grid_h) / static_cast<float>(n_per_side);
    const float sf1 = static_cast<float>(grid_w) / static_cast<float>(n_per_side);
    constexpr float pixel_offset = 0.5f;

    for (int i1 = 0; i1 < grid_w; ++i1) {
        const float y = (static_cast<float>(i1) + pixel_offset) / sf1 - pixel_offset;
        int y0 = static_cast<int>(std::floor(y));
        int y1 = y0 + 1;
        y0 = std::max(0, std::min(y0, n_per_side - 1));
        y1 = std::max(0, std::min(y1, n_per_side - 1));
        const float dy = std::max(0.0f, std::min(y - static_cast<float>(y0), 1.0f));
        const float wy0 = 1.0f - dy;

        for (int i0 = 0; i0 < grid_h; ++i0) {
            const float x = (static_cast<float>(i0) + pixel_offset) / sf0 - pixel_offset;
            int x0 = static_cast<int>(std::floor(x));
            int x1 = x0 + 1;
            x0 = std::max(0, std::min(x0, n_per_side - 1));
            x1 = std::max(0, std::min(x1, n_per_side - 1));
            const float dx = std::max(0.0f, std::min(x - static_cast<float>(x0), 1.0f));
            const float wx0 = 1.0f - dx;

            const float w00 = wx0 * wy0;
            const float w10 = dx  * wy0;
            const float w01 = wx0 * dy;
            const float w11 = dx  * dy;

            const float* a = pos_32x32 + static_cast<size_t>(y0 * n_per_side + x0) * n_embd;
            const float* b = pos_32x32 + static_cast<size_t>(y0 * n_per_side + x1) * n_embd;
            const float* c = pos_32x32 + static_cast<size_t>(y1 * n_per_side + x0) * n_embd;
            const float* d = pos_32x32 + static_cast<size_t>(y1 * n_per_side + x1) * n_embd;

            const int t = i1 * grid_h + i0;
            float* dst = out + static_cast<size_t>(t) * n_embd;
            for (int e = 0; e < n_embd; ++e) {
                dst[e] = a[e] * w00 + b[e] * w10 + c[e] * w01 + d[e] * w11;
            }
        }
    }
}

struct GlimmerPerms {
    int n_tok = 0;
    int n_out = 0;
    std::vector<int32_t> sp_perm;   // [n_tok] sparse window gather from grid order
    std::vector<int32_t> inv_perm;  // [n_tok] inverse permutation (grid -> sparse)
    std::vector<int32_t> sp_slens;  // window lengths summing to n_tok
    std::vector<int32_t> pos_w;     // [n_tok] 1-indexed width pos (sparse order)
    std::vector<int32_t> pos_h;     // [n_tok] 1-indexed height pos (sparse order)
    std::vector<int32_t> ds_perm;   // [n_tok] pixel-shuffle gather (grid order)
    std::vector<int32_t> ds_in_sp;  // [n_tok] fused inv_perm[ds_perm[k]] (sparse -> pixel-shuffle)
};

// Exact port of llama.cpp tools/mtmd/mtmd-subcontext.cpp PROJECTOR_TYPE_MUSE_GLIMMER.
inline GlimmerPerms build_glimmer_perms(int grid_w, int grid_h, int win = 32, int ds = 2) {
    if (grid_w <= 0 || grid_h <= 0 || win <= 0 || ds <= 0)
        throw std::runtime_error("invalid dimensions in build_glimmer_perms");
    if (grid_w % ds != 0 || grid_h % ds != 0)
        throw std::runtime_error("grid dimensions must be divisible by downsample factor");

    GlimmerPerms p;
    p.n_tok = grid_w * grid_h;
    p.n_out = (grid_w / ds) * (grid_h / ds);
    p.sp_perm.reserve(p.n_tok);

    const int nwin_h = (grid_h + win - 1) / win;
    const int nwin_w = (grid_w + win - 1) / win;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    const int gy = wy * win + hh;
                    const int gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        p.sp_perm.push_back(gy * grid_w + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) p.sp_slens.push_back(cnt);
        }
    }

    p.pos_w.resize(p.n_tok);
    p.pos_h.resize(p.n_tok);
    p.inv_perm.resize(p.n_tok);
    for (int i = 0; i < p.n_tok; ++i) {
        const int orig = p.sp_perm[i];
        p.pos_w[i] = (orig % grid_w) + 1;
        p.pos_h[i] = (orig / grid_w) + 1;
        p.inv_perm[orig] = i;
    }

    p.ds_perm.reserve(p.n_tok);
    p.ds_in_sp.reserve(p.n_tok);
    for (int oy = 0; oy < grid_h / ds; ++oy) {
        for (int ox = 0; ox < grid_w / ds; ++ox) {
            for (int ry = 0; ry < ds; ++ry) {
                for (int rx = 0; rx < ds; ++rx) {
                    const int g = (oy * ds + ry) * grid_w + (ox * ds + rx);
                    p.ds_perm.push_back(g);
                    p.ds_in_sp.push_back(p.inv_perm[g]);
                }
            }
        }
    }
    return p;
}

} // namespace scoria::glimmer_vis
