#pragma once
// Pure-CPU C++20 preprocessing and GGUF mmproj parser for NemoChonk Nano (Mistral 5 Nano) Pixtral vision.
// Zero CUDA / HIP / llama.cpp dependencies so it can be shared by CPU and CUDA libraries and unit-tested directly.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace scoria::nano_vis {

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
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

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    u += 0x7fffu + ((u >> 16) & 1u); // round-to-nearest-even
    return static_cast<uint16_t>(u >> 16);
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
    uint32_t type = 0; // 0 = F32, 1 = F16, 8 = Q8_0, 30 = BF16
    uint64_t offset = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        return n;
    }

    int64_t row_bytes() const {
        const int64_t k = ne.empty() ? 0 : ne[0];
        if (type == 0)  return k * 4;
        if (type == 1)  return k * 2;
        if (type == 8)  return (k / 32) * 34;
        if (type == 30) return k * 2;
        throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(type) + " for " + name);
    }

    int64_t total_bytes() const {
        const int64_t n = numel();
        if (type == 0)  return n * 4;
        if (type == 1)  return n * 2;
        if (type == 8)  return (n / 32) * 34;
        if (type == 30) return n * 2;
        throw std::runtime_error("unsupported GGUF tensor type " + std::to_string(type) + " for " + name);
    }
};

struct NanoHparams {
    int n_embd = 2048;
    int n_ff = 6144;
    int n_layer = 30;
    int n_head = 16;
    int patch_size = 14;
    int spatial_merge_size = 1;
    int projection_dim = 3072;
    int image_size = 1540;
    int preproc_image_size = 0;
    float layer_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float swiglu_clamp = 0.0f;
    bool use_silu = true;
    std::string image_resize_algo;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
    std::string arch;
    std::string projector_type;
};

class NanoMmprojGguf {
public:
    NanoHparams hparams;
    std::unordered_map<std::string, GgufTensor> tensors;

    NanoMmprojGguf() = default;
    ~NanoMmprojGguf() { close(); }
    NanoMmprojGguf(const NanoMmprojGguf&) = delete;
    NanoMmprojGguf& operator=(const NanoMmprojGguf&) = delete;
    NanoMmprojGguf(NanoMmprojGguf&& o) noexcept
        : hparams(std::move(o.hparams)), tensors(std::move(o.tensors)),
          fd_(o.fd_), file_size_(o.file_size_), map_(o.map_), data_offset_(o.data_offset_) {
        o.fd_ = -1;
        o.file_size_ = 0;
        o.map_ = nullptr;
        o.data_offset_ = 0;
    }
    NanoMmprojGguf& operator=(NanoMmprojGguf&& o) noexcept {
        if (this != &o) {
            close();
            hparams = std::move(o.hparams);
            tensors = std::move(o.tensors);
            fd_ = o.fd_;
            file_size_ = o.file_size_;
            map_ = o.map_;
            data_offset_ = o.data_offset_;
            o.fd_ = -1;
            o.file_size_ = 0;
            o.map_ = nullptr;
            o.data_offset_ = 0;
        }
        return *this;
    }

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
        if (fd_ < 0) throw std::runtime_error("cannot open Nano mmproj GGUF: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 24) {
            close();
            throw std::runtime_error("invalid Nano mmproj GGUF size: " + path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        map_ = static_cast<const uint8_t*>(::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            close();
            throw std::runtime_error("mmap failed for Nano mmproj GGUF: " + path);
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
        auto get_b = [&](const char* k, bool& out) {
            if (auto it = kv_u64.find(k); it != kv_u64.end()) out = it->second != 0;
        };
        auto get_f = [&](const char* k, float& out) {
            if (auto it = kv_f32.find(k); it != kv_f32.end()) out = it->second;
        };

        get_s("general.architecture", hparams.arch);
        get_s("clip.projector_type", hparams.projector_type);
        if (hparams.projector_type.empty()) get_s("clip.vision.projector_type", hparams.projector_type);
        if (hparams.projector_type != "pixtral") {
            throw std::runtime_error("expected clip.projector_type=pixtral for Nano vision, got '" +
                                     hparams.projector_type + "'");
        }

        get_i("clip.vision.embedding_length", hparams.n_embd);
        get_i("clip.vision.feed_forward_length", hparams.n_ff);
        get_i("clip.vision.block_count", hparams.n_layer);
        get_i("clip.vision.attention.head_count", hparams.n_head);
        get_i("clip.vision.patch_size", hparams.patch_size);
        get_i("clip.vision.spatial_merge_size", hparams.spatial_merge_size);
        get_i("clip.vision.projection_dim", hparams.projection_dim);
        get_i("clip.vision.image_size", hparams.image_size);
        get_i("clip.vision.preproc_image_size", hparams.preproc_image_size);
        get_f("clip.vision.attention.layer_norm_epsilon", hparams.layer_norm_eps);
        get_f("clip.vision.swiglu_clamp", hparams.swiglu_clamp);
        get_b("clip.use_silu", hparams.use_silu);
        get_s("clip.vision.image_resize_algo", hparams.image_resize_algo);

        if (auto it = kv_f32.find("clip.rope.freq_base"); it != kv_f32.end())
            hparams.rope_theta = it->second;
        else if (auto it2 = kv_f32.find("clip.vision.rope.freq_base"); it2 != kv_f32.end())
            hparams.rope_theta = it2->second;
        else if (auto it3 = kv_f32.find("clip.vision.rope_theta"); it3 != kv_f32.end())
            hparams.rope_theta = it3->second;

        if (auto it = kv_f32_arr.find("clip.vision.image_mean"); it != kv_f32_arr.end() && it->second.size() >= 3) {
            for (int c = 0; c < 3; ++c) hparams.image_mean[c] = it->second[c];
        }
        if (auto it = kv_f32_arr.find("clip.vision.image_std"); it != kv_f32_arr.end() && it->second.size() >= 3) {
            for (int c = 0; c < 3; ++c) hparams.image_std[c] = it->second[c];
        }

        tensors.clear();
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

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const GgufTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const GgufTensor& require(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing Nano mmproj tensor: " + name);
        return it->second;
    }

    const uint8_t* raw_ptr(const GgufTensor& t) const {
        const size_t off = data_offset_ + static_cast<size_t>(t.offset);
        const size_t nb = static_cast<size_t>(t.total_bytes());
        if (off > file_size_ || nb > file_size_ - off)
            throw std::runtime_error("tensor past EOF: " + t.name);
        return map_ + off;
    }

    void dequant_row_f32(const GgufTensor& t, int64_t row, float* dst) const {
        const int64_t k = t.ne.at(0);
        const int64_t rb = t.row_bytes();
        const size_t off = data_offset_ + static_cast<size_t>(t.offset) + static_cast<size_t>(row) * static_cast<size_t>(rb);
        if (off > file_size_ || static_cast<size_t>(rb) > file_size_ - off)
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
        } else if (t.type == 30) {
            for (int64_t i = 0; i < k; ++i) {
                uint16_t b;
                std::memcpy(&b, src + i * 2, 2);
                dst[i] = bf16_to_f32(b);
            }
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
            if (off > file_size_ || bytes > file_size_ - off)
                throw std::runtime_error("tensor read past EOF: " + t.name);
            std::memcpy(out.data(), map_ + off, bytes);
            return out;
        }
        if (t.type == 30) {
            const uint8_t* src = raw_ptr(t);
            for (int64_t i = 0; i < n; ++i) {
                uint16_t b;
                std::memcpy(&b, src + static_cast<size_t>(i) * 2, 2);
                out[static_cast<size_t>(i)] = bf16_to_f32(b);
            }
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

    std::vector<uint16_t> dequant_bf16(const GgufTensor& t) const {
        const int64_t n = t.numel();
        std::vector<uint16_t> out(static_cast<size_t>(n));
        if (t.type == 30) {
            const uint8_t* src = raw_ptr(t);
            std::memcpy(out.data(), src, static_cast<size_t>(n) * 2);
            return out;
        }
        if (t.type == 0) {
            const uint8_t* src = raw_ptr(t);
            for (int64_t i = 0; i < n; ++i) {
                float v;
                std::memcpy(&v, src + static_cast<size_t>(i) * 4, 4);
                out[static_cast<size_t>(i)] = f32_to_bf16(v);
            }
            return out;
        }
        auto f = dequant_f32(t);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = f32_to_bf16(f[static_cast<size_t>(i)]);
        return out;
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

inline ImageSize pixtral_limit_long_edge(ImageSize size, int align_size, int max_pixels) {
    if (static_cast<int64_t>(size.width) * size.height > max_pixels) {
        int& long_edge  = size.width > size.height ? size.width  : size.height;
        int& short_edge = size.width > size.height ? size.height : size.width;
        long_edge = std::max(align_size, max_pixels / short_edge / align_size * align_size);
    }
    return size;
}

// Exact port of llama.cpp tools/mtmd/mtmd-image.cpp:
//   mtmd_image_preprocessor_longest_edge::get_target_size + img_tool::calc_size_preserved_ratio.
inline ImageSize pixtral_target_size(int img_w, int img_h, const NanoHparams& hp) {
    if (img_w <= 0 || img_h <= 0 || hp.patch_size <= 0)
        throw std::runtime_error("invalid arguments to pixtral_target_size");
    const int cur_merge = std::max(1, hp.spatial_merge_size);
    const int align = hp.patch_size * cur_merge;
    const bool round_half_even = (hp.image_resize_algo == "bicubic_opencv");

    auto ceil_by_factor = [align](float x) {
        return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align;
    };
    auto floor_by_factor = [align](float x) {
        return static_cast<int>(std::floor(x / static_cast<float>(align))) * align;
    };
    auto round_by_factor = [align, round_half_even](float x) {
        const float q = x / static_cast<float>(align);
        return static_cast<int>(round_half_even ? std::nearbyint(q) : std::round(q)) * align;
    };

    int width = img_w;
    int height = img_h;
    int max_pixels = 0;
    int longest_edge = 0;

    if (hp.preproc_image_size > 0) {
        const double ratio = static_cast<double>(std::max(width, height)) / static_cast<double>(hp.preproc_image_size);
        if (ratio > 1.0) {
            auto resize_edge = [&](int edge) {
                if (round_half_even) return std::max(1, static_cast<int>(std::nearbyint(edge / ratio)));
                return static_cast<int>(std::floor(edge / ratio));
            };
            width  = resize_edge(width);
            height = resize_edge(height);
        }
        const int64_t n_tokens_per_side = (hp.preproc_image_size + align - 1) / align;
        const int64_t side_px = n_tokens_per_side * align;
        max_pixels = static_cast<int>(side_px * side_px);
        longest_edge = std::min(hp.preproc_image_size, std::max(width, height));
    } else {
        max_pixels = 1024 * align * align;
    }

    int w_bar, h_bar;
    if (longest_edge > 0) {
        const float scale = std::min(static_cast<float>(longest_edge) / static_cast<float>(width),
                                     static_cast<float>(longest_edge) / static_cast<float>(height));
        w_bar = ceil_by_factor(width  * scale);
        h_bar = ceil_by_factor(height * scale);
    } else {
        w_bar = std::max(align, round_by_factor(static_cast<float>(width)));
        h_bar = std::max(align, round_by_factor(static_cast<float>(height)));
    }

    if (max_pixels > 0 && static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) / static_cast<float>(max_pixels));
        h_bar = std::max(align, floor_by_factor(static_cast<float>(height) / beta));
        w_bar = std::max(align, floor_by_factor(static_cast<float>(width)  / beta));
    }
    if (max_pixels > 0) {
        return pixtral_limit_long_edge({w_bar, h_bar}, align, max_pixels);
    }
    return {w_bar, h_bar};
}

// Exact port of llama.cpp mtmd_image_f32::resize_bicubic_opencv:
// cv2.INTER_CUBIC (a=-0.75) on float32 pixels without antialiasing or clipping,
// then divided by 255 and normalized (v - mean[c]) / stdv[c] into planar CHW [3, dh, dw].
inline void resize_bicubic_opencv(
    const uint8_t* rgb, int sw, int sh,
    int dw, int dh,
    float* dst_chw,
    const float mean[3], const float stdv[3])
{
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || !rgb || !dst_chw)
        throw std::runtime_error("invalid arguments to resize_bicubic_opencv");

    const size_t plane = static_cast<size_t>(dw) * static_cast<size_t>(dh);
    const float inv_std[3] = {1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2]};

    if (sw == dw && sh == dh) {
        for (size_t i = 0; i < plane; ++i) {
            dst_chw[i]             = (static_cast<float>(rgb[i * 3 + 0]) / 255.0f - mean[0]) * inv_std[0];
            dst_chw[plane + i]     = (static_cast<float>(rgb[i * 3 + 1]) / 255.0f - mean[1]) * inv_std[1];
            dst_chw[2 * plane + i] = (static_cast<float>(rgb[i * 3 + 2]) / 255.0f - mean[2]) * inv_std[2];
        }
        return;
    }

    struct Filter {
        int idx[4];
        float w[4];
    };
    auto build_filters = [](int in_sz, int out_sz) {
        std::vector<Filter> result(static_cast<size_t>(out_sz));
        const double scale = static_cast<double>(in_sz) / static_cast<double>(out_sz);
        constexpr float a = -0.75f;
        for (int i = 0; i < out_sz; ++i) {
            const float pos = static_cast<float>((i + 0.5) * scale - 0.5);
            const int base = static_cast<int>(std::floor(pos));
            const float x = pos - base;
            const float y = 1.0f - x;
            auto& f = result[static_cast<size_t>(i)];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::max(0, std::min(base + j - 1, in_sz - 1));
            }
            f.w[0] = a * x * y * y;
            f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };

    const auto cols = build_filters(sw, dw);
    const auto rows = build_filters(sh, dh);

    // Separable 2-pass float32 (exact same weights & no clipping)
    std::vector<float> tmp_h(static_cast<size_t>(sh) * static_cast<size_t>(dw) * 3);
    for (int sy = 0; sy < sh; ++sy) {
        const uint8_t* srow = rgb + static_cast<size_t>(sy) * static_cast<size_t>(sw) * 3;
        float* drow = tmp_h.data() + static_cast<size_t>(sy) * static_cast<size_t>(dw) * 3;
        for (int dx = 0; dx < dw; ++dx) {
            const auto& col = cols[static_cast<size_t>(dx)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const uint8_t* p = srow + static_cast<size_t>(col.idx[i]) * 3;
                const float w = col.w[i];
                r += static_cast<float>(p[0]) * w;
                g += static_cast<float>(p[1]) * w;
                b += static_cast<float>(p[2]) * w;
            }
            drow[dx * 3 + 0] = r;
            drow[dx * 3 + 1] = g;
            drow[dx * 3 + 2] = b;
        }
    }

    for (int dy = 0; dy < dh; ++dy) {
        const auto& row = rows[static_cast<size_t>(dy)];
        const float* r0 = tmp_h.data() + static_cast<size_t>(row.idx[0]) * static_cast<size_t>(dw) * 3;
        const float* r1 = tmp_h.data() + static_cast<size_t>(row.idx[1]) * static_cast<size_t>(dw) * 3;
        const float* r2 = tmp_h.data() + static_cast<size_t>(row.idx[2]) * static_cast<size_t>(dw) * 3;
        const float* r3 = tmp_h.data() + static_cast<size_t>(row.idx[3]) * static_cast<size_t>(dw) * 3;
        const float w0 = row.w[0], w1 = row.w[1], w2 = row.w[2], w3 = row.w[3];
        size_t base_off = static_cast<size_t>(dy) * static_cast<size_t>(dw);
        for (int dx = 0; dx < dw; ++dx) {
            const int c3 = dx * 3;
            const float rv = (r0[c3 + 0] * w0 + r1[c3 + 0] * w1 + r2[c3 + 0] * w2 + r3[c3 + 0] * w3) / 255.0f;
            const float gv = (r0[c3 + 1] * w0 + r1[c3 + 1] * w1 + r2[c3 + 1] * w2 + r3[c3 + 1] * w3) / 255.0f;
            const float bv = (r0[c3 + 2] * w0 + r1[c3 + 2] * w1 + r2[c3 + 2] * w2 + r3[c3 + 2] * w3) / 255.0f;
            const size_t idx = base_off + static_cast<size_t>(dx);
            dst_chw[idx]             = (rv - mean[0]) * inv_std[0];
            dst_chw[plane + idx]     = (gv - mean[1]) * inv_std[1];
            dst_chw[2 * plane + idx] = (bv - mean[2]) * inv_std[2];
        }
    }
}

// Extract patches from planar CHW image [3][H][W] into [grid_h * grid_w, k_stride] in [c][ky][kx] order.
inline void extract_patches(
    const float* img_chw, int grid_w, int grid_h,
    int patch_size, int k_pad, float* out)
{
    const int W = grid_w * patch_size;
    const int H = grid_h * patch_size;
    const size_t plane = static_cast<size_t>(W) * static_cast<size_t>(H);
    const int p2 = patch_size * patch_size;
    const int k_in = 3 * p2;
    const int k_stride = std::max(k_pad, k_in);

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const int tok = gy * grid_w + gx;
            float* dst = out + static_cast<size_t>(tok) * static_cast<size_t>(k_stride);
            for (int c = 0; c < 3; ++c) {
                const float* ch = img_chw + static_cast<size_t>(c) * plane;
                for (int py = 0; py < patch_size; ++py) {
                    const float* row = ch + static_cast<size_t>(gy * patch_size + py) * W + (gx * patch_size);
                    std::memcpy(dst + c * p2 + py * patch_size, row, static_cast<size_t>(patch_size) * 4);
                }
            }
            if (k_stride > k_in) {
                std::memset(dst + k_in, 0, static_cast<size_t>(k_stride - k_in) * 4);
            }
        }
    }
}

inline void build_pos_hw(int grid_w, int grid_h, std::vector<int32_t>& pos_h, std::vector<int32_t>& pos_w) {
    const int n = grid_w * grid_h;
    pos_h.resize(static_cast<size_t>(n));
    pos_w.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        pos_h[static_cast<size_t>(i)] = i / grid_w;
        pos_w[static_cast<size_t>(i)] = i % grid_w;
    }
}

} // namespace scoria::nano_vis
