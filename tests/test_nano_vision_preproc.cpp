// Pure-CPU unit tests for src/nano_vision_preproc.h
#include "nano_vision_preproc.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace scoria::nano_vis;

namespace {

void check_near(float a, float b, float tol, const char* msg) {
    if (std::fabs(a - b) > tol) {
        std::fprintf(stderr, "FAIL %s: got %.8g expected %.8g (diff %.8g > %.8g)\n",
                     msg, a, b, std::fabs(a - b), tol);
        std::exit(1);
    }
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    size_t o = buf.size();
    buf.resize(o + 8);
    std::memcpy(buf.data() + o, &v, 8);
}
void write_f32(std::vector<uint8_t>& buf, float v) {
    size_t o = buf.size();
    buf.resize(o + 4);
    std::memcpy(buf.data() + o, &v, 4);
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    write_str(buf, k);
    write_u32(buf, 8);
    write_str(buf, v);
}
void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    write_str(buf, k);
    write_u32(buf, 4);
    write_u32(buf, v);
}
void write_kv_f32(std::vector<uint8_t>& buf, const std::string& k, float v) {
    write_str(buf, k);
    write_u32(buf, 6);
    write_f32(buf, v);
}
void write_kv_bool(std::vector<uint8_t>& buf, const std::string& k, bool v) {
    write_str(buf, k);
    write_u32(buf, 7);
    buf.push_back(v ? 1 : 0);
}
void write_kv_f32_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<float>& vals) {
    write_str(buf, k);
    write_u32(buf, 9);
    write_u32(buf, 6);
    write_u64(buf, vals.size());
    for (float x : vals) write_f32(buf, x);
}

uint16_t f32_to_f16_simple(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

void test_numeric_helpers() {
    check_near(bf16_to_f32(f32_to_bf16(0.0f)), 0.0f, 0.0f, "bf16 0");
    check_near(bf16_to_f32(f32_to_bf16(1.0f)), 1.0f, 0.0f, "bf16 1");
    check_near(bf16_to_f32(f32_to_bf16(-3.5f)), -3.5f, 0.0f, "bf16 -3.5");
    check_near(bf16_to_f32(f32_to_bf16(3.1415926f)), 3.1415926f, 0.02f, "bf16 pi");
    assert(f32_to_bf16(1.5f) != 0);

    // Round-to-nearest-even tie check
    uint32_t u = 0x3f808000u; // 1.0 + half ulp of bf16 (even mantissa -> stay)
    float f_even;
    std::memcpy(&f_even, &u, 4);
    assert(f32_to_bf16(f_even) == 0x3f80u);
    u = 0x3f818000u; // odd mantissa -> round up to 0x3f82
    float f_odd;
    std::memcpy(&f_odd, &u, 4);
    assert(f32_to_bf16(f_odd) == 0x3f82u);

    check_near(f16_to_f32(0x3c00u), 1.0f, 0.0f, "f16 1.0");
    check_near(f16_to_f32(0xc000u), -2.0f, 0.0f, "f16 -2.0");

    uint8_t q8[34] = {};
    uint16_t d = f32_to_f16_simple(0.5f);
    std::memcpy(q8, &d, 2);
    for (int i = 0; i < 32; ++i) q8[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    float out[32];
    dequant_q8_0_row(q8, 32, out);
    for (int i = 0; i < 32; ++i) {
        check_near(out[i], (i - 16) * 0.5f, 1e-6f, "q8_0");
    }
    std::puts("[PASS] numeric helpers");
}

void test_target_sizes() {
    NanoHparams hp;
    hp.patch_size = 14;
    hp.spatial_merge_size = 2;
    hp.preproc_image_size = 1540;
    hp.image_resize_algo = "bicubic_opencv";

    const int cases[][2] = {
        {140, 112},
        {333, 217},
        {2400, 1200},
        {900, 2500},
        {1540, 1540},
        {2000, 2000},
        {16, 16},
    };
    for (auto& c : cases) {
        ImageSize s = pixtral_target_size(c[0], c[1], hp);
        assert(s.width > 0 && s.height > 0);
        assert(s.width % 28 == 0 && s.height % 28 == 0);
        assert(s.width <= 1540 && s.height <= 1540);
        assert(static_cast<int64_t>(s.width) * s.height <= 1540LL * 1540LL);
        std::printf("  %4dx%4d -> %4dx%4d (grid %2dx%2d, merged %2dx%2d)\n",
                    c[0], c[1], s.width, s.height, s.width / 14, s.height / 14, s.width / 28, s.height / 28);
    }
    assert(pixtral_target_size(140, 112, hp).width == 140);
    assert(pixtral_target_size(140, 112, hp).height == 112);
    assert(pixtral_target_size(1540, 1540, hp).width == 1540);
    assert(pixtral_target_size(1540, 1540, hp).height == 1540);
    std::puts("[PASS] pixtral_target_size");
}

void test_resize_and_patches() {
    const float mean[3] = {0.5f, 0.25f, 0.0f};
    const float stdv[3] = {0.5f, 0.5f, 1.0f};

    // Identity size
    std::vector<uint8_t> rgb(28 * 28 * 3);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            size_t i = (static_cast<size_t>(y) * 28 + x) * 3;
            rgb[i + 0] = static_cast<uint8_t>(x * 8);
            rgb[i + 1] = static_cast<uint8_t>(y * 8);
            rgb[i + 2] = static_cast<uint8_t>((x + y) * 4);
        }
    }
    std::vector<float> chw(3 * 28 * 28);
    resize_bicubic_opencv(rgb.data(), 28, 28, 28, 28, chw.data(), mean, stdv);
    check_near(chw[0], (0.0f / 255.0f - 0.5f) / 0.5f, 1e-6f, "id R0");
    check_near(chw[28 * 28 + 28 * 10 + 5], (80.0f / 255.0f - 0.25f) / 0.5f, 1e-6f, "id G");

    // Upscale and downscale constant image stays constant
    std::vector<uint8_t> solid(17 * 13 * 3);
    for (size_t i = 0; i < 17 * 13; ++i) {
        solid[i * 3 + 0] = 120;
        solid[i * 3 + 1] = 200;
        solid[i * 3 + 2] = 50;
    }
    std::vector<float> up(3 * 28 * 28);
    resize_bicubic_opencv(solid.data(), 17, 13, 28, 28, up.data(), mean, stdv);
    for (int i = 0; i < 28 * 28; ++i) {
        check_near(up[i], (120.0f / 255.0f - 0.5f) / 0.5f, 1e-5f, "up R");
        check_near(up[28 * 28 + i], (200.0f / 255.0f - 0.25f) / 0.5f, 1e-5f, "up G");
        check_near(up[2 * 28 * 28 + i], 50.0f / 255.0f, 1e-5f, "up B");
    }

    std::vector<float> patches(4 * 592, -1.0f);
    extract_patches(chw.data(), 2, 2, 14, 592, patches.data());
    // Patch (gx=1, gy=0) -> tok=1, channel 0, py=0, px=0 corresponds to (x=14, y=0)
    check_near(patches[1 * 592 + 0], chw[14], 1e-6f, "patch [1,0]");
    // Padding [588..592) must be zero
    for (int p = 0; p < 4; ++p) {
        for (int k = 588; k < 592; ++k) assert(patches[p * 592 + k] == 0.0f);
    }

    std::vector<int32_t> ph, pw;
    build_pos_hw(3, 2, ph, pw);
    const int exp_h[] = {0, 0, 0, 1, 1, 1};
    const int exp_w[] = {0, 1, 2, 0, 1, 2};
    for (int i = 0; i < 6; ++i) {
        assert(ph[i] == exp_h[i] && pw[i] == exp_w[i]);
    }
    std::puts("[PASS] resize_bicubic_opencv, extract_patches, build_pos_hw");
}

void test_gguf_parser() {
    std::string path = "/tmp/test_nano_vis_preproc_" + std::to_string(getpid()) + ".gguf";
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    write_u32(buf, 3);  // version
    write_u64(buf, 4);  // n_tensors
    write_u64(buf, 11); // n_kv

    write_kv_str(buf, "general.architecture", "clip");
    write_kv_str(buf, "clip.projector_type", "pixtral");
    write_kv_u32(buf, "clip.vision.embedding_length", 64);
    write_kv_u32(buf, "clip.vision.feed_forward_length", 96);
    write_kv_u32(buf, "clip.vision.block_count", 2);
    write_kv_u32(buf, "clip.vision.attention.head_count", 4);
    write_kv_u32(buf, "clip.vision.patch_size", 14);
    write_kv_u32(buf, "clip.vision.spatial_merge_size", 2);
    write_kv_f32(buf, "clip.rope.freq_base", 10000.0f);
    write_kv_bool(buf, "clip.use_silu", true);
    write_kv_f32_arr(buf, "clip.vision.image_mean", {0.1f, 0.2f, 0.3f});

    // Tensor infos: F32 (32), F16 (32), BF16 (32), Q8_0 (32)
    auto add_info = [&](const std::string& name, uint64_t ne0, uint32_t type, uint64_t off) {
        write_str(buf, name);
        write_u32(buf, 1);
        write_u64(buf, ne0);
        write_u32(buf, type);
        write_u64(buf, off);
    };
    add_info("t_f32",  32, 0,  0);
    add_info("t_f16",  32, 1,  128);
    add_info("t_bf16", 32, 30, 192);
    add_info("t_q8",   32, 8,  256);

    while (buf.size() % 32 != 0) buf.push_back(0);
    size_t data_start = buf.size();
    buf.resize(data_start + 256 + 34, 0);

    for (int i = 0; i < 32; ++i) {
        float val = static_cast<float>(i - 10) * 0.25f;
        std::memcpy(buf.data() + data_start + i * 4, &val, 4);
        uint16_t h = f32_to_f16_simple(val);
        std::memcpy(buf.data() + data_start + 128 + i * 2, &h, 2);
        uint16_t b = f32_to_bf16(val);
        std::memcpy(buf.data() + data_start + 192 + i * 2, &b, 2);
        buf[data_start + 256 + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 10));
    }
    uint16_t qd = f32_to_f16_simple(0.25f);
    std::memcpy(buf.data() + data_start + 256, &qd, 2);

    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    NanoMmprojGguf gguf;
    gguf.open(path);
    assert(gguf.hparams.projector_type == "pixtral");
    assert(gguf.hparams.n_embd == 64 && gguf.hparams.n_ff == 96);
    assert(gguf.hparams.n_layer == 2 && gguf.hparams.n_head == 4);
    assert(gguf.hparams.spatial_merge_size == 2);
    check_near(gguf.hparams.image_mean[1], 0.2f, 1e-6f, "mean[1]");

    auto vf32  = gguf.dequant_f32("t_f32");
    auto vf16  = gguf.dequant_f32("t_f16");
    auto vbf16 = gguf.dequant_f32("t_bf16");
    auto vq8   = gguf.dequant_f32("t_q8");
    for (int i = 0; i < 32; ++i) {
        float exp = static_cast<float>(i - 10) * 0.25f;
        check_near(vf32[i], exp, 1e-6f, "gguf f32");
        check_near(vf16[i], exp, 1e-3f, "gguf f16");
        check_near(vbf16[i], exp, 1e-2f, "gguf bf16");
        check_near(vq8[i], exp, 1e-5f, "gguf q8");
    }
    std::remove(path.c_str());
    std::puts("[PASS] NanoMmprojGguf parser (F32/F16/BF16/Q8_0)");
}

} // namespace

int main() {
    test_numeric_helpers();
    test_target_sizes();
    test_resize_and_patches();
    test_gguf_parser();
    std::puts("ALL nano_vision_preproc tests PASSED");
    return 0;
}
