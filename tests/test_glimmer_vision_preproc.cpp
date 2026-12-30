// Pure-CPU unit tests for Muse Glimmer 1.5 vision preprocessing and GGUF mmproj parser.
// Must never touch CUDA or HIP.
#include "glimmer_vision_preproc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace scoria::glimmer_vis;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static bool near(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

static void test_grid_size() {
    auto s1 = muse_glimmer_grid_size(896, 896, 28, 1024);
    check(s1.width == 896 && s1.height == 896, "896x896 grid");
    auto s2 = muse_glimmer_grid_size(1920, 1080, 28, 1024);
    check(s2.width % 28 == 0 && s2.height % 28 == 0, "1920x1080 multiple of 28");
    check((s2.width / 28) * (s2.height / 28) <= 1024, "1920x1080 under max_tokens");
    auto s3 = muse_glimmer_grid_size(200, 300, 28, 1024);
    check(s3.width % 28 == 0 && s3.height % 28 == 0 && s3.width > 0 && s3.height > 0, "200x300 grid");
    auto s4 = muse_glimmer_grid_size(4096, 256, 28, 1024);
    check((s4.width / 28) * (s4.height / 28) <= 1024, "4096x256 under max_tokens");
    std::printf("PASS test_grid_size\n");
}

static void test_lanczos3_resize() {
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};

    // Solid color stays constant through resize and normalizes to expected values.
    const int sw = 17, sh = 13, dw = 28, dh = 28;
    std::vector<uint8_t> solid(sw * sh * 3);
    for (int i = 0; i < sw * sh; ++i) {
        solid[i * 3 + 0] = 0;
        solid[i * 3 + 1] = 128;
        solid[i * 3 + 2] = 255;
    }
    std::vector<float> out(3 * dw * dh);
    lanczos3_resize_rgb(solid.data(), sw, sh, dw, dh, out.data(), mean, stdv);
    const size_t plane = dw * dh;
    check(near(out[0], -1.0f, 1e-4f), "solid R");
    check(near(out[plane], (128.0f / 255.0f - 0.5f) / 0.5f, 0.01f), "solid G");
    check(near(out[2 * plane], 1.0f, 1e-4f), "solid B");

    // Identity resize preserves exact pixel values in planar CHW order.
    std::vector<uint8_t> grad(4 * 3 * 3);
    for (int i = 0; i < 4 * 3 * 3; ++i) grad[i] = static_cast<uint8_t>((i * 19) & 255);
    std::vector<float> out_id(3 * 4 * 3);
    lanczos3_resize_rgb(grad.data(), 4, 3, 4, 3, out_id.data(), mean, stdv);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 4; ++x) {
            for (int c = 0; c < 3; ++c) {
                float expected = (static_cast<float>(grad[(y * 4 + x) * 3 + c]) / 255.0f - 0.5f) / 0.5f;
                check(near(out_id[c * 12 + y * 4 + x], expected, 1e-6f), "identity CHW");
            }
        }
    }
    std::printf("PASS test_lanczos3_resize\n");
}

static void test_extract_patches() {
    const int gw = 2, gh = 2, ps = 14, k_pad = 608;
    const int W = gw * ps, H = gh * ps;
    std::vector<float> img(3 * W * H);
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                img[c * W * H + y * W + x] = static_cast<float>(c * 10000 + y * 100 + x);
            }
        }
    }
    std::vector<float> out(gw * gh * k_pad, -1.0f);
    extract_patches_padded(img.data(), gw, gh, ps, k_pad, out.data());
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            const float* row = out.data() + (gy * gw + gx) * k_pad;
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < ps; ++py) {
                    for (int px = 0; px < ps; ++px) {
                        float expected = static_cast<float>(c * 10000 + (gy * ps + py) * 100 + (gx * ps + px));
                        check(near(row[c * 196 + py * 14 + px], expected, 1e-6f), "patch layout");
                    }
                }
            }
            for (int k = 588; k < k_pad; ++k) {
                check(row[k] == 0.0f, "patch zero padding");
            }
        }
    }
    std::printf("PASS test_extract_patches\n");
}

static void test_pos_embd_and_perms() {
    // 32x32 pos_embd identity at 32x32 (still height/width swapped matching muse-glimmer.cpp)
    constexpr int side = 32, d = 4;
    std::vector<float> pos(side * side * d);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            pos[(y * side + x) * d + 0] = static_cast<float>(x);
            pos[(y * side + x) * d + 1] = static_cast<float>(y);
            pos[(y * side + x) * d + 2] = static_cast<float>(y * 100 + x);
            pos[(y * side + x) * d + 3] = 1.0f;
        }
    }
    std::vector<float> out_sq(side * side * d);
    resize_pos_embd_glimmer(pos.data(), d, 32, 32, out_sq.data(), side);
    for (int i1 = 0; i1 < 32; ++i1) {
        for (int i0 = 0; i0 < 32; ++i0) {
            const float* r = out_sq.data() + (i1 * 32 + i0) * d;
            check(near(r[0], static_cast<float>(i0), 1e-5f), "pos sq x");
            check(near(r[1], static_cast<float>(i1), 1e-5f), "pos sq y");
        }
    }

    // Non-square check: grid_w=4, grid_h=2 -> t = i1*2 + i0, sf0=2/32, sf1=4/32
    std::vector<float> out_rect(4 * 2 * d);
    resize_pos_embd_glimmer(pos.data(), d, 4, 2, out_rect.data(), side);
    // At i0=0, i1=0: x = 0.5*16 - 0.5 = 7.5, y = 0.5*8 - 0.5 = 3.5
    check(near(out_rect[0], 7.5f, 1e-4f), "pos rect swapped x");
    check(near(out_rect[1], 3.5f, 1e-4f), "pos rect swapped y");

    // Multi-window perms: grid_w=40, grid_h=20, win=32, ds=2
    auto p = build_glimmer_perms(40, 20, 32, 2);
    check(p.n_tok == 800 && p.n_out == 200, "perms sizes");
    check(p.sp_slens.size() == 2 && p.sp_slens[0] == 20 * 32 && p.sp_slens[1] == 20 * 8, "window slens");
    int sum = 0;
    for (int s : p.sp_slens) sum += s;
    check(sum == p.n_tok, "slens sum");
    for (int i = 0; i < p.n_tok; ++i) {
        int orig = p.sp_perm[i];
        check(p.inv_perm[orig] == i, "inv_perm bijective");
        check(p.pos_w[i] == (orig % 40) + 1 && p.pos_h[i] == (orig / 40) + 1, "1-indexed pos_w/pos_h");
    }
    for (int k = 0; k < p.n_tok; ++k) {
        check(p.ds_in_sp[k] == p.inv_perm[p.ds_perm[k]], "ds_in_sp");
        check(p.sp_perm[p.ds_in_sp[k]] == p.ds_perm[k], "ds_in_sp roundtrip");
    }
    std::printf("PASS test_pos_embd_and_perms\n");
}

static void test_q8_0_dequant() {
    uint8_t blk[34] = {};
    // f16 0.5 = 0x3800
    uint16_t scale = 0x3800u;
    std::memcpy(blk, &scale, 2);
    for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    float dst[32];
    dequant_q8_0_row(blk, 32, dst);
    for (int i = 0; i < 32; ++i) {
        check(near(dst[i], static_cast<float>(i - 16) * 0.5f, 1e-6f), "q8_0 dequant");
    }
    std::printf("PASS test_q8_0_dequant\n");
}

static void test_real_mmproj_if_present() {
    const std::string path = "/home/weizhenghuang/qwen4/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf";
    if (!std::filesystem::exists(path)) {
        std::printf("SKIP test_real_mmproj_if_present (file absent)\n");
        return;
    }
    GlimmerMmprojGguf gguf;
    gguf.open(path);
    const auto& hp = gguf.hparams;
    check(hp.arch == "clip", "mmproj arch");
    check(hp.projector_type == "muse-glimmer-1.5", "mmproj projector_type");
    check(hp.n_embd == 1536 && hp.n_ff == 8960 && hp.n_layer == 50 && hp.n_head == 16, "mmproj dims");
    check(hp.patch_size == 14 && hp.spatial_merge_size == 2 && hp.projection_dim == 6656, "mmproj patch/proj");
    check(gguf.tensors.size() == 810, "mmproj tensor count");

    auto pos = gguf.dequant_f32("v.position_embd.weight");
    check(pos.size() == 1536u * 1024u, "position_embd size");
    for (size_t i = 0; i < pos.size(); i += 1023) check(std::isfinite(pos[i]), "position_embd finite");

    const auto& q0 = gguf.require("v.blk.0.attn_q.weight");
    check(q0.type == 8 && q0.ne.size() == 2 && q0.ne[0] == 1536 && q0.ne[1] == 1536, "blk0 q weight meta");
    std::vector<float> row(1536);
    gguf.dequant_row_f32(q0, 0, row.data());
    double l2 = 0.0;
    for (float v : row) {
        check(std::isfinite(v), "blk0 q row finite");
        l2 += static_cast<double>(v) * v;
    }
    check(l2 > 0.0, "blk0 q row non-zero");

    const auto& mm2 = gguf.require("mm.2.weight");
    check(mm2.ne.size() == 2 && mm2.ne[0] == 4096 && mm2.ne[1] == 6656, "mm.2 shape");
    std::printf("PASS test_real_mmproj_if_present (tensors=%zu, blk0_q_r0_l2=%.4f)\n",
                gguf.tensors.size(), std::sqrt(l2));
}

int main() {
    test_grid_size();
    test_lanczos3_resize();
    test_extract_patches();
    test_pos_embd_and_perms();
    test_q8_0_dequant();
    test_real_mmproj_if_present();
    std::printf("ALL glimmer_vision_preproc tests passed.\n");
    return 0;
}
