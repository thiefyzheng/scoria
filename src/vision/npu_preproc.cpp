// Expose the same GGUF reader and image geometry as the native encoders to the OpenVINO worker.
#include "../glimmer_vision_preproc.h"
#include "../nano_vision_preproc.h"
#include <memory>

namespace {
namespace nv = scoria::nano_vis;
namespace gv = scoria::glimmer_vis;
thread_local std::string error;
struct Projector {
    nv::NanoMmprojGguf nano;
    gv::GlimmerMmprojGguf glimmer;
    bool pixtral;
    int last_x = 0, last_y = 0;
    std::vector<float> buffer;
    std::vector<float> position;
    gv::GlimmerPerms perm;
};
} // namespace
extern "C" const char *npu_error() { return error.c_str(); }
extern "C" void npu_free(Projector *p) { delete p; }
extern "C" Projector *npu_open(const char *path, bool pixtral, float *info) {
    try {
        auto p = std::make_unique<Projector>();
        p->pixtral = pixtral;
        if (pixtral) {
            p->nano.open(path);
            auto &h = p->nano.hparams;
            if (h.n_layer != 30 || h.n_embd != 2048 || h.n_head != 16 || h.patch_size != 14 ||
                h.spatial_merge_size != 2 || !h.use_silu)
                throw std::runtime_error("Unsupported Nano projector");
            info[0] = h.layer_norm_eps;
            info[1] = h.rope_theta;
            info[2] = h.swiglu_clamp;
        } else {
            p->glimmer.open(path);
            auto &h = p->glimmer.hparams;
            if (h.n_layer != 50 || h.n_embd != 1536 || h.n_head != 16 || h.patch_size != 14 ||
                h.spatial_merge_size != 2 || h.sparse_factor <= 0)
                throw std::runtime_error("Unsupported Glimmer projector");
            info[0] = h.layer_norm_eps;
            info[1] = h.rope_theta;
            info[2] = h.sparse_factor;
        }
        return p.release();
    } catch (const std::exception &e) {
        error = e.what();
        return nullptr;
    }
}
extern "C" const float *npu_weight(Projector *p, const char *name, int64_t *size) {
    try {
        *size = 0;
        if (p->pixtral ? !p->nano.has(name) : !p->glimmer.tensors.count(name))
            return nullptr;
        p->buffer = p->pixtral ? p->nano.dequant_f32(name) : p->glimmer.dequant_f32(name);
        *size = p->buffer.size();
        return p->buffer.data();
    } catch (const std::exception &e) {
        *size = -1;
        error = e.what();
        return nullptr;
    }
}
extern "C" const float *npu_patches(Projector *p, int w, int h, const uint8_t *rgb, int *grid) {
    try {
        if (w <= 0 || h <= 0)
            throw std::runtime_error("Invalid image dimensions");
        if (p->pixtral) {
            auto &hp = p->nano.hparams;
            auto size = nv::pixtral_target_size(w, h, hp);
            int x = grid[0] = size.width / 14, y = grid[1] = size.height / 14;
            std::vector<float> image(x * y * 588);
            nv::resize_bicubic_opencv(rgb, w, h, size.width, size.height, image.data(), hp.image_mean,
                                      hp.image_std);
            p->buffer.resize(image.size());
            nv::extract_patches(image.data(), x, y, 14, 588, p->buffer.data());
        } else {
            auto &hp = p->glimmer.hparams;
            auto size = gv::muse_glimmer_grid_size(w, h, 28, hp.max_tokens);
            int x = grid[0] = size.width / 14, y = grid[1] = size.height / 14;
            std::vector<float> image(x * y * 588);
            gv::lanczos3_resize_rgb(rgb, w, h, size.width, size.height, image.data(), hp.image_mean,
                                    hp.image_std);
            p->buffer.resize(image.size());
            gv::extract_patches_padded(image.data(), x, y, 14, 588, p->buffer.data());
            if (p->last_x != x || p->last_y != y) {
                auto pos = p->glimmer.dequant_f32("v.position_embd.weight");
                int side = std::lround(std::sqrt(pos.size() / 1536.0));
                if (side <= 0 || pos.size() != size_t(side * side * 1536))
                    throw std::runtime_error("Invalid position grid");
                p->perm = gv::build_glimmer_perms(x, y, side, 2);
                p->position.resize(x * y * 1536);
                gv::resize_pos_embd_glimmer(pos.data(), 1536, x, y, p->position.data(), side);
                p->last_x = x;
                p->last_y = y;
            }
            grid[2] = p->perm.sp_slens.size();
        }
        return p->buffer.data();
    } catch (const std::exception &e) {
        error = e.what();
        return nullptr;
    }
}
extern "C" void npu_positions(Projector *p, float *pos, int32_t *ids) {
    std::copy(p->position.begin(), p->position.end(), pos);
    auto &a = p->perm;
    for (auto v : {&a.sp_perm, &a.ds_in_sp, &a.pos_w, &a.pos_h, &a.sp_slens})
        ids = std::copy(v->begin(), v->end(), ids);
}
