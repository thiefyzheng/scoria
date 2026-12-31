// Keep mtmd out of the HIP worker. The HTTP frontend copies each result
// before the next encode, so the adapter owns all native allocations.
#include "mtmd.h"
#include "ggml-backend.h"
#include <memory>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Encoder {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    mtmd::context_ptr ctx;
    int width;
    std::string transient_projector;
    mtmd_context_params params{};
    bool batching = false;
    std::vector<float> rows;
};
thread_local std::string error;
}

extern "C" const char* glimmer_vision_error() { return error.c_str(); }
extern "C" void glimmer_vision_free(Encoder* e) { delete e; }

static Encoder* init(const char* target, const char* projector, bool gpu, int* width, bool xtx) {
    try {
        auto e = std::make_unique<Encoder>();
        auto p = llama_model_default_params();
        p.no_alloc = true;  // Load vocabulary and dimensions without duplicating weights.
        p.load_mode = LLAMA_LOAD_MODE_NONE;
        p.n_gpu_layers = 0;
        e->model.reset(llama_model_load_from_file(target, p));
        if (!e->model) throw std::runtime_error("cannot load Glimmer vocabulary");
        *width = e->width = llama_model_n_embd_inp(e->model.get());
        if (*width <= 0) throw std::runtime_error("missing Glimmer embedding width");
        auto v = mtmd_context_params_default();
        v.n_threads = 8;
        v.warmup = false;
        v.use_gpu = gpu;
        v.device = nullptr;
        if (gpu) {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto d = ggml_backend_dev_get(i);
                std::string desc = ggml_backend_dev_description(d);
                if (desc.find(xtx ? "7900 XTX" : "RTX 5060 Laptop") != std::string::npos) {
                    v.device = d;
                    break;
                }
            }
            if (!v.device) throw std::runtime_error(xtx ? "7900 XTX unavailable in ggml" : "5060M unavailable in the linked ggml backends");
        }
        if (xtx) {
            e->transient_projector = projector;
            e->params = v;
            return e.release();
        }
        e->ctx.reset(mtmd_init_from_file(projector, e->model.get(), v));
        if (!e->ctx || !mtmd_support_vision(e->ctx.get())) throw std::runtime_error("cannot load vision projector");
        return e.release();
    } catch (const std::exception& ex) {
        error = ex.what();
        return nullptr;
    }
}

extern "C" Encoder* glimmer_vision_init(const char* target, const char* projector, bool gpu, int* width) {
    return init(target, projector, gpu, width, false);
}

extern "C" Encoder* glimmer_vision_init_xtx(const char* target, const char* projector, bool gpu, int* width) {
    return init(target, projector, gpu, width, true);
}

// The caller serializes the whole batch. A cache-only request loads nothing.
extern "C" void glimmer_vision_xtx_batch(Encoder* e, bool active) {
    if (!e || e->transient_projector.empty()) return;
    e->batching = active;
    if (!active) e->ctx.reset();
}

extern "C" const float* glimmer_vision_encode(Encoder* e, int w, int h, const unsigned char* rgb, int* n) {
    try {
        // Standalone encodes still drop the projector at function exit.
        mtmd::context_ptr transient;
        auto* ctx = e->ctx.get();
        if (!ctx && !e->transient_projector.empty()) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(e->params.device, &available, &total);
            if (available < (size_t(3) << 30))
                throw std::runtime_error("XTX vision needs 3 GiB free. Reduce context or use CPU vision.");
            transient.reset(mtmd_init_from_file(e->transient_projector.c_str(), e->model.get(), e->params));
            ctx = transient.get();
            if (!ctx || !mtmd_support_vision(ctx)) throw std::runtime_error("cannot load XTX projector");
            if (e->batching) e->ctx = std::move(transient);
        }
        mtmd::bitmap_ptr image(mtmd_bitmap_init(w, h, rgb));
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        mtmd_input_text text{mtmd_default_marker(), std::strlen(mtmd_default_marker()), false, true};
        const mtmd_bitmap* bitmap = image.get();
        if (!bitmap || !chunks || mtmd_tokenize(ctx, chunks.get(), &text, &bitmap, 1))
            throw std::runtime_error("image preprocessing failed");
        e->rows.clear();
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            auto c = mtmd_input_chunks_get(chunks.get(), i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            if (mtmd_encode_chunk(ctx, c)) throw std::runtime_error("image encoding failed");
            const float* data = mtmd_get_output_embd(ctx);
            if (!data) throw std::runtime_error("missing vision output");
            e->rows.insert(e->rows.end(), data, data + mtmd_input_chunk_get_n_tokens(c) * e->width);
        }
        if (e->rows.empty()) throw std::runtime_error("no image tokens");
        *n = e->rows.size() / e->width;
        return e->rows.data();
    } catch (const std::exception& ex) {
        error = ex.what();
        return nullptr;
    }
}
