#pragma once

#include "kernels/glimmer.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace scoria::glimmer {

// Graph nodes retain their launch arguments. Publish the changing position
// and branch paths in stream order, before capture or replay.
static __global__ void set_step(GraphStep* dst, GraphStep value) {
    *dst = value;
}

class StepGraph {
    hipGraphExec_t exec = nullptr;
    GraphStep* step = nullptr;
    bool enabled = false;

    // Only fall back before launch. Retrying a failed replay could
    // apply a partially executed update twice.
    bool unsupported(hipError_t code) {
        if (code != hipErrorNotSupported && code != hipErrorStreamCaptureUnsupported) return false;
        enabled = false;
        (void)hipGetLastError();
        std::fprintf(stderr, "Glimmer disabling HIP graph: %s\n", hipGetErrorString(code));
        return true;
    }

    static void check(hipError_t code) {
        if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
    }
public:
    explicit StepGraph(const char* stage) {
        const char* mode = std::getenv("SCORIA_GLIMMER_GRAPH");
        enabled = !mode || !std::strcmp(mode, "both") || !std::strcmp(mode, stage);
    }
    StepGraph(const StepGraph&) = delete;
    StepGraph& operator=(const StepGraph&) = delete;
    ~StepGraph() { clear(); }
    void clear() {
        if (exec) (void)hipGraphExecDestroy(exec);
        if (step) (void)hipFree(step);
        exec = nullptr;
        step = nullptr;
    }
    bool active() const { return enabled; }
    void invalidate() {
        if (exec) check(hipGraphExecDestroy(exec));
        exec = nullptr;
    }
    template<class F>
    void run(hipStream_t stream, GraphStep value, F&& enqueue) {
        if (!step) check(hipMalloc(&step, sizeof(GraphStep)));
        set_step<<<1, 1, 0, stream>>>(step, value);
        check(hipGetLastError());
        if (!exec) {
            hipGraph_t graph = nullptr;
            const auto begin = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
            if (unsupported(begin)) return enqueue(nullptr);
            check(begin);
            try {
                enqueue(step);
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            check(hipStreamEndCapture(stream, &graph));
            const auto status = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            if (unsupported(status)) return enqueue(nullptr);
            check(status);
        }
        check(hipGraphLaunch(exec, stream));
    }
};

} // namespace scoria::glimmer
