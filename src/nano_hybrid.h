#pragma once
#include "nano_cpu.h"
#include "vision/vulkan.h"
#include <algorithm>
#include <future>
#include <vector>

namespace scoria {

// Routes are sorted by expert. The iGPU shares system bandwidth with the CPU
// and must stage a whole 3.2 MiB expert even for one token. Give it the most
// reused complete groups first, with a hard budget and no singleton copies.
// Return the actual number of routes executed on Vulkan (zero for CPU-only).
inline int nano_hybrid_prefill(VulkanVision& gpu, int percent,
        const uint8_t* up, const uint8_t* down, const float* x, const int* ids,
        const float* weights, const int* routes, int count, int rows, int topk,
        int threads, float* scratch, float* out) {
    constexpr int hidden = 768;
    auto cpu = [&](const int* work, int n) {
        nano_cpu_prefill(up,down,x,ids,weights,work,n,rows,topk,threads,scratch,out);
    };
    const int budget = count * percent / 100;
    struct Group { int first, size; };
    std::vector<Group> groups;
    if (budget >= 2) {
        for (int i=0; i<count;) {
            int end = i+1;
            while (end<count && ids[routes[end]] == ids[routes[i]]) ++end;
            if (end-i >= 2 && end-i <= budget) groups.push_back({i,end-i});
            i = end;
        }
    }
    if (groups.empty()) {
        cpu(routes,count);
        return 0;
    }
    std::sort(groups.begin(),groups.end(),[](Group a, Group b) {
        return a.size != b.size ? a.size > b.size : a.first < b.first;
    });
    std::vector<int> device, host;
    std::vector<unsigned char> selected(count);
    device.reserve(budget);
    for (auto g : groups) {
        if (int(device.size()) + g.size > budget) continue;
        std::fill_n(selected.begin()+g.first,g.size,1);
        device.insert(device.end(),routes+g.first,routes+g.first+g.size);
        if (int(device.size()) == budget) break;
    }
    host.reserve(count-device.size());
    for (int i=0; i<count; ++i) if (!selected[i]) host.push_back(routes[i]);

    // Separate accumulation buffers. A future from launch::async joins even
    // on CPU exceptions, before any referenced staging memory can be reused.
    std::vector<float> partial(size_t(rows)*hidden);
    auto work = std::async(std::launch::async,[&] {
        gpu.nano_moe(up,down,x,ids,weights,device.data(),int(device.size()),rows,topk,partial.data());
    });
    cpu(host.data(),int(host.size()));
    work.get();
    for (size_t i=0; i<partial.size(); ++i) out[i] += partial[i];
    return int(device.size());
}

} // namespace scoria
