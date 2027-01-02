#include "vulkan.h"
#include <vulkan/vulkan.hpp>
#include <unordered_map>
#include <cstring>
#include <bit>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
constexpr uint32_t shader[] =
#include "intel.inc"
    ;
constexpr uint32_t portable[] =
#include "portable.inc"
    ;
constexpr uint32_t attention_shader[] =
#include "attention.inc"
    ;
constexpr uint32_t moe_intel[] =
#include "nano_moe_intel.inc"
    ;
constexpr uint32_t moe_shader[] =
#include "nano_moe.inc"
    ;
using namespace vk;
struct SharedBuffer {
    Device device;
    UniqueDeviceMemory mem;
    UniqueBuffer buf;
    size_t size = 0;
    void *data = nullptr;
    ~SharedBuffer() {
        if (data)
            device.unmapMemory(*mem);
    }
    void reserve(PhysicalDevice gpu, Device dev, size_t bytes) {
        if (size >= bytes)
            return;
        if (bytes > gpu.getProperties().limits.maxStorageBufferRange)
            throw std::runtime_error(
                "Vision buffer exceeds Vulkan maxStorageBufferRange. Use a smaller image.");
        auto b = dev.createBufferUnique({{}, bytes, BufferUsageFlagBits::eStorageBuffer});
        auto req = dev.getBufferMemoryRequirements(*b);
        auto props = gpu.getMemoryProperties();
        auto flags = MemoryPropertyFlagBits::eHostVisible | MemoryPropertyFlagBits::eHostCoherent;
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < props.memoryTypeCount; i++) {
            auto f = props.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & flags) == flags) {
                type = i;
                if (f & MemoryPropertyFlagBits::eHostCached)
                    break;
            }
        }
        if (type == UINT32_MAX)
            throw std::runtime_error("No coherent Vulkan shared memory");
        auto allocation = dev.allocateMemoryUnique({req.size, type});
        dev.bindBufferMemory(*b, *allocation, 0);
        auto p = dev.mapMemory(*allocation, 0, bytes);
        if (data)
            device.unmapMemory(*mem);
        device = dev;
        buf = std::move(b);
        mem = std::move(allocation);
        data = p;
        size = bytes;
    }
};
} // namespace

struct VulkanVision::Impl {
    UniqueInstance instance;
    PhysicalDevice gpu;
    UniqueDevice dev;
    Queue queue;
    UniqueDescriptorSetLayout layout;
    UniquePipelineLayout pl;
    UniquePipeline pipeline, attn, moe;
    bool simd8 = false;
    UniqueDescriptorPool descriptors;
    DescriptorSet set;
    UniqueCommandPool pool;
    CommandBuffer cmd;
    UniqueFence done;
    SharedBuffer input, output, kv, staging;
    std::unordered_map<const void *, SharedBuffer> weights;

    Impl() {
        ApplicationInfo app("Scoria", 1, nullptr, 0, VK_API_VERSION_1_3);
        instance = createInstanceUnique({{}, &app});
        for (auto d : instance->enumeratePhysicalDevices()) {
            auto p = d.getProperties();
            if (p.deviceType != PhysicalDeviceType::eIntegratedGpu || p.apiVersion < VK_API_VERSION_1_1)
                continue;
            const char *filter = std::getenv("SCORIA_IGPU_NAME");
            if (filter && !std::strstr(p.deviceName, filter))
                continue;
            gpu = d;
            if (p.vendorID == 0x8086)
                break;
        }
        if (!gpu)
            throw std::runtime_error("Integrated Vulkan GPU unavailable");
        uint32_t family = 0;
        auto families = gpu.getQueueFamilyProperties();
        while (family < families.size() && !(families[family].queueFlags & QueueFlagBits::eCompute))
            ++family;
        if (family == families.size())
            throw std::runtime_error("Vulkan compute queue unavailable");
        auto query = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)instance->getProcAddr(
            "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t count = 0;
        auto properties = gpu.getProperties();
        const auto *force = std::getenv("SCORIA_IGPU_PORTABLE");
        const bool portable_only = force && std::strcmp(force, "0") != 0;
        bool extension = false;
        for (auto &e : gpu.enumerateDeviceExtensionProperties())
            if (!std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
                extension = true;
        if (query && extension && properties.apiVersion >= VK_API_VERSION_1_3 &&
            properties.vendorID == 0x8086 && !portable_only)
            query(gpu, &count, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> caps(count);
        for (auto &c : caps)
            c.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        if (count)
            query(gpu, &count, caps.data());
        bool supported = false;
        for (auto &c : caps)
            if (c.scope == VK_SCOPE_SUBGROUP_KHR && c.MSize == 8 && c.NSize == 8 && c.KSize == 16 &&
                c.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && c.BType == c.AType &&
                c.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && c.ResultType == c.CType)
                supported = true;
        if (supported) {
            auto features = gpu.getFeatures2<PhysicalDeviceFeatures2, PhysicalDeviceVulkan11Features,
                                             PhysicalDeviceVulkan12Features, PhysicalDeviceVulkan13Features,
                                             PhysicalDeviceCooperativeMatrixFeaturesKHR>();
            auto props =
                gpu.getProperties2<PhysicalDeviceProperties2, PhysicalDeviceSubgroupSizeControlProperties,
                                   PhysicalDeviceSubgroupProperties>();
            auto &sizes = props.get<PhysicalDeviceSubgroupSizeControlProperties>();
            auto &f12 = features.get<PhysicalDeviceVulkan12Features>();
            auto &f13 = features.get<PhysicalDeviceVulkan13Features>();
            supported = features.get<PhysicalDeviceVulkan11Features>().storageBuffer16BitAccess &&
                        f12.shaderFloat16 && f12.vulkanMemoryModel && f13.subgroupSizeControl &&
                        f13.computeFullSubgroups && f13.maintenance4 &&
                        features.get<PhysicalDeviceCooperativeMatrixFeaturesKHR>().cooperativeMatrix &&
                        sizes.minSubgroupSize <= 8 && sizes.maxSubgroupSize >= 8 &&
                        (sizes.requiredSubgroupSizeStages & ShaderStageFlagBits::eCompute) &&
                        (props.get<PhysicalDeviceSubgroupProperties>().supportedOperations &
                         SubgroupFeatureFlagBits::eArithmetic) &&
                        properties.limits.maxComputeSharedMemorySize >= 26624;
        }
        std::fprintf(stderr, "Vision Vulkan: %s (%s)\n", properties.deviceName.data(),
                     supported ? "Intel cooperative matrices" : "portable tiled compute");
        float priority = 1;
        DeviceQueueCreateInfo q({}, family, 1, &priority);
        PhysicalDeviceCooperativeMatrixFeaturesKHR coop;
        coop.cooperativeMatrix = true;
        PhysicalDeviceVulkan13Features f13;
        f13.subgroupSizeControl = true;
        f13.computeFullSubgroups = true;
        f13.maintenance4 = true;
        f13.pNext = &coop;
        PhysicalDeviceVulkan12Features f12;
        f12.shaderFloat16 = true;
        f12.vulkanMemoryModel = true;
        f12.pNext = &f13;
        PhysicalDeviceVulkan11Features f11;
        f11.storageBuffer16BitAccess = true;
        f11.pNext = &f12;
        const char *ext = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        DeviceCreateInfo dc({}, 1, &q, 0, nullptr, 1, &ext);
        if (supported)
            dc.pNext = &f11;
        else
            dc.enabledExtensionCount = 0;
        dev = gpu.createDeviceUnique(dc);
        queue = dev->getQueue(family, 0);
        constexpr auto storage = DescriptorType::eStorageBuffer;
        constexpr auto compute = ShaderStageFlagBits::eCompute;
        DescriptorSetLayoutBinding bindings[3];
        for (unsigned i = 0; i < 3; i++)
            bindings[i] = DescriptorSetLayoutBinding(i, storage, 1, compute);
        layout = dev->createDescriptorSetLayoutUnique({{}, 3, bindings});
        PushConstantRange pc(compute, 0, 8);
        pl = dev->createPipelineLayoutUnique({{}, 1, &*layout, 1, &pc});
        auto make_pipeline = [&](auto &code) {
            auto module = dev->createShaderModuleUnique({{}, sizeof(code), code});
            PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup(8);
            PipelineShaderStageCreateInfo stage({}, compute, *module, "main");
            if (supported) {
                stage.flags = PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
                stage.pNext = &subgroup;
            }
            return dev->createComputePipelineUnique({}, {{}, stage, *pl}).value;
        };
        simd8 = supported;
        pipeline = supported ? make_pipeline(shader) : make_pipeline(portable);
        if (supported)
            attn = make_pipeline(attention_shader);
        DescriptorPoolSize ds(storage, 3);
        descriptors = dev->createDescriptorPoolUnique({{}, 1, 1, &ds});
        set = dev->allocateDescriptorSets({*descriptors, 1, &*layout}).front();
        pool = dev->createCommandPoolUnique({CommandPoolCreateFlagBits::eResetCommandBuffer, family});
        cmd = dev->allocateCommandBuffers({*pool, CommandBufferLevel::ePrimary, 1}).front();
        done = dev->createFenceUnique({});
    }

    void dispatch(SharedBuffer &weight, uint32_t m, uint32_t n, uint32_t k, bool attention = false, bool experts = false) {
        DescriptorBufferInfo buffers[] = {
            {*input.buf, 0, input.size}, {*weight.buf, 0, weight.size}, {*output.buf, 0, output.size}};
        WriteDescriptorSet write(set, 0, 0, 3, DescriptorType::eStorageBuffer, nullptr, buffers);
        dev->updateDescriptorSets(write, {});
        cmd.begin({CommandBufferUsageFlagBits::eOneTimeSubmit});
        cmd.bindPipeline(PipelineBindPoint::eCompute, experts ? *moe : attention ? *attn : *pipeline);
        cmd.bindDescriptorSets(PipelineBindPoint::eCompute, *pl, 0, set, {});
        uint32_t args[] = {n, k};
        cmd.pushConstants(*pl, ShaderStageFlagBits::eCompute, 0, 8, args);
        if (experts) {
            cmd.dispatch(simd8 ? 256 : 4096, m, 1);
            MemoryBarrier barrier(AccessFlagBits::eShaderWrite, AccessFlagBits::eShaderRead);
            cmd.pipelineBarrier(PipelineStageFlagBits::eComputeShader, PipelineStageFlagBits::eComputeShader,
                                {}, barrier, {}, {});
            args[0] = 1;
            cmd.pushConstants(*pl, ShaderStageFlagBits::eCompute, 0, 8, args);
            cmd.dispatch(simd8 ? 192 : 768, m, 1);
        } else if (attention)
            cmd.dispatch((n + 7) / 8, m, 1);
        else
            cmd.dispatch(n / 32, m / 32, 1);
        cmd.end();
        dev->resetFences(*done);
        queue.submit(SubmitInfo(0, nullptr, nullptr, 1, &cmd), *done);
        if (dev->waitForFences(*done, true, UINT64_MAX) != Result::eSuccess)
            throw std::runtime_error("Vulkan compute dispatch failed");
    }
};

VulkanVision::VulkanVision() : impl(std::make_unique<Impl>()) {}
VulkanVision::~VulkanVision() = default;
void VulkanVision::linear(const float *x, const void *w, bool bf16, float *out, int m, int n, int k,
                          const float *bias, const float *residual, const void *key) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 16 || n % 32)
        throw std::runtime_error("Vulkan vision matrix shape unsupported");
    auto &d = *impl;
    auto &wb = d.weights[key ? key : w];
    if (wb.data && wb.size != size_t(n) * k * 2)
        throw std::runtime_error("Cached projection dimensions changed");
    if (!wb.data) {
        if (!w)
            throw std::runtime_error("Missing Vulkan weight data");
        wb.reserve(d.gpu, *d.dev, size_t(n) * k * 2);
        auto dest = static_cast<_Float16 *>(wb.data);
        if (bf16) {
            auto src = static_cast<const uint16_t *>(w);
            for (size_t i = 0; i < size_t(n) * k; i++)
                dest[i] = _Float16(std::bit_cast<float>(uint32_t(src[i]) << 16));
        } else {
            auto src = static_cast<const float *>(w);
            for (size_t i = 0; i < size_t(n) * k; i++)
                dest[i] = _Float16(src[i]);
        }
    }
    const size_t padded = (m + 31) & ~31;
    d.input.reserve(d.gpu, *d.dev, padded * k * 2);
    d.output.reserve(d.gpu, *d.dev, padded * n * 4);
    auto a = static_cast<_Float16 *>(d.input.data);
    for (size_t i = 0; i < size_t(m) * k; i++)
        a[i] = _Float16(x[i]);
    std::fill(a + size_t(m) * k, a + padded * k, _Float16(0));
    d.dispatch(wb, padded, n, k);
    auto y = static_cast<const float *>(d.output.data);
    for (int r = 0; r < m; r++)
        for (int c = 0; c < n; c++) {
            size_t i = size_t(r) * n + c;
            out[i] = y[i] + (bias ? bias[c] : 0) + (residual ? residual[i] : 0);
        }
}

bool VulkanVision::attention(const float *q, const float *k, const float *v, float *out, int tokens,
                             int heads, int dim) {
    auto &d = *impl;
    if (!d.attn || tokens > 1536 || tokens <= 0 || dim % 16)
        return false;
    size_t count = size_t(tokens) * heads * dim, padded = size_t((tokens + 15) & ~15) * heads * dim;
    d.input.reserve(d.gpu, *d.dev, padded * 2);
    d.kv.reserve(d.gpu, *d.dev, padded * 4);
    d.output.reserve(d.gpu, *d.dev, padded * 4);
    auto pack = [&](const float *src, _Float16 *dst) {
        for (size_t i = 0; i < count; i++)
            dst[i] = _Float16(src[i]);
        std::fill(dst + count, dst + padded, _Float16(0));
    };
    pack(q, static_cast<_Float16 *>(d.input.data));
    pack(k, static_cast<_Float16 *>(d.kv.data));
    pack(v, static_cast<_Float16 *>(d.kv.data) + padded);
    d.dispatch(d.kv, heads, tokens, dim, true);
    std::memcpy(out, d.output.data, count * 4);
    return true;
}

namespace {
thread_local std::string last_error;
}
extern "C" const char *igpu_error() {
    return last_error.c_str();
}
extern "C" VulkanVision *igpu_create() {
    try {
        return new VulkanVision;
    } catch (const std::exception &e) {
        last_error = e.what();
        return nullptr;
    }
}
extern "C" void igpu_free(VulkanVision *d) {
    delete d;
}
extern "C" int igpu_linear(VulkanVision *d, const float *x, const void *w, bool bf16, float *out, int m,
                           int n, int k) {
    try {
        d->linear(x, w, bf16, out, m, n, k);
        return 0;
    } catch (const std::exception &e) {
        last_error = e.what();
        return -1;
    }
}

// Stage only routed misses. Adjacent routes for the same expert share one
// packed GGUF pair. Bound staging independently of model and prompt size.
void VulkanVision::nano_moe(const uint8_t *up, const uint8_t *down, const float *x, const int *ids,
                            const float *weights, const int *routes, int count, int rows, int topk, float *out) {
    auto &d = *impl;
    if (!d.moe) {
        auto module = d.dev->createShaderModuleUnique({{}, d.simd8 ? sizeof(moe_intel) : sizeof(moe_shader),
                                                       d.simd8 ? moe_intel : moe_shader});
        PipelineShaderStageCreateInfo stage({}, ShaderStageFlagBits::eCompute, *module, "main");
        PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup(8);
        if (d.simd8) {
            stage.flags = PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
            stage.pNext = &subgroup;
        }
        d.moe = d.dev->createComputePipelineUnique({}, {{}, stage, *d.pl}).value;
    }
    constexpr size_t bytes = 4096 * 768 / 32 * 17;
    constexpr int batch = 32;
    constexpr int header_floats = 32; // 8 uvec4s for up to 32 group descriptors
    d.staging.reserve(d.gpu, *d.dev, batch * 2 * bytes);
    d.input.reserve(d.gpu, *d.dev, (header_floats + batch * 768) * sizeof(float));
    d.output.reserve(d.gpu, *d.dev, batch * (4096 + 768) * sizeof(float));
    auto *buf = static_cast<uint8_t *>(d.staging.data);
    auto *meta = static_cast<uint32_t *>(d.input.data);
    auto *input = static_cast<float *>(d.input.data) + header_floats;
    std::fill_n(out, rows * 768, 0.f);
    for (int base = 0; base < count; base += batch) {
        int n = std::min(batch, count - base);
        auto route = [&](int i) { return routes ? routes[base + i] : base + i; };
        int slot = -1;
        int n_groups = 0;
        for (int i = 0; i < n;) {
            int e = ids[route(i)];
            if (!i || e != ids[route(i - 1)]) {
                ++slot;
                std::memcpy(buf + 2 * slot * bytes, up + e * bytes, bytes);
                std::memcpy(buf + (2 * slot + 1) * bytes, down + e * bytes, bytes);
            }
            // One shader group reuses each decoded weight for up to four routes.
            int start = i;
            do {
                std::copy_n(x + route(i)/topk*768, 768, input + i*768);
                ++i;
            } while (i < n && i-start < 4 && ids[route(i)] == e);
            meta[n_groups++] = slot | (start << 8) | ((i-start) << 16);
        }
        d.dispatch(d.staging, n_groups, 0, n, false, true);
        auto *parts = static_cast<float *>(d.output.data) + size_t(n) * 4096;
        for (int i = 0; i < n; ++i) {
            int j = route(i);
            for (int k = 0; k < 768; ++k)
                out[size_t(j / topk) * 768 + k] += weights[j] * parts[size_t(i) * 768 + k];
        }
    }
}
