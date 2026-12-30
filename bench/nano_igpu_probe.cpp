// Standalone Intel Arc 140T iGPU (Vulkan zero-copy unified host memory) MXFP4 MoE probe.
// Measures exact parity and end-to-end submit+fence latency vs. 14T Arrow Lake-P AVX2 CPU.
#include <vulkan/vulkan.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" {
void nano_ref_moe_fp32(const uint8_t* up_bank, const uint8_t* down_bank,
                       const float* latent, const int* expert_ids,
                       const float* expert_weights, int k_exp, float* out);
void nano_cpu_moe_avx2(const uint8_t* up_bank, const uint8_t* down_bank,
                       const float* latent, const int* expert_ids,
                       const float* expert_wts, int M, int k_exp, int n_threads,
                       float* scratch_h, float* out);
}

namespace {

#define VKCK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) \
    throw std::runtime_error(std::string("Vulkan ") + #x + " failed: " + std::to_string((int)r_)); } while (0)

constexpr size_t kHidden = 768;
constexpr size_t kInter = 4096;
constexpr size_t kExperts = 512;
constexpr size_t kKexp = 10;
constexpr size_t kMaxM = 8;
constexpr size_t kExpBytes = 4096ull * 768ull / 32ull * 17ull;
constexpr size_t kLayerBlocks = 4096ull * 768ull / 32ull * 512ull; // 50,331,648
constexpr size_t kCodesBytes = kLayerBlocks * 16ull;               // 768 MiB
constexpr size_t kScalesBytes = kLayerBlocks;                      //  48 MiB
constexpr size_t kLayerTensorBytes = kExpBytes * kExperts;         // 855,638,016 B

struct MmapFile {
    int fd = -1;
    uint8_t* data = nullptr;
    size_t len = 0;
    explicit MmapFile(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        len = (size_t)st.st_size;
        void* p = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        data = (uint8_t*)p;
    }
    ~MmapFile() { if (data) munmap(data, len); if (fd >= 0) close(fd); }
};

struct BufReader {
    const uint8_t* p;
    const uint8_t* end;
    template <class T> T read() {
        T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string read_str() {
        uint64_t n = read<uint64_t>();
        std::string s((const char*)p, (size_t)n); p += n; return s;
    }
    void skip_val(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: p += 1; break;
            case 2: case 3: p += 2; break;
            case 4: case 5: case 6: p += 4; break;
            case 10: case 11: case 12: p += 8; break;
            case 8: (void)read_str(); break;
            case 9: { uint32_t et = read<uint32_t>(); uint64_t c = read<uint64_t>(); for (uint64_t i = 0; i < c; ++i) skip_val(et); break; }
            default: throw std::runtime_error("unsupported kv type");
        }
    }
};

struct TensorView { std::string name; std::vector<uint64_t> ne; uint32_t type = 0; const uint8_t* data = nullptr; size_t nbytes = 0; };

void parse_gguf_shard(const MmapFile& f, std::map<std::string, TensorView>& out) {
    BufReader br{f.data, f.data + f.len};
    br.p += 4;
    uint32_t ver = br.read<uint32_t>();
    if (ver != 3) throw std::runtime_error("expected GGUF v3");
    uint64_t nt = br.read<uint64_t>(), nkv = br.read<uint64_t>(), align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = br.read_str(); uint32_t vt = br.read<uint32_t>();
        if (k == "general.alignment" && (vt == 4 || vt == 10))
            align = (vt == 4) ? br.read<uint32_t>() : br.read<uint64_t>();
        else br.skip_val(vt);
    }
    struct RI { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t off; };
    std::vector<RI> infos;
    for (uint64_t i = 0; i < nt; ++i) {
        RI ri; ri.name = br.read_str(); uint32_t nd = br.read<uint32_t>();
        ri.ne.resize(nd); for (uint32_t d = 0; d < nd; ++d) ri.ne[d] = br.read<uint64_t>();
        ri.type = br.read<uint32_t>(); ri.off = br.read<uint64_t>();
        infos.push_back(std::move(ri));
    }
    size_t data_off = ((size_t)(br.p - f.data) + align - 1) / align * align;
    for (auto& ri : infos) {
        if (ri.type != 39) continue;
        uint64_t nelem = 1; for (auto d : ri.ne) nelem *= d;
        out[ri.name] = TensorView{ri.name, ri.ne, ri.type, f.data + data_off + ri.off, (size_t)(nelem / 32) * 17};
    }
}

std::vector<uint32_t> load_spv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open spv: " + path);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> buf(sz / 4);
    f.read((char*)buf.data(), sz);
    return buf;
}

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    throw std::runtime_error("no matching Vulkan memory type");
}

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* map = nullptr;
    size_t size = 0;
};

VkBuf make_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, size_t sz, VkMemoryPropertyFlags flags) {
    VkBuf b; b.size = sz;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VKCK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, flags);
    VKCK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VKCK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VKCK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.map));
    return b;
}

void destroy_buf(VkDevice dev, VkBuf& b) {
    if (b.map) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    size_t idx = (size_t)std::clamp(p * (double)(v.size() - 1), 0.0, (double)(v.size() - 1));
    return v[idx];
}

double rel_l2(const float* a, const float* b, size_t n, float& max_abs) {
    double num = 0.0, den = 0.0; max_abs = 0.f;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d; den += (double)b[i] * (double)b[i];
        max_abs = std::max(max_abs, (float)std::abs(d));
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

void fill_random_step(std::mt19937& rng, int M, int k_exp, std::vector<int>& ids, std::vector<float>& wts) {
    std::uniform_int_distribution<int> ed(0, (int)kExperts - 1);
    std::uniform_real_distribution<float> wd(0.2f, 1.0f);
    ids.resize(M * k_exp); wts.resize(M * k_exp);
    for (int t = 0; t < M; ++t) {
        float sum = 0.f;
        for (int j = 0; j < k_exp; ++j) {
            int c; bool dup;
            do { c = ed(rng); dup = false; for (int q = 0; q < j; ++q) if (ids[t * k_exp + q] == c) dup = true; } while (dup);
            ids[t * k_exp + j] = c; float w = wd(rng); wts[t * k_exp + j] = w; sum += w;
        }
        for (int j = 0; j < k_exp; ++j) wts[t * k_exp + j] *= 3.16f / sum;
    }
}

void repack_soa(const uint8_t* src, uint8_t* dst_c, uint8_t* dst_s) {
    #pragma omp parallel for schedule(static)
    for (size_t b = 0; b < kLayerBlocks; ++b) {
        const uint8_t* s = src + b * 17;
        dst_s[b] = s[0];
        std::memcpy(dst_c + b * 16, s + 1, 16);
    }
}

}  // namespace

int main() try {
    using clk = std::chrono::steady_clock;
    auto us_since = [](auto t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); };

    // 1. Create Vulkan instance & pick Intel integrated GPU specifically
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VKCK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t ndev = 0;
    VKCK(vkEnumeratePhysicalDevices(inst, &ndev, nullptr));
    std::vector<VkPhysicalDevice> devs(ndev);
    VKCK(vkEnumeratePhysicalDevices(inst, &ndev, devs.data()));

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    for (auto d : devs) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
            std::string(p.deviceName).find("Intel") != std::string::npos) {
            pd = d; props = p; break;
        }
    }
    if (pd == VK_NULL_HANDLE) throw std::runtime_error("Intel integrated GPU not found in Vulkan");

    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sg;
    vkGetPhysicalDeviceProperties2(pd, &p2);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    printf("=== Intel iGPU Vulkan MXFP4 Probe ===\n");
    printf("Device: %s | subgroupSize=%u | heap0=%.2f GiB\n",
           props.deviceName, sg.subgroupSize, mp.memoryHeaps[0].size / 1073741824.0);

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
    uint32_t qfi = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    if (qfi == UINT32_MAX) throw std::runtime_error("no compute queue");

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &qprio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    VKCK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfi, 0, &q);

    // 2. Load real blk.3 MXFP4 weights into zero-copy HOST_VISIBLE | HOST_COHERENT Vulkan buffers
    const std::string gpath = "/home/weizhenghuang/qwen4/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/"
                              "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf";
    MmapFile gguf(gpath);
    std::map<std::string, TensorView> tensors;
    parse_gguf_shard(gguf, tensors);
    const auto& tu = tensors.at("blk.3.ffn_up_exps.weight");
    const auto& td = tensors.at("blk.3.ffn_down_exps.weight");

    VkMemoryPropertyFlags host_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto b_up_c = make_buf(dev, mp, kCodesBytes, host_coh);
    auto b_up_s = make_buf(dev, mp, kScalesBytes, host_coh);
    auto b_dn_c = make_buf(dev, mp, kCodesBytes, host_coh);
    auto b_dn_s = make_buf(dev, mp, kScalesBytes, host_coh);
    auto b_x    = make_buf(dev, mp, kMaxM * kHidden * sizeof(float), host_coh);
    auto b_ids  = make_buf(dev, mp, kMaxM * kKexp * sizeof(int), host_coh);
    auto b_wts  = make_buf(dev, mp, kMaxM * kKexp * sizeof(float), host_coh);
    auto b_h    = make_buf(dev, mp, kMaxM * kKexp * kInter * sizeof(float), host_coh);
    auto b_part = make_buf(dev, mp, kMaxM * kKexp * kHidden * sizeof(float), host_coh);
    auto b_out  = make_buf(dev, mp, kMaxM * kHidden * sizeof(float), host_coh);

    auto t0_rep = clk::now();
    repack_soa(tu.data, (uint8_t*)b_up_c.map, (uint8_t*)b_up_s.map);
    repack_soa(td.data, (uint8_t*)b_dn_c.map, (uint8_t*)b_dn_s.map);
    printf("[OK] Repacked blk.3 (1.594 GiB) into zero-copy unified host memory in %.0f ms\n", us_since(t0_rep) / 1000.0);

    // 3. Create pipelines
    auto mk_pipe = [&](const std::string& spv_path, uint32_t n_bind, uint32_t pc_bytes,
                       VkDescriptorSetLayout& dsl, VkPipelineLayout& pl, VkPipeline& pipe, VkShaderModule& sm) {
        auto code = load_spv(spv_path);
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = code.size() * 4; smi.pCode = code.data();
        VKCK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
        std::vector<VkDescriptorSetLayoutBinding> binds(n_bind);
        for (uint32_t i = 0; i < n_bind; ++i) {
            binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = n_bind; dslci.pBindings = binds.data();
        VKCK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &dsl; plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        VKCK(vkCreatePipelineLayout(dev, &plci, nullptr, &pl));
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
        cpci.layout = pl;
        VKCK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));
    };

    VkDescriptorSetLayout dsl_up, dsl_dn, dsl_rd;
    VkPipelineLayout pl_up, pl_dn, pl_rd;
    VkPipeline pipe_up, pipe_dn, pipe_rd;
    VkShaderModule sm_up, sm_dn, sm_rd;
    mk_pipe("/tmp/igpu_up.spv", 5, 4, dsl_up, pl_up, pipe_up, sm_up);
    mk_pipe("/tmp/igpu_down.spv", 6, 4, dsl_dn, pl_dn, pipe_dn, sm_dn);
    mk_pipe("/tmp/igpu_reduce.spv", 2, 8, dsl_rd, pl_rd, pipe_rd, sm_rd);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 3; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp;
    VKCK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dp));
    VkDescriptorSetLayout dsls[3] = {dsl_up, dsl_dn, dsl_rd};
    VkDescriptorSet dsets[3];
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 3; dsai.pSetLayouts = dsls;
    VKCK(vkAllocateDescriptorSets(dev, &dsai, dsets));

    auto write_ds = [&](VkDescriptorSet ds, const std::vector<VkBuf*>& bufs) {
        std::vector<VkDescriptorBufferInfo> bis(bufs.size());
        std::vector<VkWriteDescriptorSet> ws(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            bis[i] = {bufs[i]->buf, 0, bufs[i]->size};
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t)i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)ws.size(), ws.data(), 0, nullptr);
    };
    write_ds(dsets[0], {&b_up_c, &b_up_s, &b_x, &b_ids, &b_h});
    write_ds(dsets[1], {&b_dn_c, &b_dn_s, &b_h, &b_ids, &b_wts, &b_part});
    write_ds(dsets[2], {&b_part, &b_out});

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qfi; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool;
    VKCK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VKCK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VKCK(vkCreateFence(dev, &fci, nullptr, &fence));

    auto record_and_run = [&](int M, int k_exp, bool record_only = false) {
        if (!record_only) {
            VKCK(vkResetCommandBuffer(cb, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VKCK(vkBeginCommandBuffer(cb, &bi));
            int slots = M * k_exp;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_up);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_up, 0, 1, &dsets[0], 0, nullptr);
            vkCmdPushConstants(cb, pl_up, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &k_exp);
            vkCmdDispatch(cb, 4096 / 32, (uint32_t)slots, 1);

            VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_dn);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_dn, 0, 1, &dsets[1], 0, nullptr);
            vkCmdPushConstants(cb, pl_dn, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &k_exp);
            vkCmdDispatch(cb, 768 / 16, (uint32_t)slots, 1);

            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);

            int pc[2] = {M, k_exp};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rd);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_rd, 0, 1, &dsets[2], 0, nullptr);
            vkCmdPushConstants(cb, pl_rd, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
            vkCmdDispatch(cb, 768 / 256, (uint32_t)M, 1);
            VKCK(vkEndCommandBuffer(cb));
        }
        VKCK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VKCK(vkQueueSubmit(q, 1, &si, fence));
        VKCK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    };

    // 4. Parity test
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> lat(kMaxM * kHidden);
    for (float& v : lat) v = nd(rng);
    for (size_t t = 0; t < kMaxM; ++t) {
        float ss = 0.f; for (size_t i = 0; i < kHidden; ++i) ss += lat[t * kHidden + i] * lat[t * kHidden + i];
        float sc = 1.f / std::sqrt(ss / (float)kHidden + 1e-5f);
        for (size_t i = 0; i < kHidden; ++i) lat[t * kHidden + i] *= sc;
    }
    std::vector<int> ids; std::vector<float> wts;
    fill_random_step(rng, 1, (int)kKexp, ids, wts);
    std::memcpy(b_x.map, lat.data(), kMaxM * kHidden * sizeof(float));
    std::memcpy(b_ids.map, ids.data(), kKexp * sizeof(int));
    std::memcpy(b_wts.map, wts.data(), kKexp * sizeof(float));

    std::vector<float> ref(kHidden);
    nano_ref_moe_fp32(tu.data, td.data, lat.data(), ids.data(), wts.data(), (int)kKexp, ref.data());
    record_and_run(1, (int)kKexp, false);
    float ma = 0.f;
    double r = rel_l2((const float*)b_out.map, ref.data(), kHidden, ma);
    printf("[Parity] Intel iGPU Vulkan vs FP32 scalar ref: max_abs=%.3e rel_l2=%.3e [%s]\n",
           ma, r, r < 1e-4 ? "PASS" : "FAIL");
    if (r >= 1e-4) throw std::runtime_error("iGPU parity failed");

    // 5. Benchmarks
    struct Case { int M; int k; const char* lbl; };
    std::vector<Case> cases = {
        {1, 10, "M=1 k=10 (33.42 MB)"},
        {1,  4, "M=1 k= 4 (13.37 MB)"},
        {1,  3, "M=1 k= 3 (10.03 MB)"},
        {1,  2, "M=1 k= 2 ( 6.68 MB)"},
        {4, 10, "M=4 k=10 (133.7 MB)"},
        {8, 10, "M=8 k=10 (267.4 MB)"},
    };
    const int kWarm = 15, kIters = 80;
    std::vector<std::vector<int>> step_ids(kWarm + kIters);
    std::vector<std::vector<float>> step_wts(kWarm + kIters);
    for (int i = 0; i < kWarm + kIters; ++i) fill_random_step(rng, (int)kMaxM, (int)kKexp, step_ids[i], step_wts[i]);
    std::vector<float> scratch_h(kMaxM * kKexp * kInter), cpu_out(kMaxM * kHidden);

    printf("\nBenchmark (submit+fence, pre-recorded cmdbuf, zero-copy unified host RAM) vs 14T CPU AVX2 v2:\n");
    for (const auto& c : cases) {
        int slots = c.M * c.k;
        double bytes = (double)(slots * 2 * kExpBytes);
        // Record cmdbuf once for this (M, k)
        std::memcpy(b_ids.map, step_ids[0].data(), slots * sizeof(int));
        std::memcpy(b_wts.map, step_wts[0].data(), slots * sizeof(float));
        record_and_run(c.M, c.k, false);

        std::vector<double> t_gpu, t_cpu;
        for (int i = 0; i < kWarm + kIters; ++i) {
            std::memcpy(b_ids.map, step_ids[i].data(), slots * sizeof(int));
            std::memcpy(b_wts.map, step_wts[i].data(), slots * sizeof(float));
            auto t0 = clk::now();
            record_and_run(c.M, c.k, true);
            if (i >= kWarm) t_gpu.push_back(us_since(t0));
        }
        int cit = (c.M == 1) ? 40 : 12;
        for (int i = 0; i < 6 + cit; ++i) {
            auto t0 = clk::now();
            nano_cpu_moe_avx2(tu.data, td.data, lat.data(), step_ids[i].data(), step_wts[i].data(),
                              c.M, c.k, 14, scratch_h.data(), cpu_out.data());
            if (i >= 6) t_cpu.push_back(us_since(t0));
        }
        double gm = percentile(t_gpu, 0.50), gp = percentile(t_gpu, 0.95);
        double cm = percentile(t_cpu, 0.50);
        printf("  %-22s iGPU med %7.1f us p95 %7.1f us (%5.1f GB/s) | CPU-14T %7.1f us (%5.1f GB/s) | iGPU/CPU %.2fx\n",
               c.lbl, gm, gp, bytes / (gm * 1e3), cm, bytes / (cm * 1e3), cm / gm);
    }

    // Cleanup
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cpool, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe_up, nullptr); vkDestroyPipeline(dev, pipe_dn, nullptr); vkDestroyPipeline(dev, pipe_rd, nullptr);
    vkDestroyPipelineLayout(dev, pl_up, nullptr); vkDestroyPipelineLayout(dev, pl_dn, nullptr); vkDestroyPipelineLayout(dev, pl_rd, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl_up, nullptr); vkDestroyDescriptorSetLayout(dev, dsl_dn, nullptr); vkDestroyDescriptorSetLayout(dev, dsl_rd, nullptr);
    vkDestroyShaderModule(dev, sm_up, nullptr); vkDestroyShaderModule(dev, sm_dn, nullptr); vkDestroyShaderModule(dev, sm_rd, nullptr);
    destroy_buf(dev, b_up_c); destroy_buf(dev, b_up_s); destroy_buf(dev, b_dn_c); destroy_buf(dev, b_dn_s);
    destroy_buf(dev, b_x); destroy_buf(dev, b_ids); destroy_buf(dev, b_wts);
    destroy_buf(dev, b_h); destroy_buf(dev, b_part); destroy_buf(dev, b_out);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
