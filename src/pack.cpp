#include <set>
#include "pack.h"
#include "gguf_loader.h"

#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace scoria {

#define HIPCHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

static constexpr char kMagic[8] = {'S', 'C', 'O', 'R', 'I', 'A', 0, 1};

const Part& Tensor::part(const std::string& p) const {
    auto it = parts.find(p);
    if (it == parts.end()) throw std::runtime_error("tensor " + name + " has no part " + p);
    return it->second;
}

Pack::Pack(const std::string& path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st{};
    fstat(fd_, &st);
    map_len_ = st.st_size;
    void* m = mmap(nullptr, map_len_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
    map_ = static_cast<uint8_t*>(m);
    if (map_len_ >= 4 && std::memcmp(map_, "GGUF", 4) == 0) {
        munmap(map_, map_len_);
        map_ = nullptr;
        ::close(fd_);
        fd_ = -1;
        map_len_ = 0;
        gguf_ = gguf_load(path, config_, tensors_);
        return;
    }
    if (map_len_ < 24 || std::memcmp(map_, kMagic, 8) != 0) throw std::runtime_error("not a .scoria pack or GGUF: " + path);
    uint64_t hlen;
    std::memcpy(&hlen, map_ + 8, 8);
    std::memcpy(&data_start_, map_ + 16, 8);
    auto h = nlohmann::json::parse(map_ + 24, map_ + 24 + hlen);
    if (h.at("version").get<int>() != 1) throw std::runtime_error("unsupported pack version");
    config_ = h.at("config").dump();
    for (auto& jt : h.at("tensors")) {
        Tensor t;
        t.name = jt.at("name");
        t.enc = jt.at("enc");
        t.res = jt.at("res");
        t.shape = jt.at("shape").get<std::vector<int64_t>>();
        if (jt.contains("rel_err") && jt["rel_err"].is_number()) t.rel_err = jt["rel_err"].get<double>();
        for (auto& [pn, pv] : jt.at("parts").items()) {
            Part p;
            p.off = pv.at(0).get<uint64_t>();
            p.bytes = pv.at(1).get<uint64_t>();
            if (data_start_ + p.off + p.bytes > map_len_) throw std::runtime_error("part out of range: " + t.name);
            p.host = map_ + data_start_ + p.off;
            t.parts[pn] = p;
        }
        tensors_[t.name] = std::move(t);
    }
}

Pack::~Pack() {
    if (dev_base_) (void)hipFree(dev_base_);
    if (map_) munmap(map_, map_len_);
    if (fd_ >= 0) ::close(fd_);
}

const Tensor& Pack::t(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("no tensor " + name);
    return it->second;
}

uint64_t Pack::bytes(const std::string& res) const {
    uint64_t n = 0;
    for (auto& [_, t] : tensors_)
        if (t.res == res)
            for (auto& [__, p] : t.parts) n += p.bytes;
    return n;
}

double Pack::upload(const std::function<bool(const Tensor&)>& want, const std::vector<std::vector<std::string>>& fuse) {
    if (gguf_) return gguf_upload(*gguf_, tensors_, dev_base_, want, fuse);
    auto t0 = std::chrono::steady_clock::now();
    constexpr uint64_t kAlign = 256;
    uint64_t total = 0;
    std::vector<Part*> todo, grouped;
    std::set<const Part*> placed;
    for (auto& g : fuse) {
        for (auto& [pname, _] : t(g.front()).parts)
            for (size_t i = 0; i < g.size(); ++i) {
                Tensor& tt = tensors_.at(g[i]);
                if (tt.res != "gpu" || (want && !want(tt))) throw std::runtime_error("fuse group member not uploaded: " + g[i]);
                Part* p = &tt.parts.at(pname);
                if (i + 1 < g.size() && p->bytes % kAlign) throw std::runtime_error("fuse: unaligned part in " + g[i]);
                grouped.push_back(p);
                placed.insert(p);
            }
    }
    for (auto& [_, t] : tensors_)
        if (t.res == "gpu" && (!want || want(t)))
            for (auto& [__, p] : t.parts) {
                total += (p.bytes + kAlign - 1) / kAlign * kAlign;
                if (!placed.count(&p)) todo.push_back(&p);
            }
    // keep file order so the reads stream sequentially
    std::sort(todo.begin(), todo.end(), [](const Part* a, const Part* b) { return a->off < b->off; });
    todo.insert(todo.begin(), grouped.begin(), grouped.end());
    HIPCHECK(hipMalloc(&dev_base_, total));

    constexpr size_t kStage = 64ull << 20;
    void* stage[2];
    HIPCHECK(hipHostMalloc(&stage[0], kStage));
    HIPCHECK(hipHostMalloc(&stage[1], kStage));
    hipStream_t s;
    hipEvent_t done[2];
    HIPCHECK(hipStreamCreate(&s));
    HIPCHECK(hipEventCreate(&done[0]));
    HIPCHECK(hipEventCreate(&done[1]));
    bool busy[2] = {false, false};
    int cur = 0;
    uint64_t dst = 0;
    for (Part* p : todo) {
        p->dev = static_cast<uint8_t*>(dev_base_) + dst;
        for (uint64_t o = 0; o < p->bytes; o += kStage) {
            size_t n = std::min<uint64_t>(kStage, p->bytes - o);
            if (busy[cur]) HIPCHECK(hipEventSynchronize(done[cur]));
            std::memcpy(stage[cur], p->host + o, n);
            HIPCHECK(hipMemcpyAsync(static_cast<uint8_t*>(p->dev) + o, stage[cur], n, hipMemcpyHostToDevice, s));
            HIPCHECK(hipEventRecord(done[cur], s));
            busy[cur] = true;
            cur ^= 1;
        }
        dst += (p->bytes + kAlign - 1) / kAlign * kAlign;
    }
    HIPCHECK(hipStreamSynchronize(s));
    (void)hipEventDestroy(done[0]);
    (void)hipEventDestroy(done[1]);
    (void)hipStreamDestroy(s);
    (void)hipHostFree(stage[0]);
    (void)hipHostFree(stage[1]);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

size_t Pack::pageout_gpu_files() const {
    if (gguf_) return gguf_pageout_non_ple(*gguf_, tensors_);
    const long pg = sysconf(_SC_PAGESIZE);
    size_t dropped = 0;
    for (auto& [name, t] : tensors_)
        if (t.res == "gpu")
            for (auto& [pn, p] : t.parts) {
                if (!p.host || !p.bytes) continue;
                uint8_t* lo = (uint8_t*)((uintptr_t)p.host & ~(uintptr_t)(pg - 1));
                size_t n = (size_t)(p.host + p.bytes - lo);
                if (madvise(lo, n, MADV_PAGEOUT) == 0) dropped += n;
            }
    return dropped;
}

}  // namespace scoria
