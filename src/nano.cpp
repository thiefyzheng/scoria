// NemoChonk Nano 95B Preview. Single-sequence reference path. Keep dense matrices
// on device and stage only the ten selected experts from each mmap'd bank.
#include "nano.h"
#include "kernels/nano.h"
#include "gguf_loader.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <list>
#include <string_view>
#include <fstream>
#include <numeric>
#include <iostream>
#include <sstream>
#include <random>
#include <chrono>
#include <stdexcept>

namespace scoria {
namespace {
using Vec = std::vector<float>;
using std::string;

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

struct Buffer {
    uint8_t* p = nullptr;
    Buffer() = default;
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Four wave32 rows per block on gfx1100. Passing the resident pointers
// by value avoids a separate descriptor upload for each group of experts.
struct ExpertGroup { const uint8_t* pairs[10]{}; };

template<int width>
__global__ void expert_product(ExpertGroup group, const float* x, float* out) {
    constexpr bool up = width == 768;
    constexpr int rows = up ? 4096 : 768;
    const auto* w = group.pairs[blockIdx.y] + (up ? 0 : 4096*768/32*17);
    if (!up) x += blockIdx.y*width;
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum = 0;
    for (int i = lane; i < width; i += 32) {
        const auto* b = w + (row*width + i)/32*17;
        int code = (b[1 + lane%16] >> (lane < 16 ? 0 : 4)) & 15;
        constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        float a = ldexpf(levels[code & 7], int(b[0]) - 127);
        sum += ((code & 8) ? -a : a) * x[i];
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
    if (!lane) {
        if (up) {
            sum = 16.f * tanhf(fmaxf(0.f, sum)/16.f);
            sum *= sum;
        }
        out[blockIdx.y*rows + row] = sum;
    }
}

__global__ void product(const uint8_t* w, int type, int width, const float* x, float* out) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum = 0;
    for (int i = lane; i < width; i += 32) {
        size_t index = size_t(row) * width + i;
        float a;
        if (type == 8) {
            const auto* b = w + index / 32 * 34;
            a = float(*reinterpret_cast<const _Float16*>(b)) * int8_t(b[2 + lane]);
        } else {
            a = reinterpret_cast<const float*>(w)[index];
        }
        sum += a * x[i];
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down(sum, d, 32);
    if (!lane) out[row] = sum;
}

float dot(const float* a, const float* b, int n) {
    return std::inner_product(a, a+n, b, 0.f);
}

void normalize(float* x, int n, const float* weight = nullptr) {
    float ss = dot(x, x, n);
    float scale = weight ? 1.f / sqrtf(ss/n + 1e-5f) : 1.f / std::max(sqrtf(ss), 1e-6f);
    for (int i = 0; i < n; ++i) x[i] *= scale * (weight ? weight[i] : 1.f);
}

float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

struct History {
    Buffer storage;
    int pos = 0;

    float* next(size_t floats) {
        if (pos >= 2048) throw std::runtime_error("Nano history exhausted");
        if (!storage.p) check(hipMalloc(&storage.p, floats*sizeof(float)));
        if (!pos) check(hipMemsetAsync(storage.p, 0, floats*sizeof(float)));
        ++pos;
        return reinterpret_cast<float*>(storage.p);
    }
};

// Use a nonblocking transfer stream with one pinned host slice per routed
// expert. The compute stream waits only for the pair it is about to consume.
struct Transfers {
    hipStream_t stream = nullptr;
    hipEvent_t ready = nullptr;
    uint8_t* pinned = nullptr;

    void init(size_t bytes) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
        auto status = hipHostMalloc(&pinned, bytes);
        if (status == hipErrorOutOfMemory) {
            (void)hipGetLastError();
            pinned = nullptr;
            fprintf(stderr, "NemoChonk: pinned staging unavailable, using synchronous copies\n");
        } else check(status);
    }

    ~Transfers() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
        }
        if (ready) (void)hipEventDestroy(ready);
        if (pinned) (void)hipHostFree(pinned);
    }
};

// A layer selects ten distinct IDs. With >=10 slots, LRU cannot evict a
// member of the current group before its final synchronous result download.
struct ExpertCache {
    static constexpr size_t matrix = 4096 * 768 / 32 * 17;
    static constexpr size_t pair = 2 * matrix;
    static constexpr size_t MiB = 1024 * 1024;
    struct Entry { int key; size_t slot; };
    std::list<Entry> lru;
    std::vector<std::list<Entry>::iterator> index;
    Buffer slab;
    Transfers transfers;
    size_t capacity = 0;
    bool trace = false;
    unsigned hits[40]{}, misses[40]{}, evictions = 0;

    explicit ExpertCache(const GgufState& model) : index(40*512, lru.end()) {
        const char* stats = std::getenv("SCORIA_NANO_CACHE_STATS");
        trace = stats && std::string_view(stats) == "1";
        size_t requested = 16384;
        if (const char* value = std::getenv("SCORIA_NANO_CACHE_MIB")) {
            auto end = value + std::strlen(value);
            auto result = std::from_chars(value, end, requested);
            if (result.ec != std::errc{} || result.ptr != end)
                throw std::runtime_error("SCORIA_NANO_CACHE_MIB must be a nonnegative integer");
        }
        // Dense weights upload lazily. Budget for them before taking any VRAM.
        size_t free, total, reserve = 2048 * MiB;
        check(hipMemGetInfo(&free, &total));
        for (const auto& [name, t] : model.raw)
            if (t.type != 39 && name != "token_embd.weight") reserve += t.nbytes;
        size_t budget = std::min(requested, free > reserve ? (free-reserve)/MiB : 0);
        capacity = budget * MiB / pair;
        while (capacity) {
            auto status = hipMalloc(&slab.p, capacity * pair);
            if (status == hipSuccess) break;
            if (status != hipErrorOutOfMemory) check(status);
            (void)hipGetLastError();
            capacity /= 2;
        }
        for (size_t slot = 0; slot < capacity; ++slot) lru.push_back({-1, slot});
        const char* overlap = std::getenv("SCORIA_NANO_OVERLAP");
        if (overlap && std::string_view(overlap) != "0" && std::string_view(overlap) != "1")
            throw std::runtime_error("SCORIA_NANO_OVERLAP must be 0 or 1");
        if (capacity >= 10 && (!overlap || std::string_view(overlap) == "1"))
            transfers.init(10*pair);
        fprintf(stderr, "NemoChonk expert cache: %zu slots (%.1f MiB)\n", capacity, capacity*pair/double(MiB));
    }

    bool resident(int layer, int expert) const {
        return index.at(layer*512 + expert) != lru.end();
    }

    uint8_t* get(int rank, int layer, int expert, const GgufRawTensor& up, const GgufRawTensor& down) {
        if (layer < 0 || layer >= 40 || expert < 0 || expert >= 512 || rank < 0 || rank >= 10)
            throw std::runtime_error("invalid expert cache key");
        if (!capacity) {
            if (trace) ++misses[layer];
            return nullptr;
        }
        int key = layer*512 + expert;
        auto& it = index[key];
        if (it != lru.end()) {
            if (trace) ++hits[layer];
            lru.splice(lru.begin(), lru, it);
            return slab.p + it->slot*pair;
        }
        if (trace) ++misses[layer];
        auto victim = std::prev(lru.end());
        if (victim->key >= 0) {
            if (trace) ++evictions;
            index[victim->key] = lru.end();
            victim->key = -1;
        }
        auto* dst = slab.p + victim->slot*pair;
        auto& copy = transfers;
        if (copy.pinned) {
            auto* host = copy.pinned + rank*pair;
            std::memcpy(host, up.data + expert*matrix, matrix);
            std::memcpy(host + matrix, down.data + expert*matrix, matrix);
            check(hipMemcpyAsync(dst, host, pair, hipMemcpyHostToDevice, copy.stream));
            check(hipEventRecord(copy.ready, copy.stream));
            check(hipStreamWaitEvent(nullptr, copy.ready, 0));
        } else {
            check(hipMemcpy(dst, up.data + expert*matrix, matrix, hipMemcpyHostToDevice));
            check(hipMemcpy(dst + matrix, down.data + expert*matrix, matrix, hipMemcpyHostToDevice));
        }
        victim->key = key;
        it = victim;
        lru.splice(lru.begin(), lru, victim);
        return dst;
    }

    void report() {
        if (!trace) return;
        auto h = std::accumulate(hits, hits+40, 0u), m = std::accumulate(misses, misses+40, 0u);
        std::ostringstream line;
        line << "nano_cache hits=" << h << " misses=" << m << " bytes=" << m*pair
             << " evictions=" << evictions << " layers(hit/miss)";
        for (int i = 0; i < 40; ++i) {
            if (hits[i]+misses[i]) line << ' ' << i << '=' << hits[i] << '/' << misses[i];
            hits[i] = misses[i] = 0;
        }
        evictions = 0;
        std::cerr << line.str() << '\n';
    }
};

struct Nano {
    std::unique_ptr<GgufState> model;
    std::map<string, Buffer> dense;
    Buffer staging{ExpertCache::pair}, input{12288 * sizeof(float)}, output{262144 * sizeof(float)};
    ExpertCache cache;
    History history[40];
    Vec streams = Vec(3072 * 3);
    string prefix;

    explicit Nano(std::unique_ptr<GgufState> m) : model(std::move(m)), cache(*model) {}

    const GgufRawTensor& tensor(string name) {
        if (!name.ends_with(".bias")) name += ".weight";
        return model->raw.at(prefix + name);
    }

    const float* weights(string name, size_t count) {
        auto& t = tensor(name);
        if (t.type != 0 || t.nbytes != count * sizeof(float))
            throw std::runtime_error("invalid F32 tensor " + t.name);
        return reinterpret_cast<const float*>(t.data);
    }

    void validate(const GgufRawTensor& t, size_t width, int rows, bool bank) {
        if (width > 12288 || width % 32 || !width || rows % 4 || rows > 262144 ||
            t.ne.size() < 2 || t.ne[0] != width || t.ne[1] != size_t(rows) ||
            (bank && (t.type != 39 || t.ne.size() < 3 || t.ne[2] != 512 ||
                      width * rows != 4096 * 768)) || (!bank && t.type != 8 && t.type != 0))
            throw std::runtime_error("invalid matrix " + t.name);
        size_t expected = size_t(width) * rows / 32 * (bank ? 17 * 512 : t.type == 8 ? 34 : 128);
        if (t.nbytes != expected) throw std::runtime_error("invalid byte count for " + t.name);
    }

    uint8_t* device(const GgufRawTensor& t) {
        auto [it, fresh] = dense.try_emplace(t.name, t.nbytes);
        if (fresh) check(hipMemcpy(it->second.p, t.data, t.nbytes, hipMemcpyHostToDevice));
        return it->second.p;
    }

    const float* device_weights(string name, size_t count) {
        weights(name, count);
        return reinterpret_cast<const float*>(device(tensor(name)));
    }

    void project(string name, const float* x, int width, float* dst, int rows) {
        auto& t = tensor(name);
        validate(t, width, rows, false);
        product<<<rows/4,128>>>(device(t), t.type, width, x, dst);
        check(hipGetLastError());
    }

    Vec download(const float* ptr, int rows) {
        Vec y(rows);
        check(hipMemcpy(y.data(), ptr, rows*sizeof(float), hipMemcpyDeviceToHost));
        return y;
    }

    Vec mm(string name, const Vec& x, int rows) {
        check(hipMemcpy(input.p, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice));
        project(name, reinterpret_cast<float*>(input.p), x.size(), reinterpret_cast<float*>(output.p), rows);
        return download(reinterpret_cast<float*>(output.p), rows);
    }

    Vec read(string name, string norm) {
        auto w = weights("hc_" + name + "_read", 3);
        Vec x(3072);
        for (int i = 0; i < 3072; ++i) x[i] = dot(&streams[3*i], w, 3);
        normalize(x.data(), 3072, weights(norm, 3072));
        return x;
    }

    void write(string name, const Vec& x) {
        auto w = weights("hc_" + name + "_write", 3);
        auto m = weights("hc_" + name + "_mix", 9);
        for (int i = 0; i < 3072; ++i) {
            float* s = &streams[3*i];
            float old[] = {s[0], s[1], s[2]};
            for (int j = 0; j < 3; ++j) s[j] = dot(old, m+3*j, 3) + w[j]*x[i];
        }
    }

    Vec mixer(const Vec& x, History& h, bool recurrent) {
        auto* src = reinterpret_cast<float*>(input.p);
        auto* q = reinterpret_cast<float*>(output.p);
        check(hipMemcpy(src, x.data(), 3072*sizeof(float), hipMemcpyHostToDevice));
        if (recurrent) {
            constexpr int channels = 16896;
            float* hist = h.next(3*channels + 24*64*128);
            auto* gate = q + channels;
            auto* alpha = gate + 1536;
            auto* beta = alpha + 24;
            project("attn_q", src, 3072, q, 3072);
            project("attn_k", src, 3072, q+3072, 9216);
            project("attn_v", src, 3072, q+12288, 4608);
            project("attn_gate", src, 3072, gate, 1536);
            project("ssm_alpha", src, 3072, alpha, 24);
            project("ssm_beta", src, 3072, beta, 72);
            nano::conv<<<channels/128,128>>>(q, hist, device_weights("ssm_conv1d", 4*channels));
            nano::delta<<<384,128>>>(q, hist+3*channels, gate, alpha, beta,
                                    device_weights("ssm_dt.bias", 24), device_weights("ssm_a", 24));
            nano::gate_norm<<<24,32>>>(gate, device_weights("ssm_norm", 1536));
            project("attn_output", gate, 1536, src, 3072);
        } else {
            auto* keys = h.next(2*2048*256);
            auto* values = keys + 2048*256;
            int offset = (h.pos-1)*256;
            project("attn_q", src, 3072, q, 4096);
            project("attn_k", src, 3072, keys+offset, 256);
            project("attn_v", src, 3072, values+offset, 256);
            nano::attention<<<16,256>>>(q, keys, values, h.pos, q+4096);
            project("attn_output", q+4096, 4096, src, 3072);
        }
        return download(src, 3072);
    }

    Vec ffn(const Vec& x, string suffix) {
        int hidden = suffix.empty() ? 12288 : 4096;
        auto* src = reinterpret_cast<float*>(input.p);
        auto* tmp = reinterpret_cast<float*>(output.p);
        check(hipMemcpy(src, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice));
        project("ffn_up"+suffix, src, x.size(), tmp, hidden);
        nano::activate<<<hidden/128,128>>>(tmp);
        project("ffn_down"+suffix, tmp, hidden, src, x.size());
        return download(src, x.size());
    }

    Vec experts(const Vec& latent, int layer, const int* order) {
        auto& up = tensor("ffn_up_exps");
        auto& down = tensor("ffn_down_exps");
        validate(up, 768, 4096, true);
        validate(down, 4096, 768, true);
        auto* src = reinterpret_cast<float*>(input.p);
        auto* tmp = reinterpret_cast<float*>(output.p);
        auto* out = tmp+10*4096;
        ExpertGroup group;
        int begin = 0;
        auto flush = [&](int end) {
            if (end == begin) return;
            expert_product<768><<<dim3(1024, end-begin),128>>>(group, src, tmp);
            expert_product<4096><<<dim3(192, end-begin),128>>>(group, tmp, out+begin*768);
            begin = end;
        };
        check(hipMemcpy(src, latent.data(), 768*sizeof(float), hipMemcpyHostToDevice));
        constexpr size_t bytes = ExpertCache::matrix;
        for (int j = 0; j < 10; ++j) {
            int e = order[j];
            // Dispatch the previous group before queuing a wait on this miss.
            if (cache.capacity < 10 || !cache.resident(layer, e)) flush(j);
            if (j && cache.capacity < 10) check(hipStreamSynchronize(nullptr));
            auto* pair = cache.get(j, layer, e, up, down);
            if (!pair) {
                pair = staging.p;
                check(hipMemcpy(pair, up.data + e*bytes, bytes, hipMemcpyHostToDevice));
                check(hipMemcpy(pair+bytes, down.data + e*bytes, bytes, hipMemcpyHostToDevice));
            }
            group.pairs[j-begin] = pair;
        }
        flush(10);
        check(hipGetLastError());
        return download(out, 10*768);
    }

    Vec moe(const Vec& x, const Vec& shortcut, int layer) {
        auto prob = mm("ffn_gate_inp", shortcut, 512);
        auto bias = weights("exp_probs_b.bias", 512);
        for (auto& p : prob) p = sigmoid(p);
        int order[512];
        std::iota(order, order+512, 0);
        std::partial_sort(order, order+10, order+512, [&](int i, int j) {
            return prob[i]+bias[i] > prob[j]+bias[j];
        });
        float sum = 0;
        for (int j = 0; j < 10; ++j) sum += prob[order[j]];
        Vec latent = mm("ffn_latent_down", shortcut, 768), routed(768);
        auto y_all = experts(latent, layer, order);
        for (int j = 0; j < 10; ++j) {
            int e = order[j];
            for (int i = 0; i < 768; ++i) routed[i] += y_all[768*j+i]*prob[e]*3.16f/sum;
        }
        normalize(routed.data(), 768, weights("ffn_routed_norm", 768));
        auto y = mm("ffn_latent_up", routed, 3072);
        auto shared = ffn(x, "_shexp");
        for (int i = 0; i < 3072; ++i) y[i] += shared[i];
        return y;
    }

    Vec step(int id, bool need_logits = true) {
        const auto& emb = tensor("token_embd");
        if (emb.type != 8 || emb.nbytes != size_t(3264)*262144)
            throw std::runtime_error("invalid token embedding");
        Vec x(3072);
        gguf_dequant_row(emb.data + 3264*id, 8, 3072, x.data());
        for (int i = 0; i < 9216; ++i) streams[i] = x[i/3];
        for (int i = 0; i < 40; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            auto has = [&](string key) { return model->raw.contains(prefix+key+".weight"); };
            x = read("attn", "attn_norm");
            Vec shortcut;
            if (has("hc_moe_read")) shortcut = read("moe", "ffn_pre_exp_norm");
            write("attn", mixer(x, history[i], has("ssm_a")));
            if (has("ffn_norm")) {
                x = read("ffn", "ffn_norm");
                write("ffn", shortcut.empty() ? ffn(x, "") : moe(x, shortcut, i));
            }
        }
        cache.report();
        prefix.clear();
        if (!need_logits) return {};
        return mm("output", read("head", "output_norm"), 262144);
    }
};
} // namespace

int run_nano(const char* path, const std::vector<int>& ids, int gen, const char* dump, bool quiet) try {
    for (int id : ids) if (id < 0 || id >= 262144)
        throw std::runtime_error("token ID outside [0, 262144)");
    Nano model(load_nano(path));
    std::ofstream file;
    if (dump) {
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(dump, std::ios::binary);
    }
    int next = 0;
    for (size_t pos = 0; pos < ids.size(); ++pos) {
        auto logits = model.step(ids[pos]);
        if (dump) file.write((const char*)logits.data(), logits.size()*sizeof(float));
        std::vector<int> order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin()+5, order.end(),
            [&](int i, int j) { return logits[i] > logits[j]; });
        next = order[0];
        if (!quiet) {
            printf("pos %3zu tok %6d -> top5", pos, ids[pos]);
            for (int i = 0; i < 5; ++i) printf(" %d:%.4f", order[i], logits[order[i]]);
            puts("");
        }
    }
    if (dump) file.close();
    if (gen) {
        printf("generated:");
        for (int i = 0; i < gen; ++i) {
            printf(" %d", next);
            fflush(stdout);
            if (i+1 < gen) {
                auto logits = model.step(next);
                next = std::max_element(logits.begin(), logits.end()) - logits.begin();
            }
        }
        puts("");
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "NemoChonk: %s\n", e.what());
    return 1;
}

static int sample(const Vec& logits, float temp, float top_p, int k, std::mt19937_64& rng) {
    if (temp <= 0) return std::max_element(logits.begin(), logits.end()) - logits.begin();
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    if (k <= 0 || k > int(order.size())) k = order.size();
    std::partial_sort(order.begin(), order.begin()+k, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    Vec probs(k);
    float sum = 0;
    for (int i = 0; i < k; ++i) {
        probs[i] = expf((logits[order[i]]-logits[order[0]])/temp);
        sum += probs[i];
    }
    float target = sum * top_p;
    int count = 0;
    do { target -= probs[count++]; } while (count < k && target > 0);
    return order[std::discrete_distribution<int>(probs.begin(), probs.begin()+count)(rng)];
}

int serve_nano(const char* path, int ctx, bool (*cancel)()) try {
    if (ctx < 2 || ctx > 2048) throw std::runtime_error("expected context between 2 and 2048");
    Nano model(load_nano(path));
    std::cout << "READY " << ctx << std::endl;
    using Clock = std::chrono::steady_clock;
    auto elapsed = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    };
    string line;
    while (std::getline(std::cin, line)) try {
        if (line.empty() || line[0] == 'C' || line[0] == 'P') continue;
        if (line[0] == 'S') {
            std::cout << "S 0 0 0 0 0 0" << std::endl;
            continue;
        }
        std::istringstream ss(line);
        string cmd;
        int limit, k, stops, n;
        float temp, p;
        uint64_t seed;
        if (!(ss >> cmd >> limit >> temp >> p >> k >> seed >> stops) || cmd != "G" ||
            stops < 0 || stops > 256 || limit < 1)
            throw std::runtime_error("invalid generation header");
        std::vector<int> stop(stops);
        for (auto& id : stop) ss >> id;
        if (!(ss >> n) || n < 1 || n >= ctx) throw std::runtime_error("invalid prompt length");
        std::vector<int> prompt(n);
        for (auto& id : prompt)
            if (!(ss >> id) || id < 0 || id >= 262144) throw std::runtime_error("invalid prompt token");
        for (auto& h : model.history) h.pos = 0;
        auto start = Clock::now();
        Vec logits;
        bool cancelled = false;
        for (int i = 0; i < n; ++i) {
            logits = model.step(prompt[i], i+1 == n);
            if ((cancelled = cancel())) break;
        }
        std::cout << "R 0 " << n << " " << elapsed(start) << std::endl;
        start = Clock::now();
        std::mt19937_64 rng(seed);
        int generated = 0;
        bool stopped = false;
        while (!cancelled && generated < std::min(limit, ctx-n)) {
            int id = sample(logits, temp, p, k, rng);
            std::cout << "T " << id << std::endl;
            ++generated;
            stopped = std::find(stop.begin(), stop.end(), id) != stop.end();
            if (stopped || generated == std::min(limit, ctx-n)) break;
            if (!(cancelled = cancel())) logits = model.step(id);
        }
        printf("D %s %d %.1f %d 0 0\n", stopped ? "stop" : cancelled ? "cancel" : "length",
               generated, elapsed(start), generated);
        fflush(stdout);
    } catch (const std::exception& e) {
        // Drain outstanding copies before reusing a pinned slice on a new request.
        check(hipDeviceSynchronize());
        std::cout << "E " << e.what() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "NemoChonk: %s\n", e.what());
    return 1;
}
} // namespace scoria
