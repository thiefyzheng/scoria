// NemoChonk Nano 95B Preview. Single-sequence reference path. Keep dense matrices
// on device and stage only the ten selected experts from each mmap'd bank.
#include "nano.h"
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

// One wave per output. MXFP4 packs elements i and i+16 into one byte.
__global__ void product(const uint8_t* w, int type, int width, const float* x, float* out) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    float sum = 0;
    for (int i = lane; i < width; i += 32) {
        size_t index = size_t(row) * width + i;
        float a;
        if (type == 39) {
            const auto* b = w + index / 32 * 17;
            int code = (b[1 + lane % 16] >> (lane < 16 ? 0 : 4)) & 15;
            constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
            a = ldexpf(levels[code & 7], int(b[0]) - 127);
            if (code & 8) a = -a;
        } else if (type == 8) {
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
    Vec conv, state, keys, values;
};

// Each slot owns both MXFP4 projections. Only one FFN runs at a time and
// its final device-to-host copy completes before another slot can be reused.
struct ExpertCache {
    static constexpr size_t matrix = 4096 * 768 / 32 * 17;
    static constexpr size_t pair = 2 * matrix;
    static constexpr size_t MiB = 1024 * 1024;
    struct Entry { int key; size_t slot; };
    std::list<Entry> lru;
    std::vector<std::list<Entry>::iterator> index;
    Buffer slab;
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
        fprintf(stderr, "NemoChonk expert cache: %zu slots (%.1f MiB)\n", capacity, capacity*pair/double(MiB));
    }

    uint8_t* get(int layer, int expert, const GgufRawTensor& up, const GgufRawTensor& down) {
        if (layer < 0 || layer >= 40 || expert < 0 || expert >= 512)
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
        check(hipMemcpy(dst, up.data + expert*matrix, matrix, hipMemcpyHostToDevice));
        check(hipMemcpy(dst + matrix, down.data + expert*matrix, matrix, hipMemcpyHostToDevice));
        // Publish only after both transfers succeed.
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
    Buffer staging{ExpertCache::matrix}, input{12288 * sizeof(float)}, output{262144 * sizeof(float)};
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

    Vec mm(string name, const Vec& x, int rows, int expert = -1, uint8_t* resident = nullptr) {
        auto& t = tensor(name);
        int width = x.size();
        validate(t, width, rows, expert >= 0);
        uint8_t* ptr = resident;
        if (expert >= 0) {
            if (!ptr) {
                ptr = staging.p;
                check(hipMemcpy(ptr, t.data + ExpertCache::matrix * expert,
                                ExpertCache::matrix, hipMemcpyHostToDevice));
            }
        } else {
            auto [it, fresh] = dense.try_emplace(t.name, t.nbytes);
            ptr = it->second.p;
            if (fresh) check(hipMemcpy(ptr, t.data, t.nbytes, hipMemcpyHostToDevice));
        }
        check(hipMemcpy(input.p, x.data(), width * sizeof(float), hipMemcpyHostToDevice));
        product<<<rows/4,128>>>(ptr, t.type, width, (float*)input.p, (float*)output.p);
        check(hipGetLastError());
        Vec y(rows);
        check(hipMemcpy(y.data(), output.p, rows * sizeof(float), hipMemcpyDeviceToHost));
        return y;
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

    Vec recurrent(const Vec& x, History& h) {
        Vec qkv = mm("attn_q", x, 3072);
        auto append = [&](const Vec& v) { qkv.insert(qkv.end(), v.begin(), v.end()); };
        append(mm("attn_k", x, 9216));
        append(mm("attn_v", x, 4608));
        auto filter = weights("ssm_conv1d", 4*16896);
        h.conv.resize(3*16896);
        for (int i = 0; i < 16896; ++i) {
            float* c = &h.conv[3*i];
            float z = dot(c, filter+4*i, 3) + qkv[i]*filter[4*i+3];
            c[0] = c[1]; c[1] = c[2]; c[2] = qkv[i];
            qkv[i] = z * sigmoid(z);
        }
        Vec gate = mm("attn_gate", x, 1536);
        Vec alpha = mm("ssm_alpha", x, 24), beta = mm("ssm_beta", x, 72);
        auto dt = weights("ssm_dt.bias", 24), a = weights("ssm_a", 24);
        auto norm = weights("ssm_norm", 1536);
        h.state.resize(24*64*128);
        for (int head = 0; head < 24; ++head) {
            float* q = &qkv[head*128];
            normalize(q, 128);
            float u = alpha[head] + dt[head];
            float decay = expf(a[head] * (std::max(u, 0.f) + log1pf(expf(-fabsf(u)))));
            // Three ordered rank-one updates share one decay and one final query.
            for (int r = 0; r < 3; ++r) {
                int j = r*24 + head;
                float* k = &qkv[3072+j*128];
                normalize(k, 128);
                float b = sigmoid(beta[j]);
                for (int v = 0; v < 64; ++v) {
                    int idx = head*64 + v;
                    float* s = &h.state[idx*128];
                    if (!r) for (int l = 0; l < 128; ++l) s[l] *= decay;
                    float delta = b * (qkv[12288+j*64+v] - dot(s, k, 128));
                    for (int l = 0; l < 128; ++l) s[l] += k[l]*delta;
                    if (r == 2) gate[idx] *= sigmoid(gate[idx]) * dot(s, q, 128) / sqrtf(128.f);
                }
            }
            normalize(&gate[head*64], 64, norm+head*64);
        }
        return mm("attn_output", gate, 3072);
    }

    Vec attention(const Vec& x, History& h) {
        // For <= 2048 tokens the indexer's top-k includes the whole causal prefix.
        auto q = mm("attn_q", x, 4096);
        auto k = mm("attn_k", x, 256), v = mm("attn_v", x, 256);
        h.keys.insert(h.keys.end(), k.begin(), k.end());
        h.values.insert(h.values.end(), v.begin(), v.end());
        Vec y(4096), scores(h.keys.size()/256);
        for (int head = 0; head < 16; ++head) {
            for (size_t j = 0; j < scores.size(); ++j)
                scores[j] = dot(&q[256*head], &h.keys[256*j], 256)/16.f;
            float peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
            for (auto& s : scores) { s = expf(s-peak); sum += s; }
            for (size_t j = 0; j < scores.size(); ++j)
                for (int d = 0; d < 256; ++d)
                    y[256*head+d] += scores[j]/sum * h.values[256*j+d];
        }
        return mm("attn_output", y, 3072);
    }

    Vec ffn(const Vec& x, string suffix, int expert = -1, int layer = -1) {
        uint8_t* pair = nullptr;
        if (expert >= 0) {
            auto& up = tensor("ffn_up_exps");
            auto& down = tensor("ffn_down_exps");
            validate(up, 768, 4096, true);
            validate(down, 4096, 768, true);
            pair = cache.get(layer, expert, up, down);
        }
        Vec y = mm("ffn_up"+suffix, x, suffix.empty() ? 12288 : 4096, expert, pair);
        for (float& v : y) {
            v = 16.f * tanhf(std::max(0.f, v) / 16.f);
            v *= v;
        }
        return mm("ffn_down"+suffix, y, x.size(), expert, pair ? pair + ExpertCache::matrix : nullptr);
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
        for (int j = 0; j < 10; ++j) {
            int e = order[j];
            auto y = ffn(latent, "_exps", e, layer);
            for (int i = 0; i < 768; ++i) routed[i] += y[i]*prob[e]*3.16f/sum;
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
            write("attn", has("ssm_a") ? recurrent(x, history[i]) : attention(x, history[i]));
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
        for (auto& h : model.history) h = {};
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
        std::cout << "E " << e.what() << std::endl;
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "NemoChonk: %s\n", e.what());
    return 1;
}
} // namespace scoria
