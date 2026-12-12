// Where does an MTP draft round's time go, and how much would MALL residency of the drafter's weights buy?
// Runs the real engine path (step_verify M=4 -> commit -> mtp_chain) and times mtp_chain in four settings:
//   real    verify, then the chain (production order)
//   hot     verify, chain, then the same chain again: the second one's weights were just read (MALL-warm best case)
//   flush   verify, a 256 MiB read with normal loads (evicts the MALL), then the chain (no residency at all)
//   chain3  three chains back to back, the third timed
// (2026-12-12: run with a temporary SCORIA_MTP_NT engine switch for cacheable MTP loads; that switch was reverted.)
// usage: mtp_resid PACK DRAFT_VOCAB [iters] [k]
#include "model.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void flush_read(const int4* __restrict__ p, size_t n, int* out) {
    int4 a{0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x7fffffff) *out = 1;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: mtp_resid PACK DRAFT_VOCAB [iters] [k]\n"); return 2; }
    const int iters = argc > 3 ? atoi(argv[3]) : 200;
    const int k = argc > 4 ? atoi(argv[4]) : 3;
    scoria::ModelOptions opt;
    opt.max_ctx = 32768;
    opt.kv_bits = 8;
    opt.lock_ple = true;
    opt.kv_stream = 1;
    opt.kv_cache_g = 4096;
    opt.mtp = true;
    opt.spec_max = k + 1;
    opt.draft_vocab = argv[2];
    scoria::Model m(argv[1], opt);
    m.warmup();

    const size_t FB = 192ull << 20;
    int4* fbuf; int* fout;
    hipMalloc(&fbuf, FB); hipMalloc(&fout, 4); hipMemset(fbuf, 1, FB);

    // a real prefix so the attention caches hold something
    std::vector<int> prompt(1024);
    for (int i = 0; i < (int)prompt.size(); ++i) prompt[i] = 1000 + (i * 7919) % 50000;
    for (int p = 0; p < (int)prompt.size();) {
        const int n = std::min((int)prompt.size() - p, m.prefill_max());
        m.prefill_chunk(prompt.data() + p, n, p, false);
        p += n;
    }
    const int V = k + 1, a = 2;   // verify window k+1, keep a drafts (a+1 tokens)
    std::vector<int> win(V), out(V), nxt(V), d(k);
    const char* names[4] = {"real", "hot", "flush", "chain3"};
    std::vector<double> t[4], tv, tsync;
    unsigned long long h = 1469598103934665603ull;
    for (int it = 0; it < iters + 10; ++it) {
        const int mode = it % 4;
        const int P = m.pos();
        for (int i = 0; i < V; ++i) win[i] = 2000 + ((P + i) * 131) % 40000;
        const double v0 = now_ms();
        m.step_verify(win.data(), V, P, out.data());
        const double v1 = now_ms();
        m.commit(a);
        const int Q = m.pos();
        for (int i = 0; i <= a; ++i) nxt[i] = win[i + 1 <= a ? i + 1 : a];
        if (mode == 1) m.mtp_chain(nxt.data(), a + 1, Q - a, k, d.data());
        if (mode == 3) { m.mtp_chain(nxt.data(), a + 1, Q - a, k, d.data()); m.mtp_chain(nxt.data(), a + 1, Q - a, k, d.data()); }
        double ts0 = now_ms();
        if (mode == 2) { if (getenv("NOFLUSH")) hipDeviceSynchronize(); else { flush_read<<<960, 256>>>(fbuf, FB / 16, fout); hipDeviceSynchronize(); } }
        if (mode == 2 && it >= 10) tsync.push_back(now_ms() - ts0);
        const double c0 = now_ms();
        m.mtp_chain(nxt.data(), a + 1, Q - a, k, d.data());
        const double c1 = now_ms();
        for (int i = 0; i < k; ++i) h = (h ^ (unsigned)d[i]) * 1099511628211ull;
        if (it >= 10) { t[mode].push_back(c1 - c0); if (mode == 0) tv.push_back(v1 - v0); }
        if (Q + 2 * V + k >= opt.max_ctx - 8) break;
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    printf("drafts hash %016llx\n", h);
    printf("SCORIA_MTP_NT=%s k=%d catch-up M=%d  verify(M=%d) median %.3f ms\n", getenv("SCORIA_MTP_NT") ? getenv("SCORIA_MTP_NT") : "1(default)",
           k, a + 1, V, med(tv));
    printf("  mode-2 pre-chain sync/flush median %.3f ms\n", med(tsync));
    for (int i = 0; i < 4; ++i) printf("  chain %-6s median %.3f ms  (n=%zu)\n", names[i], med(t[i]), t[i].size());
    m.print_profile();
    return 0;
}
