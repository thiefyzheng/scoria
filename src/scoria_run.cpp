// scoria-run: feed token ids one decode step at a time, print the top-5 after each, optionally greedy-generate,
// and dump the logits of every fed position (for comparison with ref/ref_forward.py).
// usage: scoria-run PACK --ids 1,2,3 [--gen N] [--dump logits.bin] [--ctx N]
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "model.h"

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: scoria-run PACK --ids a,b,c [--gen N] [--dump FILE] [--ctx N]\n"); return 2; }
    std::vector<int> ids;
    int gen = 0, ctx = 8192;
    const char* dump = nullptr;
    int seek = 0;
    bool quiet = false;
    int batch = 0;   // --batch M: feed the ids M per step_batch
    int kvb = 0;   // 0 = auto   // no per-position top-5 (and no logits copy) while feeding ids
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            for (char* p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) ids.push_back(atoi(p));
        } else if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--seek") && i + 1 < argc) seek = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) kvb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ids-file") && i + 1 < argc) {
            FILE* f = fopen(argv[++i], "r");
            if (!f) { perror("ids-file"); return 2; }
            int v; char c;
            while (fscanf(f, "%d", &v) == 1) { ids.push_back(v); if (fscanf(f, "%c", &c) != 1) break; }
            fclose(f);
        }
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
    }
    scoria::ModelOptions opt;
    opt.max_ctx = ctx;
    opt.kv_bits = kvb;
    opt.lock_ple = getenv("SCORIA_NO_LOCK") == nullptr;
    const bool keep = getenv("SCORIA_KEEP") != nullptr;   // --batch through step_verify + commit (all kept)
    if (keep) opt.spec_max = scoria::Model::MMAX;
    if (getenv("SCORIA_MTP")) { opt.mtp = true; opt.draft_vocab = getenv("SCORIA_MTP"); }
    auto t0 = std::chrono::steady_clock::now();
    scoria::Model m(argv[1], opt);
    size_t vfree = 0, vtot = 0;
    (void)hipMemGetInfo(&vfree, &vtot);
    printf("loaded in %.1f s (upload %.1f s); K/V %s; VRAM used %.2f GiB of %.2f GiB\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m.upload_seconds(),
           m.kv_int8() ? "int8" : "fp16", (vtot - vfree) / 1073741824.0, vtot / 1073741824.0);
    FILE* df = dump ? fopen(dump, "wb") : nullptr;
    int pos = seek, next = -1;
    if (seek) m.seek(seek);
    auto tp = std::chrono::steady_clock::now();
    if (batch > 0) {   // teacher-forced in chunks of M (last chunk may be shorter)
        std::vector<int> out(batch);
        size_t nsteps = 0;
        for (size_t i = 0; i < ids.size(); i += batch) {
            const int Mw = getenv("SCORIA_ALT") ? (nsteps % 2 ? atoi(getenv("SCORIA_ALT")) : batch) : batch;
            const int M = (int)std::min<size_t>(Mw, ids.size() - i);
            static double tv = 0, tc = 0;
            if (keep && M > 1) {
                if (getenv("SCORIA_GAP")) usleep(atoi(getenv("SCORIA_GAP")));
                auto a0 = std::chrono::steady_clock::now();
                m.step_verify(ids.data() + i, M, pos, out.data());
                auto a1 = std::chrono::steady_clock::now();
                const char km = getenv("SCORIA_KEEP")[0];
                const int ca = km == 'r' ? 0 : km == 'x' ? (int)(nsteps * 2654435761u % M) : M - 1;
                m.commit(ca);
                if (getenv("SCORIA_DRAFTS") && i + ca + 1 < ids.size()) {
                    int d = m.mtp_draft(true, 0, ids.data() + i + 1, ca + 1, pos + 1);
                    for (int j = 1; j < atoi(getenv("SCORIA_DRAFTS")); ++j) d = m.mtp_draft(false, 0, &d, 1, pos + ca + 1 + j);
                }
                pos -= M - 1 - ca; i -= M - 1 - ca;
                auto a2 = std::chrono::steady_clock::now();
                tv += std::chrono::duration<double, std::milli>(a1 - a0).count();
                tc += std::chrono::duration<double, std::milli>(a2 - a1).count();
                static double tvm[9]; static int nm[9];
                tvm[M] += std::chrono::duration<double, std::milli>(a1 - a0).count(); nm[M]++;
                if (i + 8 >= ids.size()) for (int q = 2; q < 9; ++q) if (nm[q]) fprintf(stderr, "verify M=%d %d x %.3f\n", q, nm[q], tvm[q] / nm[q]);
            }
            else m.step_batch(ids.data() + i, M, pos, out.data());
            pos += M;
            ++nsteps;
            next = out[M - 1];
            if (df) for (int t = 0; t < M; ++t) { const auto& lg = m.batch_logits(t); fwrite(lg.data(), 4, lg.size(), df); }
        }
        if (df) fclose(df);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        printf("fed %zu tokens in %zu batched steps (M=%d) in %.3f s = %.1f tok/s, %.3f ms/step\n", ids.size(), nsteps,
               batch, s, ids.size() / s, 1000 * s / nsteps);
        m.print_profile();
        return 0;
    }
    for (int id : ids) {
        next = m.step(id, pos++);
        if (df && quiet) { const auto& lg = m.logits(); fwrite(lg.data(), 4, lg.size(), df); }
        if (quiet) continue;
        const auto& lg = m.logits();
        if (df) fwrite(lg.data(), 4, lg.size(), df);
        std::vector<int> idx(lg.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        printf("pos %3d tok %6d -> top5", pos - 1, id);
        for (int j = 0; j < 5; ++j) printf(" %d(%.3f)", idx[j], lg[idx[j]]);
        printf("\n");
    }
    if (df) fclose(df);
    {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        printf("fed %zu tokens one step each in %.3f s = %.1f tok/s (teacher-forced decode)\n", ids.size(), s, ids.size() / s);
    }
    if (gen > 0) {
        std::vector<int> out;
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) { out.push_back(next); next = m.step(next, pos++); }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        printf("generated:");
        for (int t : out) printf(" %d", t);
        printf("\n%d tokens in %.3f s = %.1f tok/s (unfused baseline)\n", gen, s, gen / s);
        m.print_profile();
    }
    return 0;
}
