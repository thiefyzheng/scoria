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
#include <cmath>
#include <string>
#include <vector>

#include "model.h"

static void print_usage(FILE* f) {
    fprintf(f,
            "usage: scoria-run PACK (--ids a,b,c | --ids-file FILE) [--gen N] [--dump FILE]\n"
            "                  [--ctx N] [--kv 8|16] [--profile iq5|q5-stream|q5k-max|desktop|ram32]\n"
            "                  [--kv-stream | --no-kv-stream] [--kv-cache-g N]\n"
            "                  [--prefill [C]] [--batch M] [--seek N] [--quiet] [-h|--help]\n");
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            print_usage(stdout);
            return 0;
        }
    }
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }
    const char* pack = nullptr;
    std::vector<int> ids;
    int gen = 0, ctx = 8192;
    const char* dump = nullptr;
    int seek = 0;
    bool quiet = false;
    int batch = 0;   // --batch M: feed the ids M per step_batch
    int prefill_chunk = 0; // --prefill [C]: feed the ids via prefill_chunk (default PMAX)
    int kvb = 0;   // 0 = auto   // no per-position top-5 (and no logits copy) while feeding ids
    int kv_stream = -1, kv_cache_g = 0;
    bool ctx_set = false, kv_set = false, cache_g_set = false;
    std::string profile;
    auto need_arg = [&](int& i, const char* flag) -> char* {
        if (i + 1 >= argc) {
            fprintf(stderr, "scoria-run: missing value for '%s'\n", flag);
            print_usage(stderr);
            std::exit(2);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--ids")) {
            for (char* p = strtok(need_arg(i, "--ids"), ","); p; p = strtok(nullptr, ",")) ids.push_back(atoi(p));
        } else if (!strcmp(argv[i], "--gen")) gen = atoi(need_arg(i, "--gen"));
        else if (!strcmp(argv[i], "--dump")) dump = need_arg(i, "--dump");
        else if (!strcmp(argv[i], "--seek")) seek = atoi(need_arg(i, "--seek"));
        else if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--kv")) { kvb = atoi(need_arg(i, "--kv")); kv_set = true; }
        else if (!strcmp(argv[i], "--kv-stream")) kv_stream = 1;
        else if (!strcmp(argv[i], "--no-kv-stream")) kv_stream = 0;
        else if (!strcmp(argv[i], "--kv-cache-g")) { kv_cache_g = atoi(need_arg(i, "--kv-cache-g")); cache_g_set = true; }
        else if (!strcmp(argv[i], "--profile")) profile = need_arg(i, "--profile");
        else if (!strcmp(argv[i], "--batch")) batch = atoi(need_arg(i, "--batch"));
        else if (!strcmp(argv[i], "--prefill")) {
            prefill_chunk = -1;
            if (i + 1 < argc && argv[i + 1][0] >= '1' && argv[i + 1][0] <= '9') prefill_chunk = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "--ids-file")) {
            FILE* f = fopen(need_arg(i, "--ids-file"), "r");
            if (!f) { perror("ids-file"); return 2; }
            int v; char c;
            while (fscanf(f, "%d", &v) == 1) { ids.push_back(v); if (fscanf(f, "%c", &c) != 1) break; }
            fclose(f);
        }
        else if (!strcmp(argv[i], "--ctx")) { ctx = atoi(need_arg(i, "--ctx")); ctx_set = true; }
        else if (argv[i][0] == '-') {
            fprintf(stderr, "scoria-run: unknown option '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        } else if (!pack) {
            pack = argv[i];
        } else {
            fprintf(stderr, "scoria-run: unexpected argument '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }
    if (!pack || argc < 3) {
        print_usage(stderr);
        return 2;
    }
    scoria::ModelOptions opt;
    opt.max_ctx = ctx;
    opt.kv_bits = kvb;
    opt.kv_stream = kv_stream;
    opt.kv_cache_g = kv_cache_g;
    opt.lock_ple = getenv("SCORIA_NO_LOCK") == nullptr;
    if (!profile.empty() && !scoria::apply_profile(profile, opt, ctx_set, kv_set, cache_g_set)) {
        fprintf(stderr, "unknown --profile '%s' (expected: iq5 | q5-stream | q5k-max | desktop | ram32)\n", profile.c_str());
        return 2;
    }
    if (kv_stream >= 0) opt.kv_stream = kv_stream;
    const bool keep = getenv("SCORIA_KEEP") != nullptr;   // --batch through step_verify + commit (all kept)
    if (keep) opt.spec_max = scoria::Model::MMAX;
    if (getenv("SCORIA_MTP")) { opt.mtp = true; opt.draft_vocab = getenv("SCORIA_MTP"); }
    auto t0 = std::chrono::steady_clock::now();
    scoria::Model m(pack, opt);
    // SCORIA_TAPS=layers + SCORIA_TAPS_OUT=file: after every single-token step, append the taps (n x 2048 f32)
    FILE* tapf = getenv("SCORIA_TAPS_OUT") && m.n_taps() ? fopen(getenv("SCORIA_TAPS_OUT"), "wb") : nullptr;
    std::vector<float> tapbuf((size_t)m.n_taps() * 2048);
    FILE* idf = getenv("SCORIA_IDS_DUMP") ? fopen(getenv("SCORIA_IDS_DUMP"), "wb") : nullptr;   // per full batch: [64 layers][64]
    std::vector<int> idsbuf(64 * 64);
    auto tap_out = [&] { if (tapf) { m.read_taps(tapbuf.data()); fwrite(tapbuf.data(), 4, tapbuf.size(), tapf); fflush(tapf); } };
    size_t vfree = 0, vtot = 0;
    (void)hipMemGetInfo(&vfree, &vtot);
    printf("loaded in %.1f s (upload %.1f s); K/V %s; VRAM used %.2f GiB of %.2f GiB\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m.upload_seconds(),
           m.kv_int8() ? "int8" : "fp16", (vtot - vfree) / 1073741824.0, vtot / 1073741824.0);
    FILE* df = dump ? fopen(dump, "wb") : nullptr;
    int pos = seek, next = -1;
    if (seek) m.seek(seek);
    if (prefill_chunk != 0) m.prefill_max((int)ids.size() + seek, seek);   // allocate the prefill buffers before the clock starts
    auto tp = std::chrono::steady_clock::now();
    if (prefill_chunk != 0) {
        const int pmax = m.prefill_max((int)ids.size() + seek, seek);
        const int pchunk = prefill_chunk < 0 ? pmax : std::min(prefill_chunk, pmax);
        size_t nchunks = 0;
        for (size_t i = 0; i < ids.size(); i += pchunk) {
            const int M = (int)std::min<size_t>(pchunk, ids.size() - i);
            const bool is_last = (i + M == ids.size());
            next = m.prefill_chunk(ids.data() + i, M, pos, is_last, (int)ids.size() + seek);
            pos += M;
            ++nchunks;
        }
        if (df) {
            const auto& lg = m.logits();
            fwrite(lg.data(), 4, lg.size(), df);
            fclose(df);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        printf("prefilled %zu tokens in %zu chunks (C=%d) in %.3f s = %.1f tok/s, %.3f ms/chunk\n",
               ids.size(), nchunks, pchunk, s, ids.size() / s, 1000 * s / nchunks);
        m.print_profile();
        if (gen > 0) {
            std::vector<int> out;
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen; ++i) { out.push_back(next); next = m.step(next, pos++); }
            const double gs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            printf("generated:");
            for (int t : out) printf(" %d", t);
            printf("\n%d tokens in %.3f s = %.1f tok/s\n", gen, gs, gen / gs);
        }
        return 0;
    }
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
            if (idf && M == batch) { m.read_ids(idsbuf.data()); fwrite(idsbuf.data(), 4, idsbuf.size(), idf); }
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
    // SCORIA_RANKCHK=S: for every position i >= S, is ids[i] inside the filtered (temp 1, top-k 20, top-p 0.95)
    // distribution of the logits after ids[i - 1]? (sampled output must always be)
    const int rk0 = getenv("SCORIA_RANKCHK") ? atoi(getenv("SCORIA_RANKCHK")) : -1;
    int rk_bad = 0, rk_n = 0;
    double rk_lp = 0;
    std::vector<int> rk_hist(22);
    double zt_s = 0, zt_v = 0, zp_s = 0, zp_v = 0;   // top-1 indicator and p(emitted) calibration sums
    for (size_t ii = 0; ii < ids.size(); ++ii) {
        const int id = ids[ii];
        next = m.step(id, pos++); tap_out();
        if (rk0 >= 0 && (int)ii + 1 >= rk0 && ii + 1 < ids.size()) {
            const auto& lg = m.logits();
            const int want = ids[ii + 1];
            std::vector<int> idx(lg.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            double z = 0, zs[20];
            for (int j = 0; j < 20; ++j) { zs[j] = std::exp((double)lg[idx[j]] - lg[idx[0]]); z += zs[j]; }
            int nkeep = 20; double c = 0;
            for (int j = 0; j < 20; ++j) { c += zs[j] / z; if (c >= 0.95) { nkeep = j + 1; break; } }
            double z2 = 0; for (int j = 0; j < nkeep; ++j) z2 += zs[j];
            int r = 21;
            for (int j = 0; j < 20; ++j) if (idx[j] == want) { r = j; break; }
            ++rk_n; rk_hist[std::min(r, 21)]++;
            {
                const double p0 = zs[0] / z2;
                zt_s += (r == 0) - p0; zt_v += p0 * (1 - p0);
                double s2 = 0, s3 = 0;
                for (int j = 0; j < nkeep; ++j) { const double pj = zs[j] / z2; s2 += pj * pj; s3 += pj * pj * pj; }
                zp_s += (r < nkeep ? zs[r] / z2 : 0.0) - s2; zp_v += s3 - s2 * s2;
            }
            if (r >= nkeep) { ++rk_bad; if (rk_bad <= 20) printf("OUTSIDE at %zu: tok %d rank %d (kept %d)\n", ii + 1, want, r, nkeep); }
            else rk_lp += std::log(zs[r] / z2);
        }
        if (rk0 >= 0) continue;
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
    if (rk0 >= 0) {
        printf("rankchk: %d tokens, %d outside the filtered set, mean log p (inside) %.4f\nrank hist:", rk_n, rk_bad,
               rk_lp / std::max(1, rk_n - rk_bad));
        for (int j = 0; j < 22; ++j) printf(" %d", rk_hist[j]);
        printf("\ncalibration z: top-1 %.2f, p(emitted) %.2f (|z| > 3 means the output is not from p)\n",
               zt_s / std::sqrt(std::max(zt_v, 1e-12)), zp_s / std::sqrt(std::max(zp_v, 1e-12)));
    }
    if (df) fclose(df);
    {
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        printf("fed %zu tokens one step each in %.3f s = %.1f tok/s (teacher-forced decode)\n", ids.size(), s, ids.size() / s);
    }
    if (gen > 0) {
        std::vector<int> out;
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) { out.push_back(next); next = m.step(next, pos++); tap_out(); }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        printf("generated:");
        for (int t : out) printf(" %d", t);
        printf("\n%d tokens in %.3f s = %.1f tok/s (unfused baseline)\n", gen, s, gen / s);
        m.print_profile();
    }
    return 0;
}
