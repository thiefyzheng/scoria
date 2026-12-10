// scoria-serve: the engine worker behind tools/serve.py (HTTP front end, tokenizer, chat protocol).
// Line protocol, one request at a time:
//   stdin : [P <n_hints> <pos...>]                        optional prefix checkpoint positions for next G
//           G <max_new> <temp> <top_p> <top_k> <seed> <n_stop> <stop ids...> <n_prompt> <prompt ids...>
//           S                                             query prefix-cache stats
//   stdout: R <reused> <prefilled> <prefill_ms>          after the prompt is in
//           T <id> [<id> ...]                             generated tokens, in order (streamed)
//           D <reason> <n_gen> <decode_ms> <steps> <drafted> <accepted>   done; reason stop | length
//           S <entries> <used_mb> <budget_mb> <ttl_s> <hits> <reused_tokens>
// Prefix reuse: live GPU continuation, GPU slot-0 rewind, plus a host-RAM LRU+TTL PrefixCache of full
// recurrent + QSA/MTP KV snapshots for harness prefixes and multi-session/branching prompts.
// usage: scoria-serve PACK [--ctx N] [--kv 8|16] [--mtp K] [--draft-vocab FILE] [--cache-mb N] [--cache-ttl SEC]
//   --mtp K: speculative decoding with up to K MTP drafts per step (adaptive)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "model.h"
#include "spec.h"

using scoria::Sampler;

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

namespace {

struct PrefixCache {
    struct Entry {
        scoria::HostSnapshot snap;
        clk::time_point last_used;
        int hits = 0;
    };

    size_t budget_bytes = 4096ull << 20;   // 4 GiB host RAM default
    int ttl_sec = 1800;                    // 30 min TTL default
    size_t used_bytes = 0;
    uint64_t total_hits = 0;
    uint64_t total_reused_tokens = 0;
    std::vector<Entry> entries;

    bool enabled() const { return budget_bytes > 0; }

    void purge_expired() {
        if (ttl_sec <= 0 || entries.empty()) return;
        const auto now = clk::now();
        for (size_t i = 0; i < entries.size(); ) {
            const double age = std::chrono::duration<double>(now - entries[i].last_used).count();
            if (age > ttl_sec) {
                used_bytes -= entries[i].snap.bytes();
                entries.erase(entries.begin() + i);
            } else {
                ++i;
            }
        }
    }

    bool has_prefix(const std::vector<int>& prompt, int pos) const {
        for (const auto& e : entries)
            if (e.snap.pos == pos && std::equal(e.snap.tokens.begin(), e.snap.tokens.end(), prompt.begin()))
                return true;
        return false;
    }

    // Find the longest cached prefix with pos <= max_pos that exactly matches prompt[0..pos).
    Entry* find_best(const std::vector<int>& prompt, int max_pos) {
        purge_expired();
        Entry* best = nullptr;
        for (auto& e : entries) {
            if (e.snap.pos <= max_pos && (!best || e.snap.pos > best->snap.pos)) {
                if (std::equal(e.snap.tokens.begin(), e.snap.tokens.end(), prompt.begin()))
                    best = &e;
            }
        }
        return best;
    }

    void put(scoria::HostSnapshot&& snap) {
        if (!enabled() || snap.pos <= 0) return;
        const size_t sz = snap.bytes();
        if (sz > budget_bytes) return;
        purge_expired();
        const auto now = clk::now();
        for (auto& e : entries) {
            if (e.snap.pos == snap.pos && e.snap.tokens == snap.tokens) {
                e.last_used = now;
                return;
            }
        }
        while (used_bytes + sz > budget_bytes && !entries.empty()) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const Entry& a, const Entry& b) { return a.last_used < b.last_used; });
            used_bytes -= victim->snap.bytes();
            entries.erase(victim);
        }
        used_bytes += sz;
        entries.push_back(Entry{std::move(snap), now, 0});
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: scoria-serve PACK [--ctx N] [--kv 8|16] [--mtp K] [--draft-vocab FILE] [--cache-mb N] [--cache-ttl SEC]\n");
        return 2;
    }
    scoria::ModelOptions opt;
    opt.max_ctx = 65536;
    int kmax = 0;
    PrefixCache cache;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) opt.max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) opt.kv_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) kmax = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft-vocab") && i + 1 < argc) opt.draft_vocab = argv[++i];
        else if (!strcmp(argv[i], "--cache-mb") && i + 1 < argc) cache.budget_bytes = (size_t)std::max(0, atoi(argv[++i])) << 20;
        else if (!strcmp(argv[i], "--cache-ttl") && i + 1 < argc) cache.ttl_sec = std::max(0, atoi(argv[++i]));
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) opt.n_slots = std::max(1, std::min((int)scoria::Model::MMAX, atoi(argv[++i])));
    }
    if (opt.n_slots > 1) kmax = 0;  // continuous batching uses step_concurrent (batched decode across slots)
    opt.mtp = kmax > 0;
    opt.lock_ple = true;
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--no-lock")) opt.lock_ple = false;
    opt.spec_max = kmax > 0 ? kmax + 1 : 0;
    scoria::Model m(argv[1], opt);
    scoria::Generator gen(m, kmax);
    m.warmup();
    fprintf(stderr, "scoria-serve: loaded, ctx %d, slots %d, K/V %s%s, prefix cache %zu MiB (ttl %d s)\n",
            opt.max_ctx, m.n_slots(), m.kv_int8() ? "int8" : "fp16", m.kv_stream() ? " (stream)" : "",
            cache.budget_bytes >> 20, cache.ttl_sec);
    printf("READY %d\n", opt.max_ctx);
    fflush(stdout);

    // ---- Multi-slot continuous batching mode (--slots > 1) ----
    if (m.n_slots() > 1) {
        struct PendingReq {
            std::string req_id;
            int max_new = 1;
            Sampler S;
            std::vector<int> stop, prompt, hints;
        };
        struct ActiveSlot {
            bool busy = false;
            std::string req_id;
            int max_new = 0, n_gen = 0, steps = 0, next_tok = -1;
            Sampler S;
            std::vector<int> stop;
            clk::time_point dec_t0;
        };
        std::mutex qmu;
        std::condition_variable qcv;
        std::deque<PendingReq> pq;
        bool want_stats = false, quit = false;
        std::vector<ActiveSlot> slots(m.n_slots());
        std::deque<std::vector<int>> recent_prompts;

        std::thread reader([&]() {
            std::vector<int> phints;
            std::string ln;
            while (std::getline(std::cin, ln)) {
                std::istringstream in(ln);
                std::string cmd;
                in >> cmd;
                if (cmd == "Q") {
                    std::lock_guard<std::mutex> lk(qmu);
                    quit = true;
                    qcv.notify_all();
                    return;
                }
                if (cmd == "P") {
                    int nh = 0; in >> nh; phints.clear();
                    for (int i = 0; i < nh; ++i) { int p = 0; in >> p; if (p > 0) phints.push_back(p); }
                    continue;
                }
                if (cmd == "S") {
                    std::lock_guard<std::mutex> lk(qmu);
                    want_stats = true;
                    qcv.notify_all();
                    continue;
                }
                if (cmd == "N") {
                    PendingReq r;
                    int n_stop = 0, n_prompt = 0;
                    uint64_t seed = 0;
                    in >> r.req_id >> r.max_new >> r.S.temp >> r.S.top_p >> r.S.top_k >> seed >> n_stop;
                    r.stop.resize(n_stop);
                    for (auto& x : r.stop) in >> x;
                    in >> n_prompt;
                    r.prompt.resize(n_prompt);
                    for (auto& x : r.prompt) in >> x;
                    r.S.rng.seed(seed);
                    r.hints.swap(phints);
                    std::lock_guard<std::mutex> lk(qmu);
                    pq.push_back(std::move(r));
                    qcv.notify_all();
                }
            }
            std::lock_guard<std::mutex> lk(qmu);
            quit = true;
            qcv.notify_all();
        });

        auto is_stop_tok = [](const std::vector<int>& st, int t) {
            return std::find(st.begin(), st.end(), t) != st.end();
        };

        while (true) {
            // 1. Handle stats query if pending
            bool do_stats = false;
            {
                std::lock_guard<std::mutex> lk(qmu);
                if (want_stats) { do_stats = true; want_stats = false; }
            }
            if (do_stats) {
                cache.purge_expired();
                printf("S %zu %.1f %.1f %d %llu %llu\n",
                       cache.entries.size(), cache.used_bytes / 1048576.0, cache.budget_bytes / 1048576.0,
                       cache.ttl_sec, (unsigned long long)cache.total_hits, (unsigned long long)cache.total_reused_tokens);
                fflush(stdout);
            }

            // 2. Admit queued requests into any free slots (prefill + emit first token)
            while (true) {
                int free_s = -1;
                for (int s = 0; s < m.n_slots(); ++s) if (!slots[s].busy) { free_s = s; break; }
                if (free_s < 0) break;
                PendingReq req;
                {
                    std::lock_guard<std::mutex> lk(qmu);
                    if (pq.empty()) break;
                    req = std::move(pq.front());
                    pq.pop_front();
                }
                const int n_prompt = (int)req.prompt.size();
                if (n_prompt < 1 || n_prompt >= opt.max_ctx) {
                    printf("NE %s prompt length %d\n", req.req_id.c_str(), n_prompt);
                    fflush(stdout);
                    continue;
                }
                try {
                    const auto t0 = clk::now();
                    m.select_slot(free_s);
                    const auto& h = m.tokens();
                    int lcp = 0;
                    while (lcp < (int)h.size() && lcp < n_prompt && h[lcp] == req.prompt[lcp]) ++lcp;
                    const int want = std::min(lcp, n_prompt - 1);
                    if (want != m.pos()) {
                        PrefixCache::Entry* host_hit = cache.enabled() ? cache.find_best(req.prompt, n_prompt - 1) : nullptr;
                        if (host_hit) {
                            m.restore_host(host_hit->snap);
                            host_hit->last_used = clk::now();
                            host_hit->hits += 1;
                            cache.total_hits += 1;
                            cache.total_reused_tokens += (uint64_t)host_hit->snap.pos;
                        } else {
                            m.reset();
                        }
                    }
                    const int reused = m.pos();
                    std::vector<int> checkpoints;
                    if (cache.enabled()) {
                        for (int hp : req.hints)
                            if (hp > reused && hp < n_prompt && hp >= 128 && !cache.has_prefix(req.prompt, hp))
                                checkpoints.push_back(hp);
                        int best_lcp = 0;
                        for (const auto& prev : recent_prompts) {
                            int k = 0;
                            const int lim = std::min((int)prev.size(), n_prompt - 1);
                            while (k < lim && prev[k] == req.prompt[k]) ++k;
                            if (k > best_lcp) best_lcp = k;
                        }
                        if (best_lcp > reused && best_lcp < n_prompt && best_lcp >= 256 && !cache.has_prefix(req.prompt, best_lcp))
                            checkpoints.push_back(best_lcp);
                        std::sort(checkpoints.begin(), checkpoints.end());
                        checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
                    }
                    const int first = gen.prefill(req.prompt, reused, req.S, checkpoints, [&](int /*cp*/) {
                        cache.put(m.save_host());
                    });
                    if (cache.enabled() && n_prompt >= 256 && (n_prompt - reused >= 128 || !cache.has_prefix(req.prompt, n_prompt))) {
                        cache.put(m.save_host());
                    }
                    recent_prompts.push_back(req.prompt);
                    if (recent_prompts.size() > 16) recent_prompts.pop_front();
                    printf("NR %s %d %d %.1f\n", req.req_id.c_str(), reused, n_prompt - reused, ms_since(t0));
                    printf("NT %s %d\n", req.req_id.c_str(), first);
                    fflush(stdout);
                    if (is_stop_tok(req.stop, first) || req.max_new <= 1 || m.pos() >= opt.max_ctx - 1) {
                        const bool stp = is_stop_tok(req.stop, first);
                        printf("ND %s %s 1 0.0 0 0 0\n", req.req_id.c_str(), stp ? "stop" : "length");
                        fflush(stdout);
                    } else {
                        auto& as = slots[free_s];
                        as.busy = true;
                        as.req_id = std::move(req.req_id);
                        as.max_new = req.max_new;
                        as.n_gen = 1;
                        as.steps = 0;
                        as.next_tok = first;
                        as.S = req.S;
                        as.stop = std::move(req.stop);
                        as.dec_t0 = clk::now();
                    }
                } catch (const std::exception& e) {
                    printf("NE %s %s\n", req.req_id.c_str(), e.what());
                    fflush(stdout);
                    m.select_slot(free_s);
                    m.reset();
                }
            }

            // 3. Collect all active slots and step them together in ONE batched forward pass!
            int sids[scoria::Model::MMAX], toks[scoria::Model::MMAX], argmax[scoria::Model::MMAX];
            int B = 0;
            bool need_sample = false;
            for (int s = 0; s < m.n_slots(); ++s) {
                if (slots[s].busy) {
                    sids[B] = s;
                    toks[B] = slots[s].next_tok;
                    if (!slots[s].S.greedy()) need_sample = true;
                    ++B;
                }
            }
            if (B == 0) {
                std::unique_lock<std::mutex> lk(qmu);
                qcv.wait(lk, [&] { return quit || want_stats || !pq.empty(); });
                if (quit && pq.empty()) break;
                continue;
            }
            m.step_concurrent(sids, toks, B, argmax);
            const float* tk_v = nullptr;
            const int* tk_i = nullptr;
            if (need_sample) m.topk(true, B, &tk_v, &tk_i);
            for (int i = 0; i < B; ++i) {
                auto& as = slots[sids[i]];
                const int tok = as.S.greedy() ? argmax[i] : as.S.sample(tk_v + 64 * i, tk_i + 64 * i);
                as.next_tok = tok;
                as.n_gen += 1;
                as.steps += 1;
                printf("NT %s %d\n", as.req_id.c_str(), tok);
                const bool stp = is_stop_tok(as.stop, tok);
                m.select_slot(sids[i]);
                if (stp || as.n_gen >= as.max_new || m.pos() >= opt.max_ctx - 1) {
                    printf("ND %s %s %d %.1f %d 0 0\n", as.req_id.c_str(), stp ? "stop" : "length",
                           as.n_gen, ms_since(as.dec_t0), as.steps);
                    as.busy = false;
                }
            }
            fflush(stdout);
        }
        if (reader.joinable()) reader.join();
        return 0;
    }
    std::vector<int> snap_tokens;   // the tokens the GPU checkpoint in slot 0 was taken after
    std::vector<int> pending_hints; // prefix checkpoint hints from P command
    std::deque<std::vector<int>> recent_prompts;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "Q") break;
        if (cmd == "P") {
            int nh = 0;
            in >> nh;
            pending_hints.clear();
            for (int i = 0; i < nh; ++i) { int p = 0; in >> p; if (p > 0) pending_hints.push_back(p); }
            continue;
        }
        if (cmd == "S") {
            cache.purge_expired();
            printf("S %zu %.1f %.1f %d %llu %llu\n",
                   cache.entries.size(), cache.used_bytes / 1048576.0, cache.budget_bytes / 1048576.0,
                   cache.ttl_sec, (unsigned long long)cache.total_hits, (unsigned long long)cache.total_reused_tokens);
            fflush(stdout);
            continue;
        }
        if (cmd != "G") { printf("E unknown command\n"); fflush(stdout); continue; }
        int max_new, n_stop, n_prompt;
        Sampler S;
        uint64_t seed;
        in >> max_new >> S.temp >> S.top_p >> S.top_k >> seed >> n_stop;
        std::vector<int> stop(n_stop);
        for (auto& x : stop) in >> x;
        in >> n_prompt;
        std::vector<int> prompt(n_prompt);
        for (auto& x : prompt) in >> x;
        S.rng.seed(seed);
        std::vector<int> hints;
        hints.swap(pending_hints);
        if (n_prompt < 1 || n_prompt >= opt.max_ctx) { printf("E prompt length %d\n", n_prompt); fflush(stdout); continue; }
        try {
            // ---- prompt ----
            const auto t0 = clk::now();
            const auto& h = m.tokens();
            int lcp = 0;
            while (lcp < (int)h.size() && lcp < n_prompt && h[lcp] == prompt[lcp]) ++lcp;
            const int want = std::min(lcp, n_prompt - 1);   // the last prompt token is always fed (its logits)
            if (want != m.pos()) {
                const int sp = m.snapshot_pos(0);
                const bool gpu_ok = (sp >= 0 && sp <= want &&
                                     std::equal(snap_tokens.begin(), snap_tokens.begin() + sp, prompt.begin()));
                const int gpu_pos = gpu_ok ? sp : -1;
                PrefixCache::Entry* host_hit = cache.enabled() ? cache.find_best(prompt, n_prompt - 1) : nullptr;
                const int host_pos = host_hit ? host_hit->snap.pos : -1;
                if (host_pos > gpu_pos) {
                    m.restore_host(host_hit->snap);
                    host_hit->last_used = clk::now();
                    host_hit->hits += 1;
                    cache.total_hits += 1;
                    cache.total_reused_tokens += (uint64_t)host_pos;
                } else if (gpu_ok) {
                    m.restore(0);
                } else {
                    m.reset();
                }
            }
            const int reused = m.pos();
            // Build mid-prefill checkpoint positions (explicit harness prefix hints + automatic shared-LCP detection)
            std::vector<int> checkpoints;
            if (cache.enabled()) {
                for (int hp : hints)
                    if (hp > reused && hp < n_prompt && hp >= 128 && !cache.has_prefix(prompt, hp))
                        checkpoints.push_back(hp);
                int best_lcp = 0;
                for (const auto& prev : recent_prompts) {
                    int k = 0;
                    const int lim = std::min((int)prev.size(), n_prompt - 1);
                    while (k < lim && prev[k] == prompt[k]) ++k;
                    if (k > best_lcp) best_lcp = k;
                }
                if (best_lcp > reused && best_lcp < n_prompt && best_lcp >= 256 && !cache.has_prefix(prompt, best_lcp))
                    checkpoints.push_back(best_lcp);
                std::sort(checkpoints.begin(), checkpoints.end());
                checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
            }
            const int first = gen.prefill(prompt, reused, S, checkpoints, [&](int /*cp_pos*/) {
                cache.put(m.save_host());
            });
            m.snapshot(0);
            snap_tokens = prompt;
            if (cache.enabled() && n_prompt >= 256 && (n_prompt - reused >= 128 || !cache.has_prefix(prompt, n_prompt))) {
                cache.put(m.save_host());
            }
            recent_prompts.push_back(prompt);
            if (recent_prompts.size() > 16) recent_prompts.pop_front();
            printf("R %d %d %.1f\n", reused, n_prompt - reused, ms_since(t0));
            fflush(stdout);
            scoria::GenStats st;
            int last_tok = -1;
            gen.generate(first, max_new, opt.max_ctx, S, stop, [&](const int* t, int n) {
                printf("T");
                for (int i = 0; i < n; ++i) printf(" %d", t[i]);
                if (n) last_tok = t[n - 1];
                printf("\n");
                fflush(stdout);
                return true;
            }, st);
            const bool stopped = st.n_gen > 0 && std::find(stop.begin(), stop.end(), last_tok) != stop.end();
            printf("D %s %d %.1f %d %d %d\n", stopped ? "stop" : "length", st.n_gen, st.decode_ms, st.rounds, st.drafted, st.accepted);
            fflush(stdout);
            if (getenv("SCORIA_VERBOSE"))
                fprintf(stderr, "spec: verify %.1f commit %.1f catch-up %.1f chain %.1f ms over %d rounds\n", st.t_verify,
                        st.t_commit, st.t_catch, st.t_chain, st.rounds);
            if (getenv("SCORIA_VERBOSE"))
                for (int M = 2; M <= 8; ++M)
                    if (st.vn[M]) fprintf(stderr, "  verify M=%d: %d x %.2f ms\n", M, st.vn[M], st.vms[M] / st.vn[M]);
        } catch (const std::exception& e) {
            printf("E %s\n", e.what());
            fflush(stdout);
            m.reset();
            snap_tokens.clear();
        }
    }
    return 0;
}
