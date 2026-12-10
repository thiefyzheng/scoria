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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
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
    }
    opt.mtp = kmax > 0;
    opt.lock_ple = true;
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--no-lock")) opt.lock_ple = false;
    opt.spec_max = kmax > 0 ? kmax + 1 : 0;
    scoria::Model m(argv[1], opt);
    scoria::Generator gen(m, kmax);
    m.warmup();
    fprintf(stderr, "scoria-serve: loaded, ctx %d, K/V %s, prefix cache %zu MiB (ttl %d s)\n",
            opt.max_ctx, m.kv_int8() ? "int8" : "fp16", cache.budget_bytes >> 20, cache.ttl_sec);
    printf("READY %d\n", opt.max_ctx);
    fflush(stdout);
    std::vector<int> snap_tokens;   // the tokens the GPU checkpoint in slot 0 was taken after
    std::vector<int> pending_hints; // prefix checkpoint hints from P command
    std::string pending_vis_path;   // optional /dev/shm vision embeddings + 3D pos from V command
    int pending_vis_delta = 0;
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
        if (cmd == "V") {
            in >> pending_vis_path >> pending_vis_delta;
            continue;
        }
        if (cmd == "VS") {
            int k = 3;
            in >> k;
            m.suspend_5060m(k);
            printf("OK\n");
            fflush(stdout);
            continue;
        }
        if (cmd == "VR") {
            m.resume_5060m();
            printf("OK\n");
            fflush(stdout);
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
        std::string vis_path;
        vis_path.swap(pending_vis_path);
        const int vis_delta = pending_vis_delta;
        pending_vis_delta = 0;
        if (n_prompt < 1 || n_prompt >= opt.max_ctx) {
            if (!vis_path.empty()) std::remove(vis_path.c_str());
            printf("E prompt length %d\n", n_prompt); fflush(stdout); continue;
        }
        try {
            // Load optional 5060M vision embeddings + 3D mRoPE positions from shm file
            const bool has_vis = !vis_path.empty();
            std::vector<float> vis_emb;
            std::vector<int> vis_pos3;
            int n_img_tok = 0, n_pos3 = 0;
            int first_img = n_prompt;
            if (has_vis) {
                FILE* vf = fopen(vis_path.c_str(), "rb");
                if (!vf) throw std::runtime_error("cannot open vision shm: " + vis_path);
                int hdr[2] = {};
                if (fread(hdr, 4, 2, vf) != 2) { fclose(vf); std::remove(vis_path.c_str()); throw std::runtime_error("bad vision shm header"); }
                n_img_tok = hdr[0]; n_pos3 = hdr[1];
                vis_emb.resize((size_t)n_img_tok * 2048);
                vis_pos3.resize((size_t)n_pos3 * 3);
                if (n_img_tok > 0 && fread(vis_emb.data(), 4, vis_emb.size(), vf) != vis_emb.size()) {
                    fclose(vf); std::remove(vis_path.c_str()); throw std::runtime_error("truncated vision embeds");
                }
                if (n_pos3 > 0 && fread(vis_pos3.data(), 4, vis_pos3.size(), vf) != vis_pos3.size()) {
                    fclose(vf); std::remove(vis_path.c_str()); throw std::runtime_error("truncated vision pos3");
                }
                fclose(vf);
                std::remove(vis_path.c_str());
                for (int i = 0; i < n_prompt; ++i) if (prompt[i] == scoria::Model::IMAGE_TOKEN_ID) { first_img = i; break; }
            }
            // ---- prompt ----
            const auto t0 = clk::now();
            const int max_reuse = has_vis ? std::min(first_img, n_prompt - 1) : (n_prompt - 1);
            const auto& h = m.tokens();
            int lcp = 0;
            while (lcp < (int)h.size() && lcp < max_reuse && h[lcp] == prompt[lcp]) ++lcp;
            const int want = lcp;
            if (want != m.pos()) {
                const int sp = m.snapshot_pos(0);
                const bool gpu_ok = (sp >= 0 && sp <= want &&
                                     std::equal(snap_tokens.begin(), snap_tokens.begin() + sp, prompt.begin()));
                const int gpu_pos = gpu_ok ? sp : -1;
                PrefixCache::Entry* host_hit = cache.enabled() ? cache.find_best(prompt, max_reuse) : nullptr;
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
            if (has_vis) {
                m.set_vision_input(vis_emb.data(), n_img_tok, vis_pos3.data(), n_pos3, vis_delta);
            }
            // Build mid-prefill checkpoint positions (explicit harness prefix hints + automatic shared-LCP detection)
            std::vector<int> checkpoints;
            if (cache.enabled()) {
                for (int hp : hints)
                    if (hp > reused && hp <= max_reuse && hp >= 128 && !cache.has_prefix(prompt, hp))
                        checkpoints.push_back(hp);
                if (!has_vis) {
                    int best_lcp = 0;
                    for (const auto& prev : recent_prompts) {
                        int k = 0;
                        const int lim = std::min((int)prev.size(), n_prompt - 1);
                        while (k < lim && prev[k] == prompt[k]) ++k;
                        if (k > best_lcp) best_lcp = k;
                    }
                    if (best_lcp > reused && best_lcp < n_prompt && best_lcp >= 256 && !cache.has_prefix(prompt, best_lcp))
                        checkpoints.push_back(best_lcp);
                }
                std::sort(checkpoints.begin(), checkpoints.end());
                checkpoints.erase(std::unique(checkpoints.begin(), checkpoints.end()), checkpoints.end());
            }
            const int first = gen.prefill(prompt, reused, S, checkpoints, [&](int /*cp_pos*/) {
                cache.put(m.save_host());
            });
            if (has_vis) m.clear_vision_input();
            if (!has_vis) {
                m.snapshot(0);
                snap_tokens = prompt;
                if (cache.enabled() && n_prompt >= 256 && (n_prompt - reused >= 128 || !cache.has_prefix(prompt, n_prompt))) {
                    cache.put(m.save_host());
                }
                recent_prompts.push_back(prompt);
                if (recent_prompts.size() > 16) recent_prompts.pop_front();
            } else {
                snap_tokens.clear();
            }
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
