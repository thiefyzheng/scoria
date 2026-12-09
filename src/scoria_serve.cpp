// scoria-serve: the engine worker behind tools/serve.py (HTTP front end, tokenizer, chat protocol).
// Line protocol, one request at a time:
//   stdin : G <max_new> <temp> <top_p> <top_k> <seed> <n_stop> <stop ids...> <n_prompt> <prompt ids...>
//   stdout: R <reused> <prefilled> <prefill_ms>          after the prompt is in
//           T <id> [<id> ...]                             generated tokens, in order (streamed)
//           D <reason> <n_gen> <decode_ms> <steps> <drafted> <accepted>   done; reason stop | length
// Prefix reuse: the model keeps the tokens it has consumed; a prompt that extends them continues from there, one that
// diverges after the last prompt's end rewinds to the checkpoint taken there, anything else starts over.
// usage: scoria-serve PACK [--ctx N] [--kv 8|16] [--mtp K] [--draft-vocab FILE]
//   --mtp K: speculative decoding with up to K MTP drafts per step (adaptive)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: scoria-serve PACK [--ctx N] [--kv 8|16] [--mtp K] [--draft-vocab FILE]\n"); return 2; }
    scoria::ModelOptions opt;
    opt.max_ctx = 65536;
    int kmax = 0;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--ctx") && i + 1 < argc) opt.max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) opt.kv_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp") && i + 1 < argc) kmax = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--draft-vocab") && i + 1 < argc) opt.draft_vocab = argv[++i];
    }
    opt.mtp = kmax > 0;
    opt.lock_ple = true;
    for (int i = 2; i < argc; ++i) if (!strcmp(argv[i], "--no-lock")) opt.lock_ple = false;
    opt.spec_max = kmax > 0 ? kmax + 1 : 0;
    scoria::Model m(argv[1], opt);
    scoria::Generator gen(m, kmax);
    m.warmup();
    fprintf(stderr, "scoria-serve: loaded, ctx %d, K/V %s\n", opt.max_ctx, m.kv_int8() ? "int8" : "fp16");
    printf("READY %d\n", opt.max_ctx);
    fflush(stdout);
    std::vector<int> snap_tokens;   // the tokens the checkpoint in slot 0 was taken after
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "Q") break;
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
                if (sp >= 0 && sp <= want && std::equal(snap_tokens.begin(), snap_tokens.begin() + sp, prompt.begin()))
                    m.restore(0);
                else
                    m.reset();
            }
            const int reused = m.pos();
            const int first = gen.prefill(prompt, reused, S);
            m.snapshot(0);
            snap_tokens = prompt;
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
