// Generation on a scoria::Model: prompt feeding (batched, with the MTP layer's cache kept in step) and decoding, plain
// or speculative with MTP drafts. Lossless: greedy output is the same token for token with drafting on or off (the
// verify window is bit-identical to single steps and commit restores the exact state), and sampled output follows
// the target distribution exactly (a greedy draft d is kept with probability p(d), else the token is drawn from p
// with d removed).
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

#include "model.h"

namespace scoria {

// Prompt-lookup ("suffix") drafting: the token history (prompt + output) indexed by 3-gram. A lookup finds the
// earlier occurrence that matches the most trailing tokens and proposes the tokens that followed it. Code edits and
// tool calls repeat long spans of the prompt, and those drafts cost no model work.
struct SuffixIndex {
    static constexpr int N = 3;       // key length
    static constexpr int CAP = 32;    // longest match measured
    static constexpr int CAND = 64;   // most recent occurrences examined
    std::vector<int> h;
    std::unordered_map<uint64_t, std::vector<int>> at;   // key of h[c-N..c) -> continuation index c (ascending)
    static uint64_t key(const int* t) {
        return (uint64_t)(uint32_t)t[0] | (uint64_t)(uint32_t)t[1] << 21 | (uint64_t)(uint32_t)t[2] << 42;
    }
    void push(int t) {
        h.push_back(t);
        const int c = (int)h.size() - 1;
        if (c >= N) at[key(&h[c - N])].push_back(c);
    }
    void truncate(size_t n) {
        while (h.size() > n) {
            const int c = (int)h.size() - 1;
            if (c >= N) {
                auto it = at.find(key(&h[c - N]));
                it->second.pop_back();
                if (it->second.empty()) at.erase(it);
            }
            h.pop_back();
        }
    }
    // make the history equal to t, keeping the common prefix
    void sync(const std::vector<int>& t) {
        size_t l = 0;
        while (l < h.size() && l < t.size() && h[l] == t[l]) ++l;
        truncate(l);
        if (h.empty()) at.reserve(t.size());
        for (size_t i = l; i < t.size(); ++i) push(t[i]);
    }
    // up to maxn tokens that followed the best earlier match of the history's tail; ml = its length in tokens
    int lookup(int maxn, int* out, int& ml) const {
        ml = 0;
        const int E = (int)h.size();
        if (E <= N || maxn < 1) return 0;
        auto it = at.find(key(&h[E - N]));
        if (it == at.end()) return 0;
        const auto& v = it->second;
        int best = -1;
        const int lo = std::max(0, (int)v.size() - CAND);
        for (int i = (int)v.size() - 1; i >= lo; --i) {
            const int c = v[i];
            int j = N;
            while (j < CAP && c - 1 - j >= 0 && h[c - 1 - j] == h[E - 1 - j]) ++j;
            if (j > ml) { ml = j; best = c; if (j == CAP) break; }
        }
        if (best < 0) return 0;
        const int n = std::min(maxn, E - best);
        for (int i = 0; i < n; ++i) out[i] = h[best + i];
        return n;
    }
};

struct Sampler {
    float temp = 0.f, top_p = 1.f;
    int top_k = 0;
    std::mt19937_64 rng;
    bool greedy() const { return temp <= 0.f; }
    // filtered distribution over the 64 candidates (value desc): p[i] for i < n, zero after
    int dist(const float* v, float* p) const {
        const int k = top_k > 0 ? std::min(top_k, 64) : 64;
        double z = 0;
        for (int i = 0; i < k; ++i) { p[i] = (float)std::exp((double)(v[i] - v[0]) / temp); z += p[i]; }
        double c = 0;
        int n = k;
        for (int i = 0; i < k; ++i) {
            c += p[i] / z;
            if (c >= top_p) { n = i + 1; break; }
        }
        double z2 = 0;
        for (int i = 0; i < n; ++i) z2 += p[i];
        for (int i = 0; i < 64; ++i) p[i] = i < n ? (float)(p[i] / z2) : 0.f;
        return n;
    }
    double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
    int draw(const float* p, const int* id, int n) {
        double z = 0;
        for (int i = 0; i < n; ++i) z += p[i];
        const double u = uniform() * z;
        double c = 0;
        for (int i = 0; i < n; ++i) { c += p[i]; if (u < c) return id[i]; }
        for (int i = n - 1; i >= 0; --i) if (p[i] > 0) return id[i];
        return id[0];
    }
    int sample(const float* v, const int* id) {
        if (greedy()) return id[0];
        float p[64];
        const int n = dist(v, p);
        return draw(p, id, n);
    }
};

struct GenStats {
    int n_gen = 0, rounds = 0, drafted = 0, accepted = 0;
    int s_rounds = 0, s_drafted = 0, s_accepted = 0;   // the suffix-drafted rounds among them
    double decode_ms = 0, t_verify = 0, t_commit = 0, t_catch = 0, t_chain = 0;
    double vms[9] = {};
    int vn[9] = {};
};

class Generator {
public:
    // smax: most suffix (prompt-lookup) drafts per round, 0 = off; needs MTP and spec_max >= smax + 1
    Generator(Model& m, int kmax, int smax = 0)
        : m_(m), kmax_(m.has_mtp() ? kmax : 0), smax_(m.has_mtp() && kmax > 0 ? std::min(smax, (int)Model::MMAX - 1) : 0) {
        if (const char* e = getenv("SCORIA_SUFFIX_MIN")) smin_ = std::max((int)SuffixIndex::N, atoi(e));
    }
    int smax() const { return smax_; }
    int kmax() const { return kmax_; }

    // Feed prompt[from..] (the model holds prompt[0..from)) and return the first generated token.
    // Optional sorted `checkpoints` in (from, n) trigger `on_checkpoint(pos)` right after token pos-1 finishes.
    int prefill(const std::vector<int>& prompt, int from, Sampler& S,
                const std::vector<int>& checkpoints = {},
                const std::function<void(int)>& on_checkpoint = nullptr) {
        const int n = (int)prompt.size();
        const int rem = n - from;
        if (smax_) sx_.sync(prompt);
        size_t cpi = 0;
        while (cpi < checkpoints.size() && checkpoints[cpi] <= from) ++cpi;
        if (rem > 16) {
            const int pmax = m_.prefill_max(n, from);
            int argmax = -1;
            for (int p = from; p < n; ) {
                int M = std::min(pmax, n - p);
                const bool hit_cp = (cpi < checkpoints.size() && checkpoints[cpi] < n && p + M >= checkpoints[cpi]);
                if (hit_cp) M = checkpoints[cpi] - p;
                const bool is_last = (p + M == n);
                argmax = m_.prefill_chunk(prompt.data() + p, M, p, is_last, n);
                const int pairs = std::min(M, n - 1 - p);
                if (kmax_ && pairs > 0) m_.mtp_prefill_chunk(0, prompt.data() + p + 1, pairs, p + 1);
                p += M;
                if (hit_cp) {
                    if (on_checkpoint) on_checkpoint(p);
                    ++cpi;
                }
            }
            last_row_ = 0;
            if (S.greedy()) return argmax;
            const float* v; const int* id;
            m_.topk(false, 1, &v, &id);
            return S.sample(v, id);
        }
        std::vector<int> out(Model::MMAX);
        int last_rows = 0;
        for (int p = from; p < n; ) {
            int M = std::min((int)Model::MMAX, n - p);
            const bool hit_cp = (cpi < checkpoints.size() && checkpoints[cpi] < n && p + M >= checkpoints[cpi]);
            if (hit_cp) M = checkpoints[cpi] - p;
            m_.step_batch(prompt.data() + p, M, p, out.data());
            last_rows = M;
            const int pairs = std::min(M, n - 1 - p);   // (h_j, x_{j+1}) for j < n-1; the last row waits for y
            if (kmax_ && pairs > 0) m_.mtp_draft(true, 0, prompt.data() + p + 1, pairs, p + 1);
            p += M;
            if (hit_cp) {
                if (on_checkpoint) on_checkpoint(p);
                ++cpi;
            }
        }
        last_row_ = last_rows - 1;
        if (S.greedy()) return out[last_rows - 1];
        const float* v; const int* id;
        m_.topk(true, last_rows, &v, &id);
        return S.sample(v + 64 * (last_rows - 1), id + 64 * (last_rows - 1));
    }

    // Decode from `first` (sampled, not yet fed). emit(tokens, n) gets every new token in order (first included)
    // and returns false to stop; generation also stops at a stop token or max_new tokens.
    void generate(int first, int max_new, int max_ctx, Sampler& S, const std::vector<int>& stop,
                  const std::function<bool(const int*, int)>& emit, GenStats& st) {
        const auto t0 = std::chrono::steady_clock::now();
        auto is_stop = [&](int t) { return std::find(stop.begin(), stop.end(), t) != stop.end(); };
        // emits toks[0..n) up to and including a stop token; false when generation is over
        auto put = [&](const int* toks, int n) {
            int k = 0;
            bool more = true;
            while (k < n) {
                const bool s = is_stop(toks[k]);
                ++k;
                if (s || st.n_gen + k >= max_new) { more = false; break; }
            }
            st.n_gen += k;
            if (smax_) for (int i = 0; i < k; ++i) sx_.push(toks[i]);
            if (!emit(toks, k)) more = false;
            return more;
        };
        int y = first;
        if (!put(&y, 1)) return finish(st, t0);
        if (!kmax_) {   // plain decoding
            while (m_.pos() + 1 < max_ctx) {
                const int am = m_.step(y, m_.pos());
                ++st.rounds;
                if (S.greedy()) y = am;
                else { const float* v; const int* id; m_.topk(false, 1, &v, &id); y = S.sample(v, id); }
                if (!put(&y, 1)) break;
            }
            return finish(st, t0);
        }
        int k = std::min(kmax_, k_);
        const int wmax = std::max(kmax_, smax_);
        std::vector<int> d(wmax), toks(wmax + 1), out(wmax + 1), nxt(wmax + 1), sd(wmax);
        // sampling: draft i is drawn from the draft head's distribution q_i (same temperature / top-k / top-p),
        // kept with probability min(1, p(d) / q(d)), else replaced by a draw from max(0, p - q) (exact)
        std::vector<float> qp((size_t)(wmax + 1) * 64);
        std::vector<int> qid((size_t)(wmax + 1) * 64);
        auto one_hot = [&](int n) {   // drafts d[0..n) as point masses (q = one-hot)
            if (S.greedy()) return;
            for (int i = 0; i < n; ++i) {
                std::fill(&qp[(size_t)i * 64], &qp[(size_t)i * 64] + 64, 0.f);
                std::fill(&qid[(size_t)i * 64], &qid[(size_t)i * 64] + 64, -1);
                qp[(size_t)i * 64] = 1.f; qid[(size_t)i * 64] = d[i];
            }
        };
        int sb = -1;   // this round's drafts came from the suffix index (acceptance bucket), else -1
        auto draft = [&](int i, bool from_main, int row0, const int* tk, int n, int pos) {
            // default: greedy drafts (q = one-hot). SCORIA_SAMPLED_DRAFT=1 draws drafts from q (measured: no better on
            // code or prose at temperature 1, and it costs a top-k per draft)
            static const bool greedy_drafts = getenv("SCORIA_SAMPLED_DRAFT") == nullptr;
            const int g = m_.mtp_draft(from_main, row0, tk, n, pos, !S.greedy() && !greedy_drafts);
            if (S.greedy()) return g;
            if (greedy_drafts) {   // q = one-hot at the head's argmax (accept with p(d), residual = p without d)
                std::fill(&qp[(size_t)i * 64], &qp[(size_t)i * 64] + 64, 0.f);
                std::fill(&qid[(size_t)i * 64], &qid[(size_t)i * 64] + 64, -1);
                qp[(size_t)i * 64] = 1.f; qid[(size_t)i * 64] = g;
                return g;
            }
            const float* v; const int* id;
            m_.mtp_topk(&v, &id);
            float* q = &qp[(size_t)i * 64];
            std::copy(id, id + 64, &qid[(size_t)i * 64]);
            const int nq = S.dist(v, q);
            return S.draw(q, id, nq);
        };
        int Q = m_.pos();
        d[0] = draft(0, true, last_row_, &y, 1, Q);   // pair (h_{Q-1}, y) at Q -> draft for Q+1
        if (const int ks = pick_suffix(k, max_ctx - Q - 2, sd.data(), sb)) {
            k = ks;
            std::copy(sd.begin(), sd.begin() + k, d.begin());
            one_hot(k);
        } else
            for (int i = 1; i < k; ++i) d[i] = draft(i, false, 0, &d[i - 1], 1, Q + i);
        while (Q + k + 1 < max_ctx) {
            const int M = k + 1;
            toks[0] = y;
            for (int i = 0; i < k; ++i) toks[i + 1] = d[i];
            auto c0 = std::chrono::steady_clock::now();
            m_.step_verify(toks.data(), M, Q, out.data());
            auto c1 = std::chrono::steady_clock::now();
            ++st.rounds;
            st.drafted += k;
            int a = 0, z;
            if (S.greedy()) {
                while (a < k && out[a] == d[a]) ++a;
                z = out[a];
            } else {
                const float* v; const int* id;
                m_.topk(true, M, &v, &id);
                float p[64];
                z = -1;
                for (; a < k; ++a) {
                    const float* va = v + 64 * a;
                    const int* ia = id + 64 * a;
                    const int n = S.dist(va, p);
                    const float* q = &qp[(size_t)a * 64];
                    const int* iq = &qid[(size_t)a * 64];
                    auto qof = [&](int tok) { for (int i = 0; i < 64; ++i) if (iq[i] == tok) return q[i]; return 0.f; };
                    float pd = 0.f;
                    for (int i = 0; i < n; ++i) if (ia[i] == d[a]) { pd = p[i]; break; }
                    const float qd = qof(d[a]);   // > 0: d was drawn from q
                    if (S.uniform() * qd < pd) continue;        // kept with probability min(1, p(d) / q(d))
                    float r[64];
                    double rs = 0;
                    for (int i = 0; i < n; ++i) { r[i] = std::max(0.f, p[i] - qof(ia[i])); rs += r[i]; }
                    z = rs > 0 ? S.draw(r, ia, n) : S.draw(p, ia, n);
                    break;
                }
                if (z < 0) z = S.sample(v + 64 * k, id + 64 * k);
            }
            st.accepted += a;
            if (sb >= 0) { ++st.s_rounds; st.s_drafted += k; st.s_accepted += a; }
            auto c2 = std::chrono::steady_clock::now();
            m_.commit(a);
            auto c3 = std::chrono::steady_clock::now();
            for (int i = 0; i < a; ++i) nxt[i] = d[i];
            nxt[a] = z;
            if (!put(nxt.data(), a + 1)) break;
            auto ms = [](auto u, auto v) { return std::chrono::duration<double, std::milli>(v - u).count(); };
            // adapt the draft length to recent acceptance and measured costs
            if (sb >= 0) {   // geometric acceptance: a kept drafts, then one rejection unless all k were kept
                ssucc_[sb] = 0.95 * ssucc_[sb] + a;
                sfail_[sb] = 0.95 * sfail_[sb] + (a < k ? 1 : 0);
            }
            else acc_ = 0.85 * acc_ + 0.15 * ((double)a / k);
            note_round(k, ms(c0, c3));
            k = pick_k();
            Q = m_.pos();
            auto c4 = std::chrono::steady_clock::now();
            {
                const int ks = pick_suffix(k, max_ctx - Q - 2, sd.data(), sb);
                if (ks) k = ks;
            }
            if (sb >= 0) {   // suffix drafts: the MTP layer still catches up on the committed rows
                if (fused_chain_) { int g; m_.mtp_chain(nxt.data(), a + 1, Q - a, 1, &g); }
                else draft(0, true, 0, nxt.data(), a + 1, Q - a);
                std::copy(sd.begin(), sd.begin() + k, d.begin());
                one_hot(k);
                note_catch(ms(c4, std::chrono::steady_clock::now()));
            } else if (fused_chain_) {   // catch-up + chained drafts in one graph
                m_.mtp_chain(nxt.data(), a + 1, Q - a, k, d.data());
                if (!S.greedy())   // greedy drafts: q = one-hot at each
                    for (int i = 0; i < k; ++i) {
                        std::fill(&qp[(size_t)i * 64], &qp[(size_t)i * 64] + 64, 0.f);
                        std::fill(&qid[(size_t)i * 64], &qid[(size_t)i * 64] + 64, -1);
                        qp[(size_t)i * 64] = 1.f; qid[(size_t)i * 64] = d[i];
                    }
                note_draft(k, ms(c4, std::chrono::steady_clock::now()));
            } else {
                // MTP catch-up on the committed rows with the main model's states
                d[0] = draft(0, true, 0, nxt.data(), a + 1, Q - a);
                for (int i = 1; i < k; ++i) d[i] = draft(i, false, 0, &d[i - 1], 1, Q + i);   // chain
                note_draft(k, ms(c4, std::chrono::steady_clock::now()));
            }
            auto c5 = std::chrono::steady_clock::now();
            st.vms[M] += ms(c0, c1); st.vn[M]++;
            st.t_verify += ms(c0, c1); st.t_commit += ms(c2, c3); st.t_chain += ms(c4, c5);
            y = z;
        }
        finish(st, t0);
    }

private:
    // suffix drafts (at most cap) for the next round when they promise more tokens per ms than k MTP drafts; returns their count (0 = draft with MTP) and sets the acceptance bucket
    int pick_suffix(int k, int cap, int* out, int& bucket) {
        bucket = -1;
        if (!smax_ || cap < 1) return 0;
        int ml = 0;
        const int n = sx_.lookup(std::min(smax_, cap), out, ml);
        if (n < 1 || ml < smin_) {
            static const bool trace = getenv("SCORIA_SUFFIX_TRACE") != nullptr;
            if (trace) fprintf(stderr, "sfx miss ml=%d n=%d\n", ml, n);
            return 0;
        }
        const int b = ml < 6 ? 0 : ml < 12 ? 1 : 2;
        const double as = std::min(0.98, std::max(0.05, ssucc_[b] / (ssucc_[b] + sfail_[b])));
        const double am = std::min(0.98, std::max(0.05, acc_));
        const double vm = (1 - std::pow(am, k + 1)) / (1 - am) / round_ms(k);
        int best = 0;
        double bv = vm;
        for (int j = 1; j <= n; ++j) {
            const double v = (1 - std::pow(as, j + 1)) / (1 - as) / verify_ms(j);
            if (v > bv) { bv = v; best = j; }
        }
        // retry a long match now and then, so a bucket whose estimate fell can recover
        if (!best && ml >= 12 && ++sdecl_ % 16 == 0) best = n;
        if (best) bucket = b;
        static const bool trace = getenv("SCORIA_SUFFIX_TRACE") != nullptr;
        if (trace)
            fprintf(stderr, "sfx ml=%2d n=%d as=%.2f am=%.2f k=%d vm=%.3f -> %d\n", ml, n, as, am, k, vm, best);
        return best;
    }
    double verify_ms(int k) const {   // verify + commit for k drafts, plus the MTP catch-up of a suffix round
        return (k < (int)rms_.size() && rms_[k] > 0 ? rms_[k] : 6.1 + 1.9 * k) + (cms_ > 0 ? cms_ : 0.6);
    }
    void note_catch(double ms) { cms_ = cms_ > 0 ? 0.9 * cms_ + 0.1 * ms : ms; }
    SuffixIndex sx_;
    int smax_ = 0, smin_ = SuffixIndex::N;
    // per-draft acceptance of suffix drafts by match length (<6, <12, more): decayed kept / rejected counts
    double ssucc_[3] = {2, 6, 9}, sfail_[3] = {2, 2, 1};
    int sdecl_ = 0;
    double cms_ = 0;
    void finish(GenStats& st, std::chrono::steady_clock::time_point t0) {
        st.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        k_ = std::max(1, std::min(kmax_, pick_k()));
    }
    // draft length with the most expected tokens per ms: per-draft acceptance acc_ (EMA), round time per k measured
    // (EMA of verify + commit + drafting; seeded with the XTX's q4 numbers)
    int pick_k() const {
        static const int fixed = getenv("SCORIA_FIXK") ? atoi(getenv("SCORIA_FIXK")) : 0;
        if (fixed) return std::min(fixed, kmax_);
        int best = 1;
        double bv = 0;
        const double al = std::min(0.98, std::max(0.05, acc_));
        for (int k = 1; k <= kmax_; ++k) {
            const double tok = (1 - std::pow(al, k + 1)) / (1 - al);
            if (tok / round_ms(k) > bv) { bv = tok / round_ms(k); best = k; }
        }
        return best;
    }
    // verify + commit for k drafts, plus drafting k (catch-up and k - 1 chained), each an EMA per k
    double round_ms(int k) const {
        return (k < (int)rms_.size() && rms_[k] > 0 ? rms_[k] : 6.1 + 1.9 * k) +
               (k < (int)dms_.size() && dms_[k] > 0 ? dms_[k] : 0.5 + 0.3 * (k - 1));
    }
    void note_draft(int k, double ms) {
        if ((int)dms_.size() <= k) dms_.resize(k + 1, 0.0);
        dms_[k] = dms_[k] > 0 ? 0.9 * dms_[k] + 0.1 * ms : ms;
    }
    std::vector<double> dms_;
    const bool fused_chain_ = getenv("SCORIA_CHAIN_LOOP") == nullptr && getenv("SCORIA_SAMPLED_DRAFT") == nullptr;
    void note_round(int k, double ms) {
        if ((int)rms_.size() <= k) rms_.resize(k + 1, 0.0);
        rms_[k] = rms_[k] > 0 ? 0.9 * rms_[k] + 0.1 * ms : ms;
    }
    std::vector<double> rms_;
    Model& m_;
    int kmax_;
    int k_ = 3, last_row_ = 0;
    double acc_ = 0.7;
};

}  // namespace scoria
