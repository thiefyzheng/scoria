// Generation on a scoria::Model: prompt feeding (batched, with the MTP layer's cache kept in step) and decoding, plain
// or speculative with MTP drafts. Lossless: greedy output is the same token for token with drafting on or off (the
// verify window is bit-identical to single steps and commit restores the exact state), and sampled output follows
// the target distribution exactly (a greedy draft d is kept with probability p(d), else the token is drawn from p
// with d removed).
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <random>
#include <vector>

#include "model.h"

namespace scoria {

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
    double decode_ms = 0, t_verify = 0, t_commit = 0, t_catch = 0, t_chain = 0;
    double vms[9] = {};
    int vn[9] = {};
};

class Generator {
public:
    Generator(Model& m, int kmax) : m_(m), kmax_((m.has_mtp() || m.has_dflash()) ? kmax : 0) {
        if (m.has_dflash() && kmax_ > 7) kmax_ = 7;
    }
    int kmax() const { return kmax_; }

    // Feed prompt[from..] (the model holds prompt[0..from)) and return the first generated token.
    // Optional sorted `checkpoints` in (from, n) trigger `on_checkpoint(pos)` right after token pos-1 finishes.
    int prefill(const std::vector<int>& prompt, int from, Sampler& S,
                const std::vector<int>& checkpoints = {},
                const std::function<void(int)>& on_checkpoint = nullptr) {
        const int n = (int)prompt.size();
        const int rem = n - from;
        size_t cpi = 0;
        while (cpi < checkpoints.size() && checkpoints[cpi] <= from) ++cpi;
        if (rem > 16) {
            if (m_.has_dflash()) m_.dflash_reset();
            const int pmax = m_.prefill_max(n, from);
            int argmax = -1;
            for (int p = from; p < n; ) {
                int M = std::min(pmax, n - p);
                const bool hit_cp = (cpi < checkpoints.size() && checkpoints[cpi] < n && p + M >= checkpoints[cpi]);
                if (hit_cp) M = checkpoints[cpi] - p;
                const bool is_last = (p + M == n);
                argmax = m_.prefill_chunk(prompt.data() + p, M, p, is_last, n);
                const int pairs = std::min(M, n - 1 - p);
                if (kmax_ && m_.has_mtp() && pairs > 0) m_.mtp_prefill_chunk(0, prompt.data() + p + 1, pairs, p + 1);
                p += M;
                if (hit_cp) {
                    if (on_checkpoint) on_checkpoint(p);
                    ++cpi;
                }
            }
            if (m_.has_dflash()) m_.dflash_feed_prefill();
            last_row_ = 0;
            if (S.greedy()) return argmax;
            const float* v; const int* id;
            m_.topk(false, 1, &v, &id);
            return S.sample(v, id);
        }
        if (m_.has_dflash()) m_.dflash_reset();
        std::vector<int> out(Model::MMAX);
        int last_rows = 0;
        for (int p = from; p < n; ) {
            int M = std::min((int)Model::MMAX, n - p);
            const bool hit_cp = (cpi < checkpoints.size() && checkpoints[cpi] < n && p + M >= checkpoints[cpi]);
            if (hit_cp) M = checkpoints[cpi] - p;
            m_.step_batch(prompt.data() + p, M, p, out.data());
            last_rows = M;
            const int pairs = std::min(M, n - 1 - p);   // (h_j, x_{j+1}) for j < n-1; the last row waits for y
            if (kmax_ && m_.has_mtp() && pairs > 0) m_.mtp_draft(true, 0, prompt.data() + p + 1, pairs, p + 1);
            if (m_.has_dflash()) m_.dflash_feed_prefill();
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
        if (m_.has_dflash()) {   // DFlash2 speculative decoding on RTX 5060M (adaptive truncation k in 1..kmax_)
            int d_all[7] = {};
            float p_all[7] = {};
            std::vector<int> toks(8), out(8), nxt(8);
            auto pick_df_k = [&](const float* pr) -> int {
                static const int fixed = getenv("SCORIA_FIXK") ? atoi(getenv("SCORIA_FIXK")) : 0;
                if (fixed) return std::min(fixed, kmax_);
                int best = 1;
                double bv = 0.0, surv = 1.0, etok = 1.0;
                for (int kk = 1; kk <= kmax_; ++kk) {
                    const double pj = std::clamp((double)pr[kk - 1], 0.05, 0.99);
                    surv *= pj;
                    etok += surv;
                    const double r_ms = (kk < (int)rms_.size() && rms_[kk] > 0 ? rms_[kk] : 6.1 + 1.9 * kk) +
                                        (df_ms_ > 0 ? df_ms_ : 1.4);
                    if (etok / r_ms > bv) { bv = etok / r_ms; best = kk; }
                }
                return best;
            };
            int Q = m_.pos();
            auto d0 = std::chrono::steady_clock::now();
            m_.dflash_draft(0, 0, y, Q, d_all, p_all);
            df_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
            int k = pick_df_k(p_all);
            while (Q + k + 1 < max_ctx) {
                const int M = k + 1;
                toks[0] = y;
                for (int i = 0; i < k; ++i) toks[i + 1] = d_all[i];
                auto c0 = std::chrono::steady_clock::now();
                m_.step_verify(toks.data(), M, Q, out.data());
                auto c1 = std::chrono::steady_clock::now();
                ++st.rounds;
                st.drafted += k;
                int a = 0, z = -1;
                if (S.greedy()) {
                    while (a < k && out[a] == d_all[a]) ++a;
                    z = out[a];
                } else {
                    const float* v; const int* id;
                    m_.topk(true, M, &v, &id);
                    float p[64];
                    for (; a < k; ++a) {
                        const float* va = v + 64 * a;
                        const int* ia = id + 64 * a;
                        const int n = S.dist(va, p);
                        float pd = 0.f;
                        for (int i = 0; i < n; ++i) if (ia[i] == d_all[a]) { pd = p[i]; break; }
                        if (S.uniform() < pd) continue;
                        float r[64];
                        double rs = 0;
                        for (int i = 0; i < n; ++i) { r[i] = (ia[i] == d_all[a]) ? 0.f : p[i]; rs += r[i]; }
                        z = rs > 0 ? S.draw(r, ia, n) : S.draw(p, ia, n);
                        break;
                    }
                    if (z < 0) z = S.sample(v + 64 * k, id + 64 * k);
                }
                st.accepted += a;
                auto c2 = std::chrono::steady_clock::now();
                m_.commit(a);
                auto c3 = std::chrono::steady_clock::now();
                for (int i = 0; i < a; ++i) nxt[i] = d_all[i];
                nxt[a] = z;
                if (!put(nxt.data(), a + 1)) break;
                auto ms = [](auto u, auto v) { return std::chrono::duration<double, std::milli>(v - u).count(); };
                note_round(k, ms(c0, c3));
                const int Q_prev = Q;
                Q = m_.pos();
                auto c4 = std::chrono::steady_clock::now();
                m_.dflash_draft(a + 1, Q_prev, z, Q, d_all, p_all);
                auto c5 = std::chrono::steady_clock::now();
                const double dm = ms(c4, c5);
                df_ms_ = df_ms_ > 0 ? 0.9 * df_ms_ + 0.1 * dm : dm;
                k = pick_df_k(p_all);
                st.vms[M] += ms(c0, c1); st.vn[M]++;
                st.t_verify += ms(c0, c1); st.t_commit += ms(c2, c3); st.t_chain += dm;
                y = z;
            }
            return finish(st, t0);
        }
        int k = std::min(kmax_, k_);
        std::vector<int> d(kmax_), toks(kmax_ + 1), out(kmax_ + 1), nxt(kmax_ + 1);
        // sampling: draft i is drawn from the draft head's distribution q_i (same temperature / top-k / top-p),
        // kept with probability min(1, p(d) / q(d)), else replaced by a draw from max(0, p - q) (exact)
        std::vector<float> qp((size_t)(kmax_ + 1) * 64);
        std::vector<int> qid((size_t)(kmax_ + 1) * 64);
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
            auto c2 = std::chrono::steady_clock::now();
            m_.commit(a);
            auto c3 = std::chrono::steady_clock::now();
            for (int i = 0; i < a; ++i) nxt[i] = d[i];
            nxt[a] = z;
            if (!put(nxt.data(), a + 1)) break;
            auto ms = [](auto u, auto v) { return std::chrono::duration<double, std::milli>(v - u).count(); };
            // adapt the draft length to recent acceptance and measured costs
            acc_ = 0.85 * acc_ + 0.15 * ((double)a / k);
            note_round(k, ms(c0, c3));
            k = pick_k();
            Q = m_.pos();
            auto c4 = std::chrono::steady_clock::now();
            if (fused_chain_) {   // catch-up + chained drafts in one graph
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
    double df_ms_ = 0.0;
};

}  // namespace scoria
