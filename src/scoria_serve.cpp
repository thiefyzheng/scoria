// scoria-serve: the engine worker behind tools/serve.py (HTTP front end, tokenizer, chat protocol).
// Line protocol, one request at a time:
//   stdin : [P <n_hints> <pos...>]                        optional prefix checkpoint positions for next G
//           G <max_new> <temp> <top_p> <top_k> <seed> <n_stop> <stop ids...> <n_prompt> <prompt ids...>
//           C                                             cancel in-flight generation (no-op if idle)
//           S                                             query prefix-cache stats
//   stdout: R <reused> <prefilled> <prefill_ms>          after the prompt is in
//           T <id> [<id> ...]                             generated tokens, in order (streamed)
//           D <reason> <n_gen> <decode_ms> <steps> <drafted> <accepted>   done; reason stop | length | cancel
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
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

#include "model.h"
#include "spec.h"

using scoria::Sampler;

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

namespace {

static constexpr int CACHE_BLK_TOK = 512;
static constexpr int CACHE_BLK_GRP = CACHE_BLK_TOK / 4;

struct DiskHeaderV2 {
    char magic[8];          // "SCKV0002"
    uint64_t pack_sig;
    int32_t pos;
    int32_t rope_delta;
    uint8_t kv8;
    uint8_t has_mtp;
    uint16_t n_qsa;
    int32_t blk_tok;
    uint32_t n_blk;
    uint8_t pinned;
    uint8_t pad[3];
    uint64_t n_state;
    uint64_t n_last_res;
    uint64_t n_tail_blob;
};

static int64_t epoch_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

static uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct KVLayout {
    size_t pos, ng, kv_tok, sc_tok, ik_grp, tail_bytes, per_layer, n_qsa;
    static KVLayout from(int pos_i, bool kv8, size_t blob_bytes) {
        KVLayout L{};
        L.pos = (size_t)pos_i;
        L.ng = L.pos / 4;
        L.kv_tok = kv8 ? (2 * 256) : (2 * 256 * 2);
        L.sc_tok = kv8 ? (2 * 8 * 2) : 0;
        L.ik_grp = 128 * 2;
        L.tail_bytes = 4 * 128 * 4;
        L.per_layer = 2 * L.pos * L.kv_tok + 2 * L.pos * L.sc_tok + L.ng * L.ik_grp + L.tail_bytes;
        L.n_qsa = (L.per_layer > 0) ? (blob_bytes / L.per_layer) : 0;
        return L;
    }
    size_t block_bytes(int blk_tok) const {
        const size_t bg = (size_t)blk_tok / 4;
        return n_qsa * (2 * (size_t)blk_tok * kv_tok + 2 * (size_t)blk_tok * sc_tok + bg * ik_grp);
    }
    size_t tail_blob_bytes(int blk_tok) const {
        const size_t rem = pos % (size_t)blk_tok;
        const size_t rem_ng = rem / 4;
        return n_qsa * (2 * rem * kv_tok + 2 * rem * sc_tok + rem_ng * ik_grp + tail_bytes);
    }
};

// Extract token block [b*blk_tok .. (b+1)*blk_tok) across all QSA layers from layer-major kv_blob.
static void extract_kv_block(const uint8_t* kv_blob, const KVLayout& L, int b, int blk_tok, std::vector<uint8_t>& out) {
    const size_t t0 = (size_t)b * (size_t)blk_tok, g0 = t0 / 4, bg = (size_t)blk_tok / 4;
    const size_t k_sz = (size_t)blk_tok * L.kv_tok, s_sz = (size_t)blk_tok * L.sc_tok, i_sz = bg * L.ik_grp;
    out.resize(L.block_bytes(blk_tok));
    uint8_t* dst = out.data();
    for (size_t l = 0; l < L.n_qsa; ++l) {
        const uint8_t* base = kv_blob + l * L.per_layer;
        const uint8_t* K = base;
        const uint8_t* V = K + L.pos * L.kv_tok;
        const uint8_t* Ks = V + L.pos * L.kv_tok;
        const uint8_t* Vs = Ks + L.pos * L.sc_tok;
        const uint8_t* Ik = Vs + L.pos * L.sc_tok;
        std::memcpy(dst, K + t0 * L.kv_tok, k_sz); dst += k_sz;
        std::memcpy(dst, V + t0 * L.kv_tok, k_sz); dst += k_sz;
        if (s_sz) {
            std::memcpy(dst, Ks + t0 * L.sc_tok, s_sz); dst += s_sz;
            std::memcpy(dst, Vs + t0 * L.sc_tok, s_sz); dst += s_sz;
        }
        std::memcpy(dst, Ik + g0 * L.ik_grp, i_sz); dst += i_sz;
    }
}

// Scatter a block back into layer-major kv_blob at token block index b.
static void scatter_kv_block(const uint8_t* src, const KVLayout& L, int b, int blk_tok, uint8_t* kv_blob) {
    const size_t t0 = (size_t)b * (size_t)blk_tok, g0 = t0 / 4, bg = (size_t)blk_tok / 4;
    const size_t k_sz = (size_t)blk_tok * L.kv_tok, s_sz = (size_t)blk_tok * L.sc_tok, i_sz = bg * L.ik_grp;
    for (size_t l = 0; l < L.n_qsa; ++l) {
        uint8_t* base = kv_blob + l * L.per_layer;
        uint8_t* K = base;
        uint8_t* V = K + L.pos * L.kv_tok;
        uint8_t* Ks = V + L.pos * L.kv_tok;
        uint8_t* Vs = Ks + L.pos * L.sc_tok;
        uint8_t* Ik = Vs + L.pos * L.sc_tok;
        std::memcpy(K + t0 * L.kv_tok, src, k_sz); src += k_sz;
        std::memcpy(V + t0 * L.kv_tok, src, k_sz); src += k_sz;
        if (s_sz) {
            std::memcpy(Ks + t0 * L.sc_tok, src, s_sz); src += s_sz;
            std::memcpy(Vs + t0 * L.sc_tok, src, s_sz); src += s_sz;
        }
        std::memcpy(Ik + g0 * L.ik_grp, src, i_sz); src += i_sz;
    }
}

// Extract remainder tokens [n_blk*blk_tok .. pos) + open-group tail across all QSA layers.
static void extract_kv_tail(const uint8_t* kv_blob, const KVLayout& L, int blk_tok, std::vector<uint8_t>& out) {
    const size_t t0 = (L.pos / (size_t)blk_tok) * (size_t)blk_tok, g0 = t0 / 4;
    const size_t rem = L.pos - t0, rem_ng = rem / 4;
    const size_t k_sz = rem * L.kv_tok, s_sz = rem * L.sc_tok, i_sz = rem_ng * L.ik_grp;
    out.resize(L.tail_blob_bytes(blk_tok));
    uint8_t* dst = out.data();
    for (size_t l = 0; l < L.n_qsa; ++l) {
        const uint8_t* base = kv_blob + l * L.per_layer;
        const uint8_t* K = base;
        const uint8_t* V = K + L.pos * L.kv_tok;
        const uint8_t* Ks = V + L.pos * L.kv_tok;
        const uint8_t* Vs = Ks + L.pos * L.sc_tok;
        const uint8_t* Ik = Vs + L.pos * L.sc_tok;
        const uint8_t* tail = Ik + L.ng * L.ik_grp;
        if (k_sz) { std::memcpy(dst, K + t0 * L.kv_tok, k_sz); dst += k_sz; }
        if (k_sz) { std::memcpy(dst, V + t0 * L.kv_tok, k_sz); dst += k_sz; }
        if (s_sz) { std::memcpy(dst, Ks + t0 * L.sc_tok, s_sz); dst += s_sz; }
        if (s_sz) { std::memcpy(dst, Vs + t0 * L.sc_tok, s_sz); dst += s_sz; }
        if (i_sz) { std::memcpy(dst, Ik + g0 * L.ik_grp, i_sz); dst += i_sz; }
        std::memcpy(dst, tail, L.tail_bytes); dst += L.tail_bytes;
    }
}

// Scatter remainder tokens + open-group tail back into layer-major kv_blob.
static void scatter_kv_tail(const uint8_t* src, const KVLayout& L, int blk_tok, uint8_t* kv_blob) {
    const size_t t0 = (L.pos / (size_t)blk_tok) * (size_t)blk_tok, g0 = t0 / 4;
    const size_t rem = L.pos - t0, rem_ng = rem / 4;
    const size_t k_sz = rem * L.kv_tok, s_sz = rem * L.sc_tok, i_sz = rem_ng * L.ik_grp;
    for (size_t l = 0; l < L.n_qsa; ++l) {
        uint8_t* base = kv_blob + l * L.per_layer;
        uint8_t* K = base;
        uint8_t* V = K + L.pos * L.kv_tok;
        uint8_t* Ks = V + L.pos * L.kv_tok;
        uint8_t* Vs = Ks + L.pos * L.sc_tok;
        uint8_t* Ik = Vs + L.pos * L.sc_tok;
        uint8_t* tail = Ik + L.ng * L.ik_grp;
        if (k_sz) { std::memcpy(K + t0 * L.kv_tok, src, k_sz); src += k_sz; }
        if (k_sz) { std::memcpy(V + t0 * L.kv_tok, src, k_sz); src += k_sz; }
        if (s_sz) { std::memcpy(Ks + t0 * L.sc_tok, src, s_sz); src += s_sz; }
        if (s_sz) { std::memcpy(Vs + t0 * L.sc_tok, src, s_sz); src += s_sz; }
        if (i_sz) { std::memcpy(Ik + g0 * L.ik_grp, src, i_sz); src += i_sz; }
        std::memcpy(tail, src, L.tail_bytes); src += L.tail_bytes;
    }
}

struct PrefixCache {
    struct BlockInfo {
        std::string path;
        size_t bytes = 0;
        int refcnt = 0;
    };
    struct Entry {
        int pos = 0;
        std::vector<int> tokens;
        scoria::HostSnapshot snap;        // populated only in RAM mode
        std::string disk_path;            // populated only in SSD mode
        std::vector<uint64_t> blk_hashes; // content-addressed block refs in SSD mode
        size_t file_bytes = 0;            // .sckv size in SSD mode, or snap.bytes() in RAM mode
        int64_t last_used = 0;            // epoch seconds
        int hits = 0;
        bool pinned = false;              // exempt from TTL expiry & LRU eviction (harness / multi-hit prefixes)
        bool ram_hot = false;             // small pinned prefix also kept warm in RAM for ~15ms restore
    };

    size_t budget_bytes = 4096ull << 20;   // 4 GiB default
    int ttl_sec = 1800;                    // 30 min TTL default
    std::string dir;                       // empty = host RAM; non-empty = SSD persistent cache
    std::string blk_dir;                   // dir + "/blocks"
    uint64_t pack_sig = 0;
    bool kv8 = false;
    bool has_mtp = false;
    size_t used_bytes = 0;                 // deduplicated physical bytes (snapshots + unique blocks)
    uint64_t total_hits = 0;
    uint64_t total_reused_tokens = 0;
    std::vector<Entry> entries;
    std::unordered_map<uint64_t, BlockInfo> blocks;

    bool enabled() const { return budget_bytes > 0; }
    bool disk_mode() const { return !dir.empty(); }

    std::string block_path(uint64_t h) const {
        char buf[32];
        snprintf(buf, sizeof(buf), "%016llx.blk", (unsigned long long)h);
        return blk_dir + "/" + buf;
    }

    void remove_entry(size_t idx) {
        Entry& e = entries[idx];
        if (!e.disk_path.empty()) std::remove(e.disk_path.c_str());
        used_bytes = (used_bytes >= e.file_bytes) ? (used_bytes - e.file_bytes) : 0;
        for (uint64_t bh : e.blk_hashes) {
            auto it = blocks.find(bh);
            if (it != blocks.end()) {
                it->second.refcnt -= 1;
                if (it->second.refcnt <= 0) {
                    std::remove(it->second.path.c_str());
                    used_bytes = (used_bytes >= it->second.bytes) ? (used_bytes - it->second.bytes) : 0;
                    blocks.erase(it);
                }
            }
        }
        entries.erase(entries.begin() + idx);
    }

    void init_disk(const std::string& cache_dir, const std::string& pack_path, bool model_kv8, bool model_mtp) {
        dir = cache_dir;
        blk_dir = dir + "/blocks";
        kv8 = model_kv8;
        has_mtp = model_mtp;
        struct stat st{};
        uint64_t fsz = (stat(pack_path.c_str(), &st) == 0) ? (uint64_t)st.st_size : 0;
        pack_sig = fnv1a_bytes(pack_path.data(), pack_path.size());
        pack_sig = fnv1a_bytes(&fsz, sizeof(fsz), pack_sig);
        uint8_t flags[2] = {(uint8_t)kv8, (uint8_t)has_mtp};
        pack_sig = fnv1a_bytes(flags, sizeof(flags), pack_sig);
        if (!enabled() || dir.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(blk_dir, ec);
        if (ec) {
            fprintf(stderr, "prefix-cache: failed to create %s (%s); falling back to RAM\n",
                    blk_dir.c_str(), ec.message().c_str());
            dir.clear();
            blk_dir.clear();
            return;
        }
        // 1. Index existing block files
        for (const auto& de : std::filesystem::directory_iterator(blk_dir, ec)) {
            if (!de.is_regular_file()) continue;
            const std::string fn = de.path().filename().string();
            const std::string fp = de.path().string();
            if (fn.size() > 4 && fn.compare(fn.size() - 4, 4, ".tmp") == 0) {
                std::remove(fp.c_str());
                continue;
            }
            if (fn.size() != 20 || fn.compare(16, 4, ".blk") != 0) continue;
            uint64_t bh = strtoull(fn.substr(0, 16).c_str(), nullptr, 16);
            struct stat bst{};
            if (stat(fp.c_str(), &bst) == 0) blocks[bh] = BlockInfo{fp, (size_t)bst.st_size, 0};
        }
        // 2. Scan snapshot metadata files
        const int64_t now = epoch_now();
        int expired = 0;
        for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
            if (!de.is_regular_file()) continue;
            const std::string p = de.path().string();
            if (p.size() > 4 && p.compare(p.size() - 4, 4, ".tmp") == 0) {
                std::remove(p.c_str());
                continue;
            }
            if (p.size() <= 5 || p.compare(p.size() - 5, 5, ".sckv") != 0) continue;
            struct stat fst{};
            if (stat(p.c_str(), &fst) != 0) continue;
            const int64_t mtime = (int64_t)fst.st_mtime;
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) continue;
            DiskHeaderV2 hdr{};
            if (fread(&hdr, sizeof(hdr), 1, f) != 1 || std::memcmp(hdr.magic, "SCKV0002", 8) != 0 ||
                hdr.pos <= 0 || hdr.pack_sig != pack_sig || (hdr.kv8 != 0) != kv8 || (hdr.has_mtp != 0) != has_mtp ||
                hdr.blk_tok == 0 || (hdr.blk_tok % 4) != 0 || hdr.n_qsa == 0 ||
                hdr.n_blk != (uint32_t)(hdr.pos / (int)hdr.blk_tok)) {
                fclose(f);
                continue;
            }
            if (hdr.pinned == 0 && ttl_sec > 0 && (now - mtime) > ttl_sec) {
                fclose(f);
                std::remove(p.c_str());
                ++expired;
                continue;
            }
            std::vector<int> toks((size_t)hdr.pos);
            std::vector<uint64_t> bhs((size_t)hdr.n_blk);
            bool ok = fread(toks.data(), sizeof(int), toks.size(), f) == toks.size() &&
                      (bhs.empty() || fread(bhs.data(), sizeof(uint64_t), bhs.size(), f) == bhs.size());
            fclose(f);
            if (!ok) {
                std::remove(p.c_str());
                continue;
            }
            bool all_present = true;
            for (uint64_t bh : bhs) {
                if (blocks.find(bh) == blocks.end()) { all_present = false; break; }
            }
            if (!all_present) {
                std::remove(p.c_str());
                continue;
            }
            for (uint64_t bh : bhs) {
                auto& bi = blocks[bh];
                if (bi.refcnt == 0) used_bytes += bi.bytes;
                bi.refcnt += 1;
            }
            Entry e;
            e.pos = hdr.pos;
            e.tokens = std::move(toks);
            e.disk_path = p;
            e.blk_hashes = std::move(bhs);
            e.file_bytes = (size_t)fst.st_size;
            e.last_used = mtime;
            e.pinned = hdr.pinned != 0;
            used_bytes += e.file_bytes;
            entries.push_back(std::move(e));
        }
        // 3. Garbage-collect orphaned block files
        int orphans = 0;
        for (auto it = blocks.begin(); it != blocks.end(); ) {
            if (it->second.refcnt == 0) {
                std::remove(it->second.path.c_str());
                it = blocks.erase(it);
                ++orphans;
            } else {
                ++it;
            }
        }
        evict_to_budget(0);
        size_t n_pinned = 0;
        for (const auto& e : entries) if (e.pinned) ++n_pinned;
        fprintf(stderr, "prefix-cache SSD (%s): loaded %zu entries (%zu pinned), %zu shared blocks (%.1f / %.1f MiB, ttl %d s, purged %d expired, %d orphan blks)\n",
                dir.c_str(), entries.size(), n_pinned, blocks.size(), used_bytes / 1048576.0, budget_bytes / 1048576.0, ttl_sec, expired, orphans);
    }

    void evict_to_budget(size_t extra_bytes) {
        while (used_bytes + extra_bytes > budget_bytes && !entries.empty()) {
            size_t victim = entries.size();
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].pinned) continue;
                if (victim == entries.size() || entries[i].last_used < entries[victim].last_used) victim = i;
            }
            if (victim == entries.size()) break;   // only pinned entries remain
            remove_entry(victim);
        }
    }

    void mark_pinned_on_disk(Entry& e) {
        if (e.pinned) return;
        e.pinned = true;
        if (e.disk_path.empty()) return;
        FILE* f = fopen(e.disk_path.c_str(), "r+b");
        if (!f) return;
        DiskHeaderV2 hdr{};
        if (fread(&hdr, sizeof(hdr), 1, f) == 1 && std::memcmp(hdr.magic, "SCKV0002", 8) == 0) {
            hdr.pinned = 1;
            rewind(f);
            fwrite(&hdr, sizeof(hdr), 1, f);
            fflush(f);
        }
        fclose(f);
    }

    void purge_expired() {
        if (ttl_sec <= 0 || entries.empty()) return;
        const int64_t now = epoch_now();
        for (size_t i = 0; i < entries.size(); ) {
            if (!entries[i].pinned && (now - entries[i].last_used) > ttl_sec) remove_entry(i);
            else ++i;
        }
    }

    bool has_prefix(const std::vector<int>& prompt, int pos) const {
        for (const auto& e : entries)
            if (e.pos == pos && std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin()))
                return true;
        return false;
    }

    // Find the longest cached prefix with pos <= max_pos that exactly matches prompt[0..pos).
    Entry* find_best(const std::vector<int>& prompt, int max_pos) {
        purge_expired();
        Entry* best = nullptr;
        for (auto& e : entries) {
            if (e.pos <= max_pos && (!best || e.pos > best->pos)) {
                if (std::equal(e.tokens.begin(), e.tokens.end(), prompt.begin()))
                    best = &e;
            }
        }
        return best;
    }

    const scoria::HostSnapshot* load_snap(Entry& e, scoria::HostSnapshot& tmp) {
        const int64_t now = epoch_now();
        e.last_used = now;
        e.hits += 1;
        if (e.hits >= 2 && !e.pinned) mark_pinned_on_disk(e);
        if (!disk_mode() || e.ram_hot) return &e.snap;
        FILE* f = fopen(e.disk_path.c_str(), "rb");
        if (!f) return nullptr;
        DiskHeaderV2 hdr{};
        if (fread(&hdr, sizeof(hdr), 1, f) != 1 || std::memcmp(hdr.magic, "SCKV0002", 8) != 0 ||
            hdr.pos <= 0 || hdr.blk_tok == 0 || (hdr.blk_tok % 4) != 0 || hdr.n_qsa == 0 ||
            hdr.n_blk != (uint32_t)(hdr.pos / (int)hdr.blk_tok)) {
            fclose(f);
            return nullptr;
        }
        tmp.pos = hdr.pos;
        tmp.rope_delta = hdr.rope_delta;
        tmp.kv8 = hdr.kv8 != 0;
        tmp.has_mtp = hdr.has_mtp != 0;
        tmp.tokens.resize((size_t)hdr.pos);
        std::vector<uint64_t> bhs((size_t)hdr.n_blk);
        tmp.state.resize((size_t)hdr.n_state);
        tmp.last_res.resize((size_t)hdr.n_last_res);
        std::vector<uint8_t> tail_blob((size_t)hdr.n_tail_blob);
        bool ok = fread(tmp.tokens.data(), sizeof(int), tmp.tokens.size(), f) == tmp.tokens.size() &&
                  (bhs.empty() || fread(bhs.data(), sizeof(uint64_t), bhs.size(), f) == bhs.size()) &&
                  fread(tmp.state.data(), sizeof(float), tmp.state.size(), f) == tmp.state.size() &&
                  fread(tmp.last_res.data(), sizeof(float), tmp.last_res.size(), f) == tmp.last_res.size() &&
                  fread(tail_blob.data(), 1, tail_blob.size(), f) == tail_blob.size();
        fclose(f);
        if (!ok) return nullptr;

        KVLayout L = KVLayout::from(hdr.pos, tmp.kv8, 0);
        L.n_qsa = hdr.n_qsa;
        if (tail_blob.size() != L.tail_blob_bytes(hdr.blk_tok)) return nullptr;
        tmp.kv_blob.resize(L.n_qsa * L.per_layer);
        std::vector<uint8_t> blk_buf(L.block_bytes(hdr.blk_tok));
        for (uint32_t b = 0; b < hdr.n_blk; ++b) {
            FILE* bf = fopen(block_path(bhs[b]).c_str(), "rb");
            if (!bf) return nullptr;
            const bool bok = fread(blk_buf.data(), 1, blk_buf.size(), bf) == blk_buf.size();
            fclose(bf);
            if (!bok) return nullptr;
            scatter_kv_block(blk_buf.data(), L, (int)b, hdr.blk_tok, tmp.kv_blob.data());
        }
        scatter_kv_tail(tail_blob.data(), L, hdr.blk_tok, tmp.kv_blob.data());
        utime(e.disk_path.c_str(), nullptr);
        if (e.pinned && !e.ram_hot && tmp.bytes() <= (256ull << 20)) {
            e.snap = tmp;
            e.ram_hot = true;
        }
        return &tmp;
    }

    void drop_entry(const Entry* ptr) {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (&entries[i] == ptr) { remove_entry(i); return; }
        }
    }

    void put(scoria::HostSnapshot&& snap, bool pin = false) {
        if (!enabled() || snap.pos <= 0) return;
        purge_expired();
        const int64_t now = epoch_now();
        for (auto& e : entries) {
            if (e.pos == snap.pos && e.tokens == snap.tokens) {
                e.last_used = now;
                if (pin && !e.pinned) mark_pinned_on_disk(e);
                if (!e.disk_path.empty()) utime(e.disk_path.c_str(), nullptr);
                return;
            }
        }
        if (!disk_mode()) {
            const size_t sz = snap.bytes();
            if (sz > budget_bytes) return;
            evict_to_budget(sz);
            if (!pin && used_bytes + sz > budget_bytes) return;
            Entry e;
            e.pos = snap.pos;
            e.tokens = snap.tokens;
            e.file_bytes = sz;
            e.snap = std::move(snap);
            e.last_used = now;
            e.pinned = pin;
            used_bytes += e.file_bytes;
            entries.push_back(std::move(e));
            return;
        }

        // SSD content-addressed block mode: compute cumulative prefix hash per CACHE_BLK_TOK block.
        const KVLayout L = KVLayout::from(snap.pos, snap.kv8, snap.kv_blob.size());
        const int n_blk = snap.pos / CACHE_BLK_TOK;
        std::vector<uint64_t> bhs((size_t)n_blk);
        uint64_t rh = pack_sig;
        size_t new_blk_bytes = 0;
        const size_t blk_sz = L.block_bytes(CACHE_BLK_TOK);
        for (int b = 0; b < n_blk; ++b) {
            rh = fnv1a_bytes(snap.tokens.data() + (size_t)b * CACHE_BLK_TOK, (size_t)CACHE_BLK_TOK * sizeof(int), rh);
            bhs[b] = rh;
            if (blocks.find(rh) == blocks.end()) new_blk_bytes += blk_sz;
        }
        std::vector<uint8_t> tail_blob;
        extract_kv_tail(snap.kv_blob.data(), L, CACHE_BLK_TOK, tail_blob);
        const size_t snap_file_sz = sizeof(DiskHeaderV2) + snap.tokens.size() * sizeof(int) +
                                    bhs.size() * sizeof(uint64_t) + snap.state.size() * sizeof(float) +
                                    snap.last_res.size() * sizeof(float) + tail_blob.size();
        const size_t delta_bytes = snap_file_sz + new_blk_bytes;
        if (delta_bytes > budget_bytes) return;
        evict_to_budget(delta_bytes);
        if (!pin && used_bytes + delta_bytes > budget_bytes) return;

        // Write ONLY blocks not already present on SSD (reusing identical prefix blocks with zero writes!)
        std::vector<uint8_t> blk_buf;
        std::vector<uint64_t> newly_written;
        for (int b = 0; b < n_blk; ++b) {
            const uint64_t bh = bhs[b];
            if (blocks.find(bh) != blocks.end()) continue;
            extract_kv_block(snap.kv_blob.data(), L, b, CACHE_BLK_TOK, blk_buf);
            const std::string bp = block_path(bh);
            const std::string btmp = bp + ".tmp";
            FILE* bf = fopen(btmp.c_str(), "wb");
            if (!bf) { for (uint64_t x : newly_written) std::remove(block_path(x).c_str()); return; }
            const bool bok = fwrite(blk_buf.data(), 1, blk_buf.size(), bf) == blk_buf.size() && fflush(bf) == 0;
            fclose(bf);
            if (!bok || std::rename(btmp.c_str(), bp.c_str()) != 0) {
                std::remove(btmp.c_str());
                for (uint64_t x : newly_written) std::remove(block_path(x).c_str());
                return;
            }
            newly_written.push_back(bh);
        }

        // Write snapshot metadata + recurrent state + partial tail atomically
        const uint64_t sh = fnv1a_bytes(snap.tokens.data(), snap.tokens.size() * sizeof(int), pack_sig);
        char name[64];
        snprintf(name, sizeof(name), "%016llx_%d.sckv", (unsigned long long)sh, snap.pos);
        const std::string final_path = dir + "/" + name;
        const std::string tmp_path = final_path + ".tmp";
        FILE* f = fopen(tmp_path.c_str(), "wb");
        if (!f) { for (uint64_t x : newly_written) std::remove(block_path(x).c_str()); return; }
        DiskHeaderV2 hdr{};
        std::memcpy(hdr.magic, "SCKV0002", 8);
        hdr.pack_sig = pack_sig;
        hdr.pos = snap.pos;
        hdr.rope_delta = snap.rope_delta;
        hdr.kv8 = snap.kv8 ? 1 : 0;
        hdr.has_mtp = snap.has_mtp ? 1 : 0;
        hdr.n_qsa = (uint16_t)L.n_qsa;
        hdr.blk_tok = CACHE_BLK_TOK;
        hdr.n_blk = (uint32_t)bhs.size();
        hdr.pinned = pin ? 1 : 0;
        hdr.n_state = snap.state.size();
        hdr.n_last_res = snap.last_res.size();
        hdr.n_tail_blob = tail_blob.size();
        bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
                  fwrite(snap.tokens.data(), sizeof(int), snap.tokens.size(), f) == snap.tokens.size() &&
                  (bhs.empty() || fwrite(bhs.data(), sizeof(uint64_t), bhs.size(), f) == bhs.size()) &&
                  fwrite(snap.state.data(), sizeof(float), snap.state.size(), f) == snap.state.size() &&
                  fwrite(snap.last_res.data(), sizeof(float), snap.last_res.size(), f) == snap.last_res.size() &&
                  fwrite(tail_blob.data(), 1, tail_blob.size(), f) == tail_blob.size() &&
                  fflush(f) == 0;
        fclose(f);
        if (!ok || std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            for (uint64_t x : newly_written) std::remove(block_path(x).c_str());
            return;
        }
        // Commit block refcounts & accounting
        for (uint64_t bh : newly_written) {
            blocks[bh] = BlockInfo{block_path(bh), blk_sz, 0};
            used_bytes += blk_sz;
        }
        for (uint64_t bh : bhs) blocks[bh].refcnt += 1;
        Entry e;
        e.pos = snap.pos;
        e.tokens = snap.tokens;
        e.disk_path = final_path;
        e.blk_hashes = std::move(bhs);
        e.file_bytes = snap_file_sz;
        e.last_used = now;
        e.pinned = pin;
        if (pin && snap.bytes() <= (256ull << 20)) {
            e.snap = std::move(snap);
            e.ram_hot = true;
        }
        used_bytes += e.file_bytes;
        entries.push_back(std::move(e));
    }
};

}  // namespace

static void print_usage(FILE* f) {
    fprintf(f,
            "usage: scoria-serve PACK [--profile iq5|q5-stream|q5k-max|desktop|ram32] [--ctx N] [--kv 8|16]\n"
            "                    [--kv-stream | --no-kv-stream] [--kv-cache-g N]\n"
            "                    [--mtp K] [--dflash DIR] [--draft-vocab FILE]\n"
            "                    [--cache-mb N] [--cache-ttl SEC] [--cache-dir DIR]\n"
            "                    [--no-lock] [-h|--help]\n");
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
    scoria::ModelOptions opt;
    opt.max_ctx = 65536;
    opt.lock_ple = true;
    int kmax = 0;
    PrefixCache cache;
    bool ctx_set = false, kv_set = false, cache_g_set = false;
    int kv_stream_arg = -1;
    std::string profile, cache_dir;
    auto need_arg = [&](int& i, const char* flag) -> const char* {
        if (i + 1 >= argc) {
            fprintf(stderr, "scoria-serve: missing value for '%s'\n", flag);
            print_usage(stderr);
            std::exit(2);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--ctx")) { opt.max_ctx = atoi(need_arg(i, "--ctx")); ctx_set = true; }
        else if (!strcmp(argv[i], "--kv")) { opt.kv_bits = atoi(need_arg(i, "--kv")); kv_set = true; }
        else if (!strcmp(argv[i], "--kv-stream")) kv_stream_arg = 1;
        else if (!strcmp(argv[i], "--no-kv-stream")) kv_stream_arg = 0;
        else if (!strcmp(argv[i], "--kv-cache-g")) { opt.kv_cache_g = atoi(need_arg(i, "--kv-cache-g")); cache_g_set = true; }
        else if (!strcmp(argv[i], "--profile")) profile = need_arg(i, "--profile");
        else if (!strcmp(argv[i], "--mtp")) kmax = atoi(need_arg(i, "--mtp"));
        else if (!strcmp(argv[i], "--dflash")) opt.dflash_dir = need_arg(i, "--dflash");
        else if (!strcmp(argv[i], "--draft-vocab")) opt.draft_vocab = need_arg(i, "--draft-vocab");
        else if (!strcmp(argv[i], "--cache-mb")) cache.budget_bytes = (size_t)std::max(0, atoi(need_arg(i, "--cache-mb"))) << 20;
        else if (!strcmp(argv[i], "--cache-ttl")) cache.ttl_sec = std::max(0, atoi(need_arg(i, "--cache-ttl")));
        else if (!strcmp(argv[i], "--cache-dir")) cache_dir = need_arg(i, "--cache-dir");
        else if (!strcmp(argv[i], "--no-lock")) opt.lock_ple = false;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "scoria-serve: unknown option '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        } else if (!pack) {
            pack = argv[i];
        } else {
            fprintf(stderr, "scoria-serve: unexpected argument '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }
    if (!pack) {
        print_usage(stderr);
        return 2;
    }
    if (!profile.empty() && !scoria::apply_profile(profile, opt, ctx_set, kv_set, cache_g_set)) {
        fprintf(stderr, "unknown --profile '%s' (expected: iq5 | q5-stream | q5k-max | desktop | ram32)\n", profile.c_str());
        return 2;
    }
    if (kv_stream_arg >= 0) opt.kv_stream = kv_stream_arg;
    if (!opt.dflash_dir.empty()) {
        if (kmax <= 0) kmax = 7;
        opt.mtp = false;   // DFlash2 on 5060M replaces XTX MTP (reclaims ~737 MiB XTX VRAM)
        opt.spec_max = std::min(kmax, 7) + 1;
    } else {
        opt.mtp = kmax > 0;
        opt.spec_max = kmax > 0 ? kmax + 1 : 0;
    }
    scoria::Model m(pack, opt);
    if (!cache_dir.empty()) cache.init_disk(cache_dir, pack, m.kv_int8(), opt.mtp);
    scoria::Generator gen(m, kmax);
    m.warmup();
    m.prefill_max();   // allocate the prefill buffers now, not on the first request
    fprintf(stderr, "scoria-serve: loaded, ctx %d, K/V %s, prefix cache %zu MiB (%s, ttl %d s)\n",
            opt.max_ctx, m.kv_int8() ? "int8" : "fp16", cache.budget_bytes >> 20,
            cache.disk_mode() ? cache.dir.c_str() : "RAM", cache.ttl_sec);
    printf("READY %d\n", opt.max_ctx);
    fflush(stdout);
    std::vector<int> snap_tokens;   // the tokens the GPU checkpoint in slot 0 was taken after
    std::vector<uint64_t> snap_vis_hashes;   // per-image-token embedding hashes in slot 0
    std::vector<uint64_t> live_vis_hashes;   // per-image-token embedding hashes in live m.tokens()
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
        if (cmd == "C") continue;   // late cancel after D already emitted: harmless no-op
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
        int max_new = 0, n_stop = 0, n_prompt = 0;
        Sampler S;
        uint64_t seed = 0;
        std::vector<int> hints;
        hints.swap(pending_hints);
        std::string vis_path;
        vis_path.swap(pending_vis_path);
        const int vis_delta = pending_vis_delta;
        pending_vis_delta = 0;
        auto cleanup_vis = [&]() { if (!vis_path.empty()) { std::remove(vis_path.c_str()); vis_path.clear(); } };
        if (!(in >> max_new >> S.temp >> S.top_p >> S.top_k >> seed >> n_stop) || max_new < 0 || n_stop < 0 || n_stop > 1024) {
            cleanup_vis();
            printf("E bad G header\n"); fflush(stdout); continue;
        }
        std::vector<int> stop((size_t)n_stop);
        bool ok = true;
        for (auto& x : stop) { if (!(in >> x)) { ok = false; break; } }
        if (!ok || !(in >> n_prompt) || n_prompt < 1 || n_prompt >= opt.max_ctx) {
            cleanup_vis();
            printf("E prompt length %d\n", n_prompt); fflush(stdout); continue;
        }
        std::vector<int> prompt((size_t)n_prompt);
        for (auto& x : prompt) { if (!(in >> x)) { ok = false; break; } }
        if (!ok) {
            cleanup_vis();
            printf("E truncated prompt\n"); fflush(stdout); continue;
        }
        S.rng.seed(seed);
        try {
            // Load optional 5060M vision embeddings + 3D mRoPE positions from shm file
            const bool has_vis = !vis_path.empty();
            std::vector<float> vis_emb;
            std::vector<int> vis_pos3;
            std::vector<uint64_t> cur_vis_hashes;
            int n_img_tok = 0, n_pos3 = 0;
            int first_img = n_prompt;
            if (has_vis) {
                FILE* vf = fopen(vis_path.c_str(), "rb");
                if (!vf) throw std::runtime_error("cannot open vision shm: " + vis_path);
                int hdr[2] = {};
                if (fread(hdr, 4, 2, vf) != 2) { fclose(vf); std::remove(vis_path.c_str()); throw std::runtime_error("bad vision shm header"); }
                n_img_tok = hdr[0]; n_pos3 = hdr[1];
                if (n_img_tok < 0 || n_pos3 < 0 || n_img_tok > opt.max_ctx || n_pos3 > opt.max_ctx) {
                    fclose(vf); std::remove(vis_path.c_str()); throw std::runtime_error("bad vision shm counts");
                }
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
                cur_vis_hashes.resize((size_t)n_img_tok);
                for (int k = 0; k < n_img_tok; ++k)
                    cur_vis_hashes[k] = fnv1a_bytes(vis_emb.data() + (size_t)k * 2048, 2048 * sizeof(float));
                for (int i = 0; i < n_prompt; ++i) if (prompt[i] == scoria::Model::IMAGE_TOKEN_ID) { first_img = i; break; }
            }
            // ---- prompt ----
            const auto t0 = clk::now();
            const int host_max_reuse = has_vis ? std::min(first_img, n_prompt - 1) : (n_prompt - 1);
            const auto& h = m.tokens();
            int lcp = 0;
            {
                size_t img_i = 0;
                const int lim = std::min((int)h.size(), n_prompt - 1);
                while (lcp < lim && h[lcp] == prompt[lcp]) {
                    if (prompt[lcp] == scoria::Model::IMAGE_TOKEN_ID) {
                        if (img_i >= live_vis_hashes.size() || img_i >= cur_vis_hashes.size() ||
                            live_vis_hashes[img_i] != cur_vis_hashes[img_i]) break;
                        ++img_i;
                    }
                    ++lcp;
                }
            }
            const int want = lcp;
            if (want != m.pos()) {
                const int sp = m.snapshot_pos(0);
                bool gpu_ok = (sp >= 0 && sp <= n_prompt - 1 && (int)snap_tokens.size() >= sp);
                if (gpu_ok) {
                    size_t img_i = 0;
                    for (int i = 0; i < sp; ++i) {
                        if (snap_tokens[i] != prompt[i]) { gpu_ok = false; break; }
                        if (prompt[i] == scoria::Model::IMAGE_TOKEN_ID) {
                            if (img_i >= snap_vis_hashes.size() || img_i >= cur_vis_hashes.size() ||
                                snap_vis_hashes[img_i] != cur_vis_hashes[img_i]) { gpu_ok = false; break; }
                            ++img_i;
                        }
                    }
                }
                const int gpu_pos = gpu_ok ? sp : -1;
                PrefixCache::Entry* host_hit = cache.enabled() ? cache.find_best(prompt, host_max_reuse) : nullptr;
                const int host_pos = host_hit ? host_hit->pos : -1;
                if (host_pos > gpu_pos) {
                    scoria::HostSnapshot disk_tmp;
                    if (const auto* snap = cache.load_snap(*host_hit, disk_tmp)) {
                        m.restore_host(*snap);
                        live_vis_hashes.clear();
                        cache.total_hits += 1;
                        cache.total_reused_tokens += (uint64_t)host_pos;
                    } else {
                        cache.drop_entry(host_hit);
                        if (gpu_ok) {
                            m.restore(0);
                            live_vis_hashes = snap_vis_hashes;
                        } else {
                            m.reset();
                            live_vis_hashes.clear();
                        }
                    }
                } else if (gpu_ok) {
                    m.restore(0);
                    live_vis_hashes = snap_vis_hashes;
                } else {
                    m.reset();
                    live_vis_hashes.clear();
                }
            }
            const int reused = m.pos();
            if (has_vis) {
                int reused_imgs = 0;
                for (int i = 0; i < reused; ++i)
                    if (prompt[i] == scoria::Model::IMAGE_TOKEN_ID) ++reused_imgs;
                const int rem_imgs = std::max(0, n_img_tok - reused_imgs);
                const float* emb_ptr = rem_imgs > 0 ? (vis_emb.data() + (size_t)reused_imgs * 2048) : nullptr;
                m.set_vision_input(emb_ptr, rem_imgs, vis_pos3.data(), n_pos3, vis_delta);
            }
            // Build mid-prefill checkpoint positions (explicit harness prefix hints + automatic shared-LCP detection)
            std::vector<int> checkpoints;
            if (cache.enabled()) {
                for (int hp : hints)
                    if (hp > reused && hp <= host_max_reuse && hp >= 128 && !cache.has_prefix(prompt, hp))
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
            const int first = gen.prefill(prompt, reused, S, checkpoints, [&](int cp_pos) {
                const bool is_hint = std::find(hints.begin(), hints.end(), cp_pos) != hints.end();
                cache.put(m.save_host(), is_hint);
            });
            if (has_vis) m.clear_vision_input();
            m.snapshot(0);
            snap_tokens = prompt;
            snap_vis_hashes = cur_vis_hashes;
            live_vis_hashes = cur_vis_hashes;
            // The prompt's host checkpoint is saved after the reply (below): copying the state and writing it to
            // the SSD took 90-300 ms, and the first token waited for it.
            bool save_prompt = false;
            if (!has_vis) {
                save_prompt = cache.enabled() && n_prompt >= 256 &&
                              (n_prompt - reused >= 128 || !cache.has_prefix(prompt, n_prompt));
                recent_prompts.push_back(prompt);
                if (recent_prompts.size() > 16) recent_prompts.pop_front();
            }
            printf("R %d %d %.1f\n", reused, n_prompt - reused, ms_since(t0));
            fflush(stdout);
            auto poll_cancel = []() -> bool {
                if (std::cin.rdbuf()->in_avail() <= 0) {
                    struct pollfd pfd{STDIN_FILENO, POLLIN, 0};
                    if (poll(&pfd, 1, 0) <= 0) return false;
                    if ((pfd.revents & (POLLHUP | POLLERR)) && !(pfd.revents & POLLIN)) return true;
                    if (!(pfd.revents & POLLIN)) return false;
                }
                const int ch = std::cin.peek();
                if (ch == std::char_traits<char>::eof()) return true;
                if (ch == 'C') {
                    std::string dummy;
                    std::getline(std::cin, dummy);
                    return true;
                }
                return false;
            };
            scoria::GenStats st;
            int last_tok = -1;
            bool cancelled = false;
            gen.generate(first, max_new, opt.max_ctx, S, stop, [&](const int* t, int n) {
                printf("T");
                for (int i = 0; i < n; ++i) printf(" %d", t[i]);
                if (n) last_tok = t[n - 1];
                printf("\n");
                fflush(stdout);
                if (poll_cancel()) { cancelled = true; return false; }
                return true;
            }, st);
            const bool stopped = st.n_gen > 0 && std::find(stop.begin(), stop.end(), last_tok) != stop.end();
            const char* reason = stopped ? "stop" : (cancelled ? "cancel" : "length");
            if (getenv("SCORIA_DF_STATS"))
                fprintf(stderr, "df_stats: rounds=%d verify=%.1fms commit=%.1fms draft=%.1fms (%.2fms/rd)\n",
                        st.rounds, st.t_verify, st.t_commit, st.t_chain, st.rounds ? st.t_chain / st.rounds : 0.0);
            printf("D %s %d %.1f %d %d %d\n", reason, st.n_gen, st.decode_ms, st.rounds, st.drafted, st.accepted);
            fflush(stdout);
            if (save_prompt && m.snapshot_pos(0) == n_prompt) cache.put(m.save_host(0));
            if (getenv("SCORIA_VERBOSE"))
                fprintf(stderr, "spec: verify %.1f commit %.1f catch-up %.1f chain %.1f ms over %d rounds\n", st.t_verify,
                        st.t_commit, st.t_catch, st.t_chain, st.rounds);
            if (getenv("SCORIA_VERBOSE"))
                for (int M = 2; M <= 8; ++M)
                    if (st.vn[M]) fprintf(stderr, "  verify M=%d: %d x %.2f ms\n", M, st.vn[M], st.vms[M] / st.vn[M]);
        } catch (const std::exception& e) {
            printf("E %s\n", e.what());
            fflush(stdout);
            m.clear_vision_input();
            m.reset();
            snap_tokens.clear();
            snap_vis_hashes.clear();
            live_vis_hashes.clear();
        }
    }
    return 0;
}
