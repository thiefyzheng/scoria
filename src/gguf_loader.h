// Streaming GGUF loader and in-memory SoA repacker for Scoria (Qwen4-35B-A3B).
// Supports single and multi-shard GGUF v2/v3 files with zero intermediate .scoria files on disk.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "pack.h"

namespace scoria {

struct GgufShard {
    int fd = -1;
    uint8_t* map = nullptr;
    size_t len = 0;
    ~GgufShard();
};

struct GgufRawTensor {
    std::string name;
    int32_t type = 0;       // ggml_type
    std::vector<uint64_t> ne;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
    size_t shard_idx = 0;
};

struct GgufState {
    std::vector<std::unique_ptr<GgufShard>> shards;
    std::map<std::string, GgufRawTensor> raw;
    // Owned host buffers for small host-read tensors (norms, i64 PLE constants, embed_tokens bf16, lm_head, mixers)
    std::vector<std::vector<uint8_t>> owned_host;

    // Recipe describing how a Scoria GPU tensor is streamed/repacked from GGUF raw tensor(s).
    struct Job {
        std::string scoria_name;
        std::string enc;
        enum Kind {
            EXPERT_KQ,          // lossless kq_repack (Q4_K/Q5_K/Q6_K)
            EXPERT_QUANT,       // dequant -> q4g32 or q5g64 (e.g., IQ4_XS/IQ4_NL/Q4_0/Q5_0/Q8_0)
            DENSE_I8G64,        // dequant -> i8g64 [N, K]
            DENSE_I8G64_T,      // dequant [N, K] -> transposed i8g64_t [K, Np] (pad Np=272 or 256)
            GDN_QKV,            // split rows 0..8191 of attn_qkv_gate (unpermute V heads 4096..8191) -> i8g64
            GDN_Z,              // split rows 8192..12287 of attn_qkv_gate (unpermute 32 heads) -> i8g64
            GDN_OUT,            // ssm_out [2048, 4096] unpermute 32 col heads -> i8g64
            GDN_A,              // rows 32..63 of ssm_beta_alpha (unpermute 32 heads) -> bf16
            GDN_B,              // rows 0..31 of ssm_beta_alpha (unpermute 32 heads) -> bf16
            INDEXER_QK,         // concat [indexer.q_proj; indexer.k_proj] -> i8g64
            MTP_FC_EMB,         // cols 0..2047 of nextn.eh_proj -> i8g64
            MTP_FC_HID,         // cols 2048..4095 of nextn.eh_proj -> i8g64
            HEAD_Q6G32,         // output.weight -> q6g32
            RAW_BF16,           // dequant -> bf16 (router, shared_expert_gate)
            OWNED_HOST_COPY,    // already built in owned_host (f32 norms, conv1d, A_log, dt_bias, mixers)
        } kind = OWNED_HOST_COPY;
        std::string src1;
        std::string src2;       // for INDEXER_QK
        int N = 0, K = 0, E = 1, Np = 0;
        bool keep_host = false; // also retain repacked parts in owned_host (e.g. lm_head for MTP dhead_)
    };

    std::map<std::string, Job> jobs;
};

// Parse GGUF file (and sibling shards if multi-shard), populate config_json, tensors, and GgufState.
std::unique_ptr<GgufState> load_nano(const std::string& path);

std::unique_ptr<GgufState> gguf_load(const std::string& path,
                                     std::string& config_json,
                                     std::map<std::string, Tensor>& tensors);

// Stream-repack and upload all selected GPU tensors directly into dev_base (no disk write).
double gguf_upload(GgufState& st,
                   std::map<std::string, Tensor>& tensors,
                   void*& dev_base,
                   const std::function<bool(const Tensor&)>& want,
                   const std::vector<std::vector<std::string>>& fuse);

// Advise the OS to page out non-PLE / non-host-embed GGUF shard pages after upload.
size_t gguf_pageout_non_ple(const GgufState& st, const std::map<std::string, Tensor>& tensors);

// Quickly inspect a .gguf or .scoria file header and return its architecture (e.g. "qwen4exp", "muse-glimmer").
std::string peek_arch(const std::string& path);

// Dequantize a single GGML row of length K into f32 (for host-RAM token_embd lookup).
void gguf_dequant_row(const uint8_t* src, int32_t ggml_type, int K, float* dst);
size_t gguf_row_bytes(int32_t ggml_type, int K);

}  // namespace scoria
