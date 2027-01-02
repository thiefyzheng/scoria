// TensorFold Nano DFlash2, native BF16 safetensors. Included inside nano.cpp
// to share the engine's HIP stream and move-only device buffers.
__global__ void nano_capture(const float* x, const float* w, float* dst) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    x += (size_t)blockIdx.y * kStreams;
    dst += (size_t)blockIdx.y * 5 * kEmb;
    dst[c] = x[3*c] * w[0] + x[3*c+1] * w[1] + x[3*c+2] * w[2];
}

// One wave per output, sharing each weight row across the two prefill tokens.
template<int Rows>
__global__ void nano_draft_gemv(const uint16_t* w, const float* x, float* y, int k, int stride) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
    float acc[Rows]{};
    for (int i = lane * 8; i < k; i += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + n*k + i);
        const uint32_t bits[] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[r] += __uint_as_float(bits[j] << 16) * x[r*k + i + 2*j];
                acc[r] += __uint_as_float(bits[j] & 0xffff0000u) * x[r*k + i + 2*j + 1];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int off = 16; off; off >>= 1) acc[r] += __shfl_xor(acc[r], off, 32);
        if (!lane) y[r*stride + n] = acc[r];
    }
}

// One 16x16 output tile per block. Split K over eight waves for occupancy.
__global__ void nano_draft_gemm(const uint16_t* w, const float* x, float* y, int k, int stride) {
    using b16x16 = short __attribute__((ext_vector_type(16)));
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, lr = lane & 15;
    const int n = blockIdx.x * 16;
    glimmer::f32x8 acc{};
    for (int i = wave * 16; i < k; i += 128) {
        b16x16 a, b;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t u = __float_as_uint(x[lr*k + i + j]);
            a[j] = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
        }
        __builtin_memcpy(&b, w + (n + lr)*k + i, sizeof(b));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
    }
    __shared__ float partial[8][256];
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[wave][(2*j + lane/16)*16 + lr] = acc[j];
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += partial[i][tid];
    y[(tid >> 4)*stride + n + lr] = sum;
}

__global__ void nano_draft_conv(float* out, const float* x, const float* dyn, const float* base, int side) {
    constexpr int groups = kEmb / 16;
    const int i = blockIdx.x * 256 + threadIdx.x, t = i / kEmb, c = i % kEmb;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tap = side * 4 + j;
        if (t >= j) sum += x[i - j*kEmb] * (base[tap*kEmb + c] + dyn[(t*8 + tap)*groups + c/16]);
    }
    out[i] = sum;
}

// GQA-tiled full noncausal attention for Nano DFlash2 Layer 4 (3 Q heads per KV head).
// Each CTA processes QT draft query rows x 3 Q heads sharing one K/V read per token (6x reuse at QT=2),
// preserving the exact 4-wave partition online-softmax reduction order of dflash2_attn_noncausal.
template<int QT>
__global__ void __launch_bounds__(128) nano_dflash2_attn_full_gqa(
    const float* __restrict__ q_rot,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const __half* __restrict__ k_blk, const __half* __restrict__ v_blk,
    float* __restrict__ out,
    int n_head, int n_kv, int hd, int ctx_len, int B, int swa, float scale) {
    constexpr int G = 3;
    constexpr int NS = QT * G;
    const int kv_h = blockIdx.x;
    const int qt0 = blockIdx.y * QT;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_dim = n_head * hd;
    const int kv_dim = n_kv * hd;
    const int kv_cap = swa + glimmer::rewind_guard;
    const int ctx_lo = max(0, ctx_len - swa);
    const int n_ctx = ctx_len - ctx_lo;
    const int total_k = n_ctx + B;

    float q0[NS], q1[NS], q2[NS], q3[NS];
    float o0[NS], o1[NS], o2[NS], o3[NS];
    float m[NS], l[NS];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const int qi = s / G;
        const int gh = kv_h * G + (s % G);
        const float* qh = q_rot + (size_t)(qt0 + qi) * q_dim + gh * hd;
        q0[s] = qh[lane * 4 + 0];
        q1[s] = qh[lane * 4 + 1];
        q2[s] = qh[lane * 4 + 2];
        q3[s] = qh[lane * 4 + 3];
        o0[s] = o1[s] = o2[s] = o3[s] = 0.f;
        m[s] = -1e30f;
        l[s] = 0.f;
    }

    for (int ki = wave; ki < total_k; ki += 4) {
        const __half* kp;
        const __half* vp;
        if (ki < n_ctx) {
            const int slot = (ctx_lo + ki) % kv_cap;
            kp = k_cache + (size_t)slot * kv_dim + kv_h * hd;
            vp = v_cache + (size_t)slot * kv_dim + kv_h * hd;
        } else {
            const int bi = ki - n_ctx;
            kp = k_blk + (size_t)bi * kv_dim + kv_h * hd;
            vp = v_blk + (size_t)bi * kv_dim + kv_h * hd;
        }
        const float k0 = __half2float(kp[lane * 4 + 0]);
        const float k1 = __half2float(kp[lane * 4 + 1]);
        const float k2 = __half2float(kp[lane * 4 + 2]);
        const float k3 = __half2float(kp[lane * 4 + 3]);
        const float v0 = __half2float(vp[lane * 4 + 0]);
        const float v1 = __half2float(vp[lane * 4 + 1]);
        const float v2 = __half2float(vp[lane * 4 + 2]);
        const float v3 = __half2float(vp[lane * 4 + 3]);
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            float dot = q0[s] * k0 + q1[s] * k1 + q2[s] * k2 + q3[s] * k3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            dot *= scale;
            const float m_new = fmaxf(m[s], dot);
            const float alpha = expf(m[s] - m_new);
            const float beta = expf(dot - m_new);
            l[s] = l[s] * alpha + beta;
            o0[s] = o0[s] * alpha + beta * v0;
            o1[s] = o1[s] * alpha + beta * v1;
            o2[s] = o2[s] * alpha + beta * v2;
            o3[s] = o3[s] * alpha + beta * v3;
            m[s] = m_new;
        }
    }

    __shared__ float sm_m[NS][4], sm_l[NS][4], sm_o[NS][4][128];
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        if (lane == 0) { sm_m[s][wave] = m[s]; sm_l[s][wave] = l[s]; }
        sm_o[s][wave][lane * 4 + 0] = o0[s];
        sm_o[s][wave][lane * 4 + 1] = o1[s];
        sm_o[s][wave][lane * 4 + 2] = o2[s];
        sm_o[s][wave][lane * 4 + 3] = o3[s];
    }
    __syncthreads();
    const int d = threadIdx.x;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float mg = fmaxf(fmaxf(sm_m[s][0], sm_m[s][1]), fmaxf(sm_m[s][2], sm_m[s][3]));
        float ls = 0.f, od = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[s][w] > 0.f) {
                const float ew = expf(sm_m[s][w] - mg);
                ls += sm_l[s][w] * ew;
                od += sm_o[s][w][d] * ew;
            }
        }
        const int qi = s / G;
        const int gh = kv_h * G + (s % G);
        out[(size_t)(qt0 + qi) * q_dim + gh * hd + d] = (ls > 0.f) ? (od / ls) : 0.f;
    }
}

struct NanoDraft {
    static constexpr int H = kEmb, B = 16, FF = 12288, KV = 1024, HD = 128;
    static constexpr int DYN = 8*H/16, QKV = H + 2*KV, RANK = 256;
    static constexpr float eps = 1.e-6f;
    static constexpr int taps[] = {0, 10, 19, 29, 39};

    template<class T> struct Buffer : DevBuf {
        explicit Buffer(size_t count = 0) : DevBuf(count*sizeof(T)) {}
        T* data() const { return reinterpret_cast<T*>(p); }
    };
    using F = Buffer<float>;
    using Half = Buffer<__half>;
    using Codes = std::vector<uint16_t>;
    struct Matrix {
        Buffer<uint16_t> w;
        int n, k;
        void apply(hipStream_t st, const float* x, float* y, int m = B, int stride = 0) const {
            if (!stride) stride = n;
            if (m == 1) nano_draft_gemv<1><<<n/8, 256, 0, st>>>(w.data(), x, y, k, stride);
            else if (m == 2) nano_draft_gemv<2><<<n/8, 256, 0, st>>>(w.data(), x, y, k, stride);
            else if (m == 3) nano_draft_gemv<3><<<n/8, 256, 0, st>>>(w.data(), x, y, k, stride);
            else if (m == 4) nano_draft_gemv<4><<<n/8, 256, 0, st>>>(w.data(), x, y, k, stride);
            else if (m == 8) nano_draft_gemv<8><<<n/8, 256, 0, st>>>(w.data(), x, y, k, stride);
            else if (m == B) nano_draft_gemm<<<n/16, 256, 0, st>>>(w.data(), x, y, k, stride);
            else throw std::logic_error("Unsupported Nano DFlash2 batch");
        }
    };

    static float decode(uint16_t code) {
        uint32_t bits = uint32_t(code) << 16;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    struct Reader {
        std::ifstream file;
        nlohmann::json header;
        uint64_t base = 0, size = 0;
        explicit Reader(const string& dir) : file(dir + "/model.safetensors", std::ios::binary | std::ios::ate) {
            if (!file) throw std::runtime_error("Missing Nano DFlash2 model.safetensors in " + dir);
            size = file.tellg();
            uint64_t len = 0;
            if (!file.seekg(0).read(reinterpret_cast<char*>(&len), 8) || len > 16*kMiB || len+8 > size)
                throw std::runtime_error("Invalid Nano DFlash2 safetensors header");
            base = len + 8;
            string buf(len, ' ');
            if (!file.read(buf.data(), len)) throw std::runtime_error("Truncated Nano DFlash2 header");
            header = nlohmann::json::parse(buf);
        }
        Codes read(const string& name, const std::vector<int>& shape) {
            const auto& tensor = header.at(name);
            const auto& offsets = tensor.at("data_offsets");
            const size_t count = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
            const size_t bytes = count * sizeof(uint16_t);
            const uint64_t start = offsets.at(0).get<uint64_t>(), end = offsets.at(1).get<uint64_t>();
            if (tensor.at("dtype") != "BF16" || tensor.at("shape") != shape ||
                start > end || end > size-base || end-start != bytes)
                throw std::runtime_error("Invalid Nano DFlash2 tensor " + name);
            Codes data(count);
            if (!file.seekg(base + start).read(reinterpret_cast<char*>(data.data()), bytes))
                throw std::runtime_error("Truncated Nano DFlash2 tensor " + name);
            return data;
        }
        Matrix mat(const string& name, int n, int k) {
            auto values = read(name + ".weight", {n, k});
            Buffer<uint16_t> w(values.size());
            HIPCK(hipMemcpy(w.p, values.data(), w.bytes, hipMemcpyHostToDevice));
            return {std::move(w), n, k};
        }
        F vec(const string& name, const std::vector<int>& shape) {
            auto values = read(name, shape);
            Vec floats(values.size());
            std::transform(values.begin(), values.end(), floats.begin(), decode);
            F f(values.size());
            HIPCK(hipMemcpy(f.p, floats.data(), f.bytes, hipMemcpyHostToDevice));
            return f;
        }
    };

    struct Layer {
        Matrix q, k, v, o, gate, up, down, attn_conv, mlp_conv;
        F q_norm, k_norm, attn_norm, mlp_norm, attn_base, mlp_base;
        Half keys, values;
        int window;
        float theta;
    } layers[5];
    hipStream_t st;
    int cap_rows = B;
    Matrix fc, hidden;
    Codes prev, next;
    F enc_norm, out_norm;
    F captured, residual{B*H}, norm{B*H}, dyn{B*DYN}, conv{B*H};
    F qkv{B*QKV}, qrot{B*H}, attn{B*H}, proj{B*H}, gu{B*2*FF}, mid{B*FF};
    Half k_block{B*KV}, v_block{B*KV};

    NanoDraft(const string& dir, int ctx, hipStream_t stream, int max_cap_rows = B)
        : st(stream), cap_rows(std::max(B, max_cap_rows)), captured((size_t)cap_rows * 5 * H) {
        std::ifstream config(dir + "/config.json");
        if (!config) throw std::runtime_error("Missing Nano DFlash2 config.json in " + dir);
        const auto cfg = nlohmann::json::parse(config);
        const auto& draft = cfg.at("dflash_config");
        if (cfg.at("hidden_size") != H || cfg.at("num_hidden_layers") != 5 ||
            cfg.at("sliding_window") != 4096 || cfg.at("no_rope_layers") != std::vector<int>{4} ||
            cfg.at("num_attention_heads") != 24 || cfg.at("num_key_value_heads") != 8 ||
            cfg.at("head_dim") != HD || cfg.at("rope_theta") != 10000 ||
            draft.at("block_size") != B || draft.at("mask_token_id") != 999 ||
            draft.at("tap_mode") != "block_readout" ||
            draft.at("target_layer_ids") != std::vector<int>(taps, taps+5) ||
            draft.at("conv_group_size") != 16 || draft.at("conv_kernel_size") != 4 ||
            draft.at("selector_top_k") != 32 || draft.at("selector_rank") != RANK)
            throw std::runtime_error("Expected TensorFold NemoChonk Nano DFlash2 configuration");

        Reader r(dir);
        hidden = r.mat("candidate_selector.hidden_projection", RANK, H);
        prev = r.read("candidate_selector.predecessor_codebook", {kVocab, RANK});
        next = r.read("candidate_selector.successor_codebook", {kVocab, RANK});
        fc = r.mat("fc", H, 5*H);
        enc_norm = r.vec("hidden_norm.weight", {H});
        out_norm = r.vec("norm.weight", {H});
        for (int i = 0; i < 5; ++i) {
            auto& l = layers[i];
            const string p = "layers." + std::to_string(i) + ".";
            l.attn_base = r.vec(p + "attention_conv.base_kernel", {2,4,H});
            l.attn_conv = r.mat(p + "attention_conv.kernel_projection", DYN, H);
            l.attn_norm = r.vec(p + "input_layernorm.weight", {H});
            l.down = r.mat(p + "mlp.down_proj", H, FF);
            l.gate = r.mat(p + "mlp.gate_proj", FF, H);
            l.up = r.mat(p + "mlp.up_proj", FF, H);
            l.mlp_base = r.vec(p + "mlp_conv.base_kernel", {2,4,H});
            l.mlp_conv = r.mat(p + "mlp_conv.kernel_projection", DYN, H);
            l.mlp_norm = r.vec(p + "post_attention_layernorm.weight", {H});
            l.k_norm = r.vec(p + "self_attn.k_norm.weight", {HD});
            l.k = r.mat(p + "self_attn.k_proj", KV, H);
            l.o = r.mat(p + "self_attn.o_proj", H, H);
            l.q_norm = r.vec(p + "self_attn.q_norm.weight", {HD});
            l.q = r.mat(p + "self_attn.q_proj", H, H);
            l.v = r.mat(p + "self_attn.v_proj", KV, H);
            l.window = i == 4 ? ctx+B : 4096;
            l.theta = i == 4 ? 0.f : 10000.f;
            const size_t elements = size_t(l.window + glimmer::rewind_guard)*KV;
            l.keys = Half(elements);
            l.values = Half(elements);
        }
    }

    void capture(int layer, int row, const float* streams, const float* hc_head_read, int rows = 1) {
        if (row < 0 || rows <= 0 || row + rows > cap_rows)
            throw std::logic_error("Nano DFlash2 capture out of bounds");
        for (int i = 0; i < 5; ++i) {
            if (layer == taps[i])
                nano_capture<<<dim3(H/256,rows), 256, 0, st>>>(streams, hc_head_read, captured.data() + ((size_t)5*row+i)*H);
        }
    }

    // Only the verified prefix is visible to propose(). A rejected row will
    // be overwritten by the next real token at the same absolute position.
    void inject(int pos, int rows) {
        if (rows <= 0 || rows > cap_rows)
            throw std::logic_error("Invalid Nano DFlash2 injection size");
        int done = 0;
        while (done < rows) {
            const int rem = rows - done;
            const int c = rem >= B ? B : rem >= 8 ? 8 : rem >= 4 ? 4 : rem;
            const float* src = captured.data() + (size_t)done * 5 * H;
            fc.apply(st, src, proj.data(), c);
            glimmer::rms_norm_f32<<<c, 256, 0, st>>>(norm.data(), proj.data(), enc_norm.data(), H, eps);
            for (auto& l : layers) {
                l.k.apply(st, norm.data(), qkv.data(), c, 2*KV);
                l.v.apply(st, norm.data(), qkv.data()+KV, c, 2*KV);
                glimmer::dflash2_inject_kv<<<dim3(c, 8), HD, 0, st>>>(
                    qkv.data(), 2*KV, l.k_norm.data(), l.keys.data(), l.values.data(),
                    8, HD, pos + done, l.window + glimmer::rewind_guard, l.theta, eps);
            }
            done += c;
        }
    }

    void begin_block(const F& weight, const Matrix& projection, const F& base) {
        glimmer::rms_norm_f32<<<B, 256, 0, st>>>(norm.data(), residual.data(), weight.data(), H, eps);
        projection.apply(st, norm.data(), dyn.data());
        nano_draft_conv<<<B*H/256, 256, 0, st>>>(conv.data(), norm.data(), dyn.data(), base.data(), 0);
    }
    void end_block(const F& base) {
        nano_draft_conv<<<B*H/256, 256, 0, st>>>(conv.data(), proj.data(), dyn.data(), base.data(), 1);
        glimmer::residual_add_f32<<<B*H/256, 256, 0, st>>>(residual.data(), conv.data(), B*H);
    }

    void propose(int pos, const float* host_embeddings) {
        HIPCK(hipMemcpyAsync(residual.p, host_embeddings, residual.bytes, hipMemcpyHostToDevice, st));
        for (auto& l : layers) {
            begin_block(l.attn_norm, l.attn_conv, l.attn_base);
            l.q.apply(st, conv.data(), qkv.data(), B, QKV);
            l.k.apply(st, conv.data(), qkv.data()+H, B, QKV);
            l.v.apply(st, conv.data(), qkv.data()+H+KV, B, QKV);
            glimmer::dflash2_qkv_rope<<<dim3(B, 32), HD, 0, st>>>(
                qkv.data(), QKV, l.q_norm.data(), l.k_norm.data(), qrot.data(), k_block.data(), v_block.data(),
                24, 8, HD, pos, l.theta, eps);
            if (l.window > 4096 && pos >= 512) {
                nano_dflash2_attn_full_gqa<2><<<dim3(8, B / 2), HD, 0, st>>>(
                    qrot.data(), l.keys.data(), l.values.data(), k_block.data(), v_block.data(),
                    attn.data(), 24, 8, HD, pos, B, l.window, 1.f/std::sqrt(float(HD)));
            } else {
                glimmer::dflash2_attn_noncausal<<<dim3(24, B), HD, 0, st>>>(
                    qrot.data(), l.keys.data(), l.values.data(), k_block.data(), v_block.data(),
                    attn.data(), 24, 8, HD, pos, B, l.window, 1.f/std::sqrt(float(HD)));
            }
            l.o.apply(st, attn.data(), proj.data());
            end_block(l.attn_base);

            begin_block(l.mlp_norm, l.mlp_conv, l.mlp_base);
            l.gate.apply(st, conv.data(), gu.data(), B, 2*FF);
            l.up.apply(st, conv.data(), gu.data()+FF, B, 2*FF);
            glimmer::swiglu_fused<<<B*FF/256, 256, 0, st>>>(mid.data(), gu.data(), B, FF);
            l.down.apply(st, mid.data(), proj.data());
            end_block(l.mlp_base);
        }
    }

    // KV injection uses norm/proj/qkv but leaves the noncausal draft
    // residual intact. Re-score a later mask using the actual predecessor.
    float* mask(int slot, int count=1) {
        glimmer::rms_norm_f32<<<count, 256, 0, st>>>(norm.data(), residual.data()+slot*H, out_norm.data(), H, eps);
        return norm.data();
    }

    // Score consecutive masks together, conditioning each selector on
    // the preceding candidate. The target checks every candidate in order.
    bool select(int anchor, float* logits, int* guesses, int count) {
        float values[3*64], gates[3*RANK];
        int ids[3*64];
        hidden.apply(st, norm.data(), proj.data(), count);
        glimmer_top64(logits, count, kVocab, gu.data(), FF, values, ids, st);
        HIPCK(hipMemcpyAsync(gates, proj.p, count*RANK*sizeof(float), hipMemcpyDeviceToHost, st));
        HIPCK(hipStreamSynchronize(st));
        for (int r = 0; r < count; ++r) {
            float* gate = gates + r*RANK;
            for (int j = 0; j < RANK; ++j) gate[j] *= decode(prev[anchor*RANK+j]);
            int best = r*64;
            for (int i = r*64; i < r*64+32; ++i) {
                if (unsigned(ids[i]) >= kVocab) return false;
                float dot = 0;
                for (int j = 0; j < RANK; ++j) dot += gate[j]*decode(next[ids[i]*RANK+j]);
                values[i] += dot;
                if (values[i] > values[best]) best = i;
            }
            guesses[r] = anchor = ids[best];
        }
        return true;
    }
};
