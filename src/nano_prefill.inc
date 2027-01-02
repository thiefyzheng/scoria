// Included in NanoEngine. Rows are multiples of four, with the short tail
// handled by step_no_head. Each wave reuses one Q8 weight tile across rows.
template<bool Act=false, bool Add=false, bool Copy=false>
void batch_q8(const Q8Mat& m, const float* x, float* y, int rows, int stride=0,
              const float* residual=nullptr, float* copy=nullptr) {
    const auto* codes = (const int4*)m.codes.p;
    const auto* scales = (const _Float16*)m.scales.p;
    if (wmma_prefill && nano::launch_q8_wmma<Act,Add,Copy>(
            codes, scales, x, m.N, m.K, rows, residual, y, copy, stride, st)) return;
    if (m.K <= 4096) {
        k_q8_gemv<8192,Act,Add,Copy,4><<<dim3((m.N+7)/8,rows/4),256,0,st>>>(
            codes, scales, x, m.N, m.K, residual, y, copy, stride);
    } else {
        k_q8_gemv<12288,Act,Add,Copy,2><<<dim3((m.N+7)/8,rows/2),256,0,st>>>(
            codes, scales, x, m.N, m.K, residual, y, copy, stride);
    }
}

void prefill_experts(int layer, int rows, PrefillStageView host, PrefillStageView dev) {
    const auto& lw = L[layer];
    const int count = rows*kTopK;
    // The stream has finished all reads of the previous layer's staging
    // and expert slots before publishing this layer's routes.
    auto t = clk::now();
    HIPCK(hipEventSynchronize(ev_latent));
    if (print_stats) {
        double w = since(t);
        wait_latent_ms += w;
        wait_ms += w;
    }
    const auto t_host0 = print_stats ? clk::now() : clk::time_point{};
#ifdef SCORIA_CUDA
    if (cu_slot_of_layer[layer] >= 0) {
        t = clk::now();
        constexpr int kCuBatch = 512;
        for (int off = 0; off < rows; off += kCuBatch) {
            const int chunk = std::min(kCuBatch, rows - off);
            const int c_count = chunk * kTopK;
            auto* order = host.order;
            const int* c_ids = host.ids + off * kTopK;
            std::iota(order, order + c_count, 0);
            std::sort(order, order + c_count, [&](int a, int b) { return c_ids[a] < c_ids[b]; });
            cu->launch_batch(cu_slot_of_layer[layer], chunk, host.latent + off * kHidden,
                             c_ids, host.weights + off * kTopK, order, host.partial + off * kHidden);
            cu->sync();
            ++stat_5060m_calls;
        }
        if (print_stats) cuda_ms += since(t);
        HIPCK(hipMemcpyAsync(d_routed.p, host.partial, (size_t)rows*kHidden*sizeof(float),
                             hipMemcpyHostToDevice, st));
        k_rms_norm_768<<<dim3(1,rows),256,0,st>>>(
            (float*)d_routed.p, (float*)lw.ffn_routed_norm.data.p);
        return;
    }
#endif
    cache.poll_completed();
    int* hits = pf_hits.data();
    int* misses = pf_misses.data();
    int* slots = pf_slots.data();
    int hit_cnt[kExperts] = {};
    int freq[kExperts] = {};
    int nh = 0, nm = 0;
    for (int j = 0; j < count; ++j) {
        const int e = host.ids[j];
        slots[j] = cache.lookup_and_touch(layer,e);
        if (slots[j] >= 0) {
            ++hit_cnt[e];
            ++nh;
        } else {
            cache.record_miss(layer,e);
            ++freq[e];
            ++nm;
        }
    }
    int hit_off[kExperts], miss_off[kExperts], hit_cur[kExperts], miss_cur[kExperts];
    int hpos = 0, mpos = 0;
    for (int e = 0; e < kExperts; ++e) {
        hit_off[e] = hit_cur[e] = hpos;
        hpos += hit_cnt[e];
        miss_off[e] = miss_cur[e] = mpos;
        mpos += freq[e];
    }
    for (int j = 0; j < count; ++j) {
        const int e = host.ids[j];
        if (slots[j] >= 0) hits[hit_cur[e]++] = j;
        else misses[miss_cur[e]++] = j;
    }
    stat_hits += nh;
    stat_misses += nm;

    const size_t hit_stride = host.max_routes;
    int* gpu_slots = (int*)d_hits.p;
    int* gpu_order = gpu_slots + hit_stride;
    float* gpu_wts = (float*)(gpu_order + hit_stride);

    auto launch_bank = [&]<int M>(const uint4* up_c, const uint8_t* up_s,
                                  const uint4* dn_c, const uint8_t* dn_s,
                                  int offset, int n) {
        // Schedule across the whole prompt tile, but reuse the same 10 MiB
        // UP scratch on st. DOWN scatters directly to the final route index.
        static_assert(kRoutes % M == 0);
        auto* h = (float*)d_moe_h.p;
        for (; n > 0; n -= kRoutes, offset += kRoutes) {
            int blocks = std::min(n,kRoutes)/M;
            k_moe_up_cached<M><<<dim3(kInter/32,blocks),256,0,st>>>(
                up_c, up_s, (float*)d_latent.p, gpu_slots+offset, h, gpu_order+offset);
            k_moe_down_cached<M><<<dim3(kHidden/16,blocks),256,0,st>>>(
                dn_c, dn_s, h, gpu_slots+offset, gpu_wts+offset,
                (float*)d_routed_parts.p, gpu_order+offset);
        }
    };

    // Pack both resident hits and newly transferred hits in the same format.
    struct Packed { int quads = 0, pairs = 0, singles = 0; };
    auto pack = [&](const int* hits, int nh, int offset) {
        Packed result;
        auto& [n_hit_quads, n_hit_pairs, n_hit_singles] = result;
        auto put = [&](int dst, int src) {
            dst += offset;
            host.slots[dst] = slots[src];
            host.order[dst] = src;
            host.hit_weights[dst] = host.weights[src];
        };
        if (pf_cfg.group4) {
            // Pack same-expert quads, then pairs, then singletons.
            for (int j = 0; j < nh; ) {
                int end = j + 1;
                while (end < nh && slots[hits[end]] == slots[hits[j]]) ++end;
                const int run = end - j;
                n_hit_quads += run / 4;
                n_hit_pairs += (run % 4) / 2;
                n_hit_singles += run % 2;
                j = end;
            }
            int qpos = 0;
            int ppos = n_hit_quads * 4;
            int spos = ppos + n_hit_pairs * 2;
            for (int j = 0; j < nh; ) {
                int end = j + 1;
                while (end < nh && slots[hits[end]] == slots[hits[j]]) ++end;
                int cur = j;
                while (end - cur >= 4) {
                    for (int k = 0; k < 4; ++k) put(qpos++, hits[cur++]);
                }
                while (end - cur >= 2) {
                    put(ppos++, hits[cur++]);
                    put(ppos++, hits[cur++]);
                }
                if (cur < end) put(spos++, hits[cur++]);
                j = end;
            }
        } else {
            // Pack same-expert pairs at the front. Each pair shares one
            // MXFP4 weight load. Singletons fill the array from the back.
            int pairs = 0, end = nh;
            for (int j = 0; j < nh; ++j) {
                if (j+1 < nh && slots[hits[j]] == slots[hits[j+1]]) {
                    put(pairs++,hits[j]);
                    put(pairs++,hits[++j]);
                } else put(--end,hits[j]);
            }
            n_hit_pairs = pairs / 2;
            n_hit_singles = nh - pairs;
        }
        return result;
    };
    const auto resident = pack(hits,nh,0);

    // Cost-based high-reuse miss streaming to XTX for grouped GPU execution.
    struct MissGroup { int expert; int start; int count; bool on_gpu; };
    struct GpuGroup { int expert; int offset; int count; int ring_slot; };
    GpuGroup gpu_groups[kExperts];
    int n_gpu_exps = 0, nm_gpu = 0, nm_cpu = nm;
    int* cpu_misses = misses;

    if (nm && pf_stream.n_slots > 0) {
        MissGroup groups[kExperts];
        int n_grp = 0;
        for (int j = 0; j < nm; ) {
            const int e = host.ids[misses[j]];
            int end = j + 1;
            while (end < nm && host.ids[misses[end]] == e) ++end;
            groups[n_grp++] = {e, j, end - j, false};
            j = end;
        }
        const double transfer_us = (double)kPairBytes / (pf_cfg.pcie_gbps * 1e3);
        const double gpu_pass_us = (double)kPairBytes / (960.0 * 1e3);
        const double repack_us = 2.0 * gpu_pass_us;
        auto cpu_us = [&](int g) {
            return std::ceil((double)g / 4.0) * pf_cfg.cpu_us_per_pass + (double)g * pf_cfg.cpu_us_per_row;
        };
        auto gpu_us = [&](int g) {
            return transfer_us + repack_us + std::ceil((double)g / 4.0) * gpu_pass_us + (double)g * pf_cfg.gpu_us_per_row;
        };

        double gpu_load_us = (double)(resident.quads + resident.pairs + resident.singles) * gpu_pass_us
                           + (double)nh * pf_cfg.gpu_us_per_row;
        double cpu_load_us = 0.0;
        int elig[kExperts];
        int n_elig = 0;
        for (int gi = 0; gi < n_grp; ++gi) {
            const int g = groups[gi].count;
            if (g >= pf_cfg.stream_min_reuse &&
                cpu_us(g) * 100.0 > gpu_us(g) * (double)pf_cfg.stream_gain_pct) {
                elig[n_elig++] = gi;
            } else {
                cpu_load_us += cpu_us(g);
            }
        }
        std::sort(elig, elig + n_elig, [&](int a, int b) {
            if (groups[a].count != groups[b].count) return groups[a].count > groups[b].count;
            return groups[a].expert < groups[b].expert;
        });
        // One wave only: a second wave would wait for DMA on the CPU
        // dispatch thread instead of overlapping the host expert work.
        int remaining = pf_stream.n_slots;
        for (int i = 0; i < n_elig && remaining; ++i) {
            auto& gr = groups[elig[i]];
            const double tc = cpu_us(gr.count);
            const double tg = gpu_us(gr.count);
            if (std::max(gpu_load_us + tg, cpu_load_us) < std::max(gpu_load_us, cpu_load_us + tc)) {
                gr.on_gpu = true;
                --remaining;
                freq[gr.expert] = 0; // Do not also DMA this expert into the LRU.
                gpu_load_us += tg;
                nm_gpu += gr.count;
            } else {
                cpu_load_us += tc;
            }
        }
        if (nm_gpu) {
            // Reuse pf_slots (no longer needed after hit packing) for cpu_misses.
            cpu_misses = pf_slots.data();
            nm_cpu = 0;
            int gpu_off = nh;
            const int base_slot = pf_stream.next_slot;
            for (int gi = 0; gi < n_grp; ++gi) {
                const auto& gr = groups[gi];
                if (gr.on_gpu) {
                    const int r = (base_slot + n_gpu_exps) % pf_stream.n_slots;
                    gpu_groups[n_gpu_exps++] = {gr.expert, gpu_off, gr.count, r};
                    for (int k = 0; k < gr.count; ++k) {
                        const int src = misses[gr.start + k];
                        host.slots[gpu_off + k] = r;
                        host.order[gpu_off + k] = src;
                        host.hit_weights[gpu_off + k] = host.weights[src];
                    }
                    gpu_off += gr.count;
                } else {
                    for (int k = 0; k < gr.count; ++k)
                        cpu_misses[nm_cpu++] = misses[gr.start + k];
                }
            }
            pf_stream.next_slot = (base_slot + n_gpu_exps) % pf_stream.n_slots;
            stat_pf_stream_exps += (uint64_t)n_gpu_exps;
            stat_pf_stream_routes += (uint64_t)nm_gpu;
        }
        stat_pf_cpu_routes += (uint64_t)nm_cpu;
    }

    // Use the promotion worker's pinned ring to transfer high-reuse misses
    // straight into their final cache slots while CPU and resident hits run.
    // Reserved slots remain in DMA (not evictable) until poll/drain.
    const bool balance = pf_cfg.balance && cache.async_enabled;
    int late = 0;
    GlobalExpertCache::PromoBatch promo_batch;
    double cpu_estimate = 0;
    if (nm && balance) {
        if (!cache.direct_dma) {
            std::lock_guard<std::mutex> lk(cache.mu);
            if (cache.last_batch_n >= 8 && cache.last_batch_dma_ms > 0.0) {
                const double base_dma = kPairBytes / (pf_cfg.pcie_gbps * 1e3);
                const double obs_us = std::clamp(cache.last_batch_dma_ms * 1000.0 / cache.last_batch_n,
                                                 base_dma, base_dma * 3.0);
                pf_cfg.dma_us += 0.25 * (obs_us - pf_cfg.dma_us);
                cache.last_batch_n = 0;
            }
        }
        int candidates[kExperts], n = 0, dest[kExperts];
        std::fill_n(dest,kExperts,-1);
        // Measured 14-thread AVX2 8-row-grouped cost estimates in microseconds.
        // Learn the local CPU speed from the actual tail of each sufficiently large layer.
        auto cost = [&](int e) { int f = freq[e]; return 45 * ((f + 7) / 8) + 11 * f; };
        for (int e = 0; e < kExperts; ++e) if (freq[e]) {
            cpu_estimate += cost(e);
            if (freq[e] >= pf_cfg.stream_min_reuse && !cache.key_in_dma[layer*kExperts+e])
                candidates[n++] = e;
        }
        std::sort(candidates,candidates+n,[&](int a, int b){ return freq[a] > freq[b]; });
        cache.mark_protected(host.slots, nh);
        int prom_order[kExperts];
        int n_prom = 0;
        for (int j = 0; j < n; ++j) {
            int e = candidates[j];
            // Stop when another transfer + GPU tail would take longer than the remaining CPU work.
            double next_cpu = (cpu_estimate - cost(e)) * pf_cfg.cpu_scale;
            if ((j+1)*pf_cfg.dma_us + 1500.0 >= next_cpu) break;
            int slot = cache.reserve_promo_slot(layer,e,step_evictions);
            if (slot < 0) break;
            dest[e] = slot;
            prom_order[n_prom++] = e;
            promo_batch.jobs.push_back({layer*kExperts+e, slot,
                lw.up_exps_host + (size_t)e * kExpRawBytes,
                lw.down_exps_host + (size_t)e * kExpRawBytes});
            cpu_estimate -= cost(e);
            ++stat_promos;
            ++stat_pf_stream_exps;
        }
        // Pack promoted routes contiguously per expert in DMA submission order
        // directly from the counting-sorted miss ranges.
        promo_batch.spans.reserve(n_prom);
        for (int i = 0; i < n_prom; ++i) {
            const int e = prom_order[i];
            const int start = miss_off[e];
            const int c = freq[e];
            const int off = nh + late;
            const int slot = dest[e];
            const int q = pf_cfg.group4 ? (c / 4) : 0;
            const int p = (c - q * 4) / 2;
            const int s = c - q * 4 - p * 2;
            for (int k = 0; k < c; ++k) {
                const int dst = off + k;
                const int src = misses[start + k];
                host.slots[dst] = slot;
                host.order[dst] = src;
                host.hit_weights[dst] = host.weights[src];
            }
            promo_batch.spans.push_back({off, q, p, s});
            late += c;
        }
        // Compact remaining CPU misses in place, preserving exact expert-grouped order.
        if (n_prom) {
            nm_cpu = 0;
            for (int e = 0; e < kExperts; ++e) {
                if (freq[e] && dest[e] < 0) {
                    const int src_off = miss_off[e];
                    const int c = freq[e];
                    if (nm_cpu != src_off)
                        std::memmove(misses + nm_cpu, misses + src_off, (size_t)c * sizeof(int));
                    nm_cpu += c;
                }
            }
        }
        stat_pf_stream_routes += late;
    }
    if (pf_cfg.balance) stat_pf_cpu_routes += nm_cpu;

    // Avoid repeated PCIe reads of route metadata from every wave.
    const int n_meta = nh + nm_gpu + late;
    if (n_meta) {
        if (!nm_gpu && host.max_routes == kRoutes) {
            HIPCK(hipMemcpyAsync(d_hits.p, host.slots, sizeof(PrefillHits), hipMemcpyHostToDevice, st));
        } else {
            HIPCK(hipMemcpyAsync(gpu_slots, host.slots, (size_t)n_meta * sizeof(int), hipMemcpyHostToDevice, st));
            HIPCK(hipMemcpyAsync(gpu_order, host.order, (size_t)n_meta * sizeof(int), hipMemcpyHostToDevice, st));
            HIPCK(hipMemcpyAsync(gpu_wts, host.hit_weights, (size_t)n_meta * sizeof(float), hipMemcpyHostToDevice, st));
        }
        // Dispatch adjacent blocks for tokens using the same MXFP4 weights.
        // Scatter back to the original top-k positions for ordered reduction.
        if (nm_cpu) HIPCK(hipMemsetAsync(d_routed_parts.p,0,(size_t)count*kHidden*sizeof(float),st));
    }
    if (late) {
        // Record before resident launches so st_promo overlaps with resident hits
        // using disjoint d_routed_parts indices and separate d_promo_moe_h scratch.
        HIPCK(hipEventRecord(ev_res_done, st));
        promo_batch.gpu_slots = gpu_slots;
        promo_batch.gpu_order = gpu_order;
        promo_batch.gpu_wts = gpu_wts;
        promo_batch.d_latent = (const float*)d_latent.p;
        promo_batch.d_moe_h = (float*)d_promo_moe_h.p;
        promo_batch.d_routed_parts = (float*)d_routed_parts.p;
        promo_batch.ev_res_done = ev_res_done;
        promo_batch.chunk_size = promo_chunk;
        cache.submit_promo_batch(std::move(promo_batch));
    }
    auto launch_cached = [&](Packed batch, int off) {
        const auto* up = (const uint4*)cache.up_codes.p;
        const auto* dn = (const uint4*)cache.down_codes.p;
        launch_bank.template operator()<4>(up,cache.up_scales.p,dn,cache.down_scales.p,off,batch.quads*4);
        off += batch.quads*4;
        launch_bank.template operator()<2>(up,cache.up_scales.p,dn,cache.down_scales.p,off,batch.pairs*2);
        off += batch.pairs*2;
        launch_bank.template operator()<1>(up,cache.up_scales.p,dn,cache.down_scales.p,off,batch.singles);
    };
    if (nh) launch_cached(resident,0);
    if (print_stats) pf_host_ms += since(t_host0);

    auto pump_stream_exp = [&](int gi) {
        const auto& g = gpu_groups[gi];
        const int r = g.ring_slot;
        auto& hs = pf_stream.slots[r];
        if (hs.in_use) {
            if (hipEventQuery(hs.ev) != hipSuccess)
                HIPCK(hipEventSynchronize(hs.ev));
            hs.in_use = false;
        }
        std::memcpy(hs.up_raw, lw.up_exps_host + (size_t)g.expert * kExpRawBytes, kExpRawBytes);
        std::memcpy(hs.dn_raw, lw.down_exps_host + (size_t)g.expert * kExpRawBytes, kExpRawBytes);
        uint8_t* d_ur = pf_stream.d_up_raw.p + (size_t)r * kExpRawBytes;
        uint8_t* d_dr = pf_stream.d_dn_raw.p + (size_t)r * kExpRawBytes;
        HIPCK(hipMemcpyAsync(d_ur, hs.up_raw, kExpRawBytes, hipMemcpyHostToDevice, st));
        HIPCK(hipMemcpyAsync(d_dr, hs.dn_raw, kExpRawBytes, hipMemcpyHostToDevice, st));
        uint4* d_uc = (uint4*)(pf_stream.d_up_codes.p + (size_t)r * kExpCodesBytes);
        uint8_t* d_us = pf_stream.d_up_scales.p + (size_t)r * kExpScalesBytes;
        uint4* d_dc = (uint4*)(pf_stream.d_dn_codes.p + (size_t)r * kExpCodesBytes);
        uint8_t* d_ds = pf_stream.d_dn_scales.p + (size_t)r * kExpScalesBytes;
        k_repack_mxfp4_soa_pair<<<dim3((kExpBlocks + 255) / 256, 2), 256, 0, st>>>(
            d_ur, d_dr, d_uc, d_us, d_dc, d_ds);
        const auto* base_uc = (const uint4*)pf_stream.d_up_codes.p;
        const auto* base_dc = (const uint4*)pf_stream.d_dn_codes.p;
        const int q_n = (g.count / 4) * 4;
        const int p_n = ((g.count - q_n) / 2) * 2;
        const int s_n = g.count - q_n - p_n;
        if (q_n) launch_bank.template operator()<4>(base_uc, pf_stream.d_up_scales.p, base_dc, pf_stream.d_dn_scales.p, g.offset, q_n);
        if (p_n) launch_bank.template operator()<2>(base_uc, pf_stream.d_up_scales.p, base_dc, pf_stream.d_dn_scales.p, g.offset + q_n, p_n);
        if (s_n) launch_bank.template operator()<1>(base_uc, pf_stream.d_up_scales.p, base_dc, pf_stream.d_dn_scales.p, g.offset + q_n + p_n, s_n);
        HIPCK(hipEventRecord(hs.ev, st));
        hs.in_use = true;
    };

    for (int gi = 0; gi < n_gpu_exps; ++gi) pump_stream_exp(gi);

    if (nm) {
        // Queue the most frequently routed misses first. Every slot used
        // by this tile stays protected until the stream advances.
        if (!balance && cache.async_enabled) {
            int candidates[kExperts], n = 0;
            for (int e = 0; e < kExperts; ++e)
                if (freq[e] && cache.should_promote(layer,e)) candidates[n++] = e;
            std::sort(candidates,candidates+n,[&](int a, int b){
                if (freq[a] != freq[b] || cache.n_used < cache.cap) return freq[a] > freq[b];
                return cache.demand(layer,a) > cache.demand(layer,b);
            });
            for (int j = 0; j < n; ++j) {
                if (!cache.enqueue_async(layer,candidates[j],lw.up_exps_host,lw.down_exps_host,
                                         host.slots,nh,step_evictions,cache.n_used < cache.cap ? 24 : 8)) break;
                ++stat_promos;
            }
        }
        if (nm_cpu) {
            t = clk::now();
#ifdef SCORIA_VULKAN_MOE
            if (hybrid_pct) {
                int sent = nano_hybrid_prefill(*igpu,hybrid_pct,lw.up_exps_host,lw.down_exps_host,
                        host.latent,host.ids,host.weights,cpu_misses,nm_cpu,rows,kTopK,pf_cpu_threads,
                        cpu_scratch.data(),host.partial);
                hybrid_igpu_routes += sent;
                hybrid_cpu_routes += nm_cpu - sent;
            } else if (igpu)
                igpu->nano_moe(lw.up_exps_host,lw.down_exps_host,host.latent,host.ids,
                               host.weights,cpu_misses,nm_cpu,rows,kTopK,host.partial);
            else
#endif
            nano_cpu_prefill(lw.up_exps_host,lw.down_exps_host,host.latent,host.ids,
                             host.weights,cpu_misses,nm_cpu,rows,kTopK,pf_cpu_threads,
                             cpu_scratch.data(),host.partial);
            if (print_stats || balance) {
                double ms = since(t);
                if (print_stats) cpu_ms += ms;
                if (balance && cpu_estimate >= 1000)
                    pf_cfg.cpu_scale += 0.25*(std::clamp(ms*1000/cpu_estimate,0.5,2.5)-pf_cfg.cpu_scale);
            }
        }
    }
    if (late) {
        t = clk::now();
        cache.wait_promo_submitted();
        HIPCK(hipStreamWaitEvent(st, cache.ev_promo_done, 0));
        if (cache.cap < 1024) cache.drain_promotions();
        if (print_stats) {
            double w = since(t);
            wait_promo_ms += w;
            wait_ms += w;
        }
    }
    k_reduce_and_rms_norm_768<<<dim3(1,rows),256,0,st>>>(
        (float*)d_routed_parts.p, n_meta ? kTopK : 0, dev.partial, nm_cpu != 0,
        (float*)lw.ffn_routed_norm.data.p, (float*)d_routed.p);
}

void prefill(const int* tokens, int rows, bool verifying = false) {
    if (rows < 4 || rows > max_prefill_rows || rows%4 || pos+rows > capacity)
        throw std::runtime_error("invalid Nano prefill tile");
    const int base = pos;
    PrefillStageView host, dev;
    if (max_prefill_rows == kBatch) {
        host = PrefillStageView::from_legacy((PrefillStage*)((char*)stage_buf+kBatchOffset));
        dev = PrefillStageView::from_legacy((PrefillStage*)((char*)hip_dev_stage+kBatchOffset));
    } else {
        host = PrefillStageView::from_buffer(prefill_stage_buf, max_prefill_rows);
        dev = PrefillStageView::from_buffer(prefill_dev_stage, max_prefill_rows);
    }
    float* streams = (float*)d_streams.p;
    float* x = (float*)d_x.p;
    float* y = (float*)d_y.p;
    float* shortcut = (float*)d_shortcut.p;
    for (int r = 0; r < rows; ++r) {
        float* dst = emb_tmp.data()+r*kEmb;
        const int id = tokens[r];
        if (id >= 0) gguf_dequant_row(emb_host + (size_t)3264*id,8,kEmb,dst);
        else {
            const int v = -1-id;
            if (!vis_rows || v >= vis_n_rows) throw std::runtime_error("invalid Nano image row");
            std::copy_n(vis_rows+(size_t)v*kEmb,kEmb,dst);
        }
    }
    HIPCK(hipMemcpyAsync(x,emb_tmp.data(),rows*kEmb*sizeof(float),hipMemcpyHostToDevice,st));
    k_broadcast_emb<<<dim3(kStreams/256,rows),256,0,st>>>(x,streams);
    auto read = [&](const F32Vec& w, const F32Vec& norm, float* dst) {
        k_hc_read_norm<<<dim3(1,rows),256,0,st>>>(streams,(float*)w.data.p,(float*)norm.data.p,dst);
    };
    auto mix = [&](const F32Vec& w, const F32Vec& m) {
        k_hc_write_mix<<<dim3(kEmb/256,rows),256,0,st>>>(streams,(float*)w.data.p,(float*)m.data.p,y);
    };
    for (int i = 0; i < kLayers; ++i) {
        const auto& lw = L[i];
        if (lw.is_moe) {
            read(lw.hc_moe_read,lw.ffn_pre_exp_norm,shortcut);
            launch_f32_gemv((float4*)lw.ffn_gate_inp.data.p,shortcut,kExperts,kEmb,
                            rows,(float*)d_rlogits.p,st);
            k_router_topk<<<dim3(1,rows),512,0,st>>>(
                (float*)d_rlogits.p,(float*)lw.exp_probs_b.data.p,dev.ids,dev.weights);
            batch_q8<false,false,true>(lw.ffn_latent_down,shortcut,(float*)d_latent.p,
                                       rows,0,nullptr,dev.latent);
            HIPCK(hipEventRecord(ev_latent,st));
        }
        // Batch sparse indexer and gathered attention past 2048 positions.
        if (!lw.is_gdn && base + rows > 2048) {
            run_batched_sparse_attn(lw, base, rows);
        } else {
            pos = base;
            run_attn_or_gdn(lw, 0, rows, false, verifying);
        }
        batch_q8(lw.attn_output,(float*)(lw.is_gdn ? d_gate.p : d_y_attn.p),y,rows);
        mix(lw.hc_attn_write,lw.hc_attn_mix);
        if (!lw.has_ffn) {
            if (draft) draft->capture(i,0,streams,(float*)hc_head_read.data.p,rows);
            continue;
        }
        read(lw.hc_ffn_read,lw.ffn_norm,x);
        auto* hidden = (float*)d_ffn_h.p;
        if (lw.is_moe) {
            batch_q8<true>(lw.ffn_up_shexp,x,hidden,rows);
            batch_q8(lw.ffn_down_shexp,hidden,(float*)d_shared.p,rows);
            prefill_experts(i,rows,host,dev);
            batch_q8<false,true>(lw.ffn_latent_up,(float*)d_routed.p,y,rows,0,(float*)d_shared.p);
        } else {
            batch_q8<true>(lw.ffn_up,x,hidden,rows);
            batch_q8(lw.ffn_down,hidden,y,rows);
        }
        mix(lw.hc_ffn_write,lw.hc_ffn_mix);
        if (draft) draft->capture(i,0,streams,(float*)hc_head_read.data.p,rows);
    }
    if (draft) draft->inject(base,rows);
    if (pf_cfg.balance && cache.cap < 1024) cache.drain_promotions();
    pos = base+rows;
}
