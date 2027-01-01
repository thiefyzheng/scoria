// Included in NanoEngine. Rows are multiples of four, with the short tail
// handled by step_no_head. Each wave reuses one Q8 weight tile across rows.
template<bool Act=false, bool Add=false, bool Copy=false>
void batch_q8(const Q8Mat& m, const float* x, float* y, int rows, int stride=0,
              const float* residual=nullptr, float* copy=nullptr) {
    const auto* codes = (const int4*)m.codes.p;
    const auto* scales = (const _Float16*)m.scales.p;
    if (m.K <= 4096) {
        k_q8_gemv<8192,Act,Add,Copy,4><<<dim3((m.N+7)/8,rows/4),256,0,st>>>(
            codes, scales, x, m.N, m.K, residual, y, copy, stride);
    } else {
        k_q8_gemv<12288,Act,Add,Copy,2><<<dim3((m.N+7)/8,rows/2),256,0,st>>>(
            codes, scales, x, m.N, m.K, residual, y, copy, stride);
    }
}

void prefill_experts(int layer, int rows, PrefillStage* host, PrefillStage* dev) {
    const auto& lw = L[layer];
    const int count = rows*kTopK;
    // The stream has finished all reads of the previous layer's staging
    // and expert slots before publishing this layer's routes.
    auto t = clk::now();
    HIPCK(hipEventSynchronize(ev_latent));
    if (print_stats) wait_ms += since(t);
#ifdef SCORIA_CUDA
    if (cu_slot_of_layer[layer] >= 0) {
        t = clk::now();
        auto* order = host->hits.order;
        std::iota(order, order+count, 0);
        std::sort(order,order+count,[&](int a, int b){ return host->ids[a] < host->ids[b]; });
        cu->launch_batch(cu_slot_of_layer[layer], rows, host->latent, host->ids,
                         host->weights, order, host->partial);
        cu->sync();
        if (print_stats) cuda_ms += since(t);
        ++stat_5060m_calls;
        HIPCK(hipMemcpyAsync(d_routed.p, host->partial, rows*kHidden*sizeof(float),
                             hipMemcpyHostToDevice, st));
        k_rms_norm_768<<<dim3(1,rows),256,0,st>>>(
            (float*)d_routed.p, (float*)lw.ffn_routed_norm.data.p);
        return;
    }
#endif
    cache.poll_completed();
    int hits[kRoutes], misses[kRoutes], slots[kRoutes], freq[kExperts] = {};
    int nh = 0, nm = 0;
    for (int j = 0; j < count; ++j) {
        const int e = host->ids[j];
        slots[j] = cache.lookup_and_touch(layer,e);
        if (slots[j] >= 0) hits[nh++] = j;
        else {
            cache.record_miss(layer,e);
            ++freq[e];
            misses[nm++] = j;
        }
    }
    stat_hits += nh;
    stat_misses += nm;
    auto by_expert = [&](int a, int b) { return host->ids[a] < host->ids[b]; };
    std::sort(hits, hits+nh, by_expert);
    std::sort(misses, misses+nm, by_expert);
    if (nh) {
        // Pack same-expert pairs at the front. Each pair shares one
        // MXFP4 weight load. Singletons fill the array from the back.
        int pairs = 0, end = nh;
        auto put = [&](int dst, int src) {
            host->hits.slots[dst] = slots[src];
            host->hits.order[dst] = src;
            host->hits.hit_weights[dst] = host->weights[src];
        };
        for (int j = 0; j < nh; ++j) {
            if (j+1 < nh && slots[hits[j]] == slots[hits[j+1]]) {
                put(pairs++,hits[j]);
                put(pairs++,hits[++j]);
            } else put(--end,hits[j]);
        }
        // Avoid repeated PCIe reads of route metadata from every wave.
        HIPCK(hipMemcpyAsync(d_hits.p,&host->hits,sizeof(PrefillHits),hipMemcpyHostToDevice,st));
        auto* gpu = (PrefillHits*)d_hits.p;
        // Dispatch adjacent blocks for tokens using the same MXFP4 weights.
        // Scatter back to the original top-k positions for ordered reduction.
        if (nm) HIPCK(hipMemsetAsync(d_routed_parts.p,0,count*kHidden*sizeof(float),st));
        auto launch = [&]<int M>(int offset, int n) {
            if (!n) return;
            auto* h = (float*)d_moe_h.p + offset*kInter;
            k_moe_up_cached<M><<<dim3(kInter/32,n/M),256,0,st>>>(
                (const uint4*)cache.up_codes.p, cache.up_scales.p,
                (float*)d_latent.p, gpu->slots+offset, h, gpu->order+offset);
            k_moe_down_cached<M><<<dim3(kHidden/16,n/M),256,0,st>>>(
                (const uint4*)cache.down_codes.p, cache.down_scales.p,
                h, gpu->slots+offset, gpu->hit_weights+offset,
                (float*)d_routed_parts.p, gpu->order+offset);
        };
        launch.template operator()<2>(0,pairs);
        launch.template operator()<1>(pairs,nh-pairs);
    }
    if (nm) {
        // Queue the most frequently routed misses first. Every slot used
        // by this tile stays protected until the stream advances.
        if (cache.async_enabled) {
            int candidates[kExperts], n = 0;
            for (int e = 0; e < kExperts; ++e)
                if (freq[e] && cache.should_promote(layer,e)) candidates[n++] = e;
            std::sort(candidates,candidates+n,[&](int a, int b){
                if (freq[a] != freq[b] || cache.n_used < cache.cap) return freq[a] > freq[b];
                return cache.demand(layer,a) > cache.demand(layer,b);
            });
            for (int j = 0; j < n; ++j) {
                if (!cache.enqueue_async(layer,candidates[j],lw.up_exps_host,lw.down_exps_host,
                                         host->hits.slots,nh,step_evictions,cache.n_used < cache.cap ? 24 : 8)) break;
                ++stat_promos;
            }
        }
        t = clk::now();
#ifdef SCORIA_VULKAN_MOE
        if (igpu)
            igpu->nano_moe(lw.up_exps_host,lw.down_exps_host,host->latent,host->ids,
                           host->weights,misses,nm,rows,kTopK,host->partial);
        else
#endif
        nano_cpu_prefill(lw.up_exps_host,lw.down_exps_host,host->latent,host->ids,
                         host->weights,misses,nm,rows,kTopK,cpu_threads,
                         cpu_scratch.data(),host->partial);
        if (print_stats) cpu_ms += since(t);
    }
    k_reduce_and_rms_norm_768<<<dim3(1,rows),256,0,st>>>(
        (float*)d_routed_parts.p, nh ? kTopK : 0, dev->partial, nm != 0,
        (float*)lw.ffn_routed_norm.data.p, (float*)d_routed.p);
}

void prefill(const int* tokens, int rows, bool verifying = false) {
    if (rows < 4 || rows > kBatch || rows%4 || pos+rows > capacity)
        throw std::runtime_error("invalid Nano prefill tile");
    const int base = pos;
    auto* host = (PrefillStage*)((char*)stage_buf+kBatchOffset);
    auto* dev = (PrefillStage*)((char*)hip_dev_stage+kBatchOffset);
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
            k_f32_gemv<<<dim3(kExperts/8,rows),256,0,st>>>(
                (float4*)lw.ffn_gate_inp.data.p,shortcut,kExperts,kEmb,(float*)d_rlogits.p);
            k_router_topk<<<dim3(1,rows),512,0,st>>>(
                (float*)d_rlogits.p,(float*)lw.exp_probs_b.data.p,dev->ids,dev->weights);
            batch_q8<false,false,true>(lw.ffn_latent_down,shortcut,(float*)d_latent.p,
                                       rows,0,nullptr,dev->latent);
            HIPCK(hipEventRecord(ev_latent,st));
        }
        // The sparse selector reuses one scratch buffer per row. GDN and
        // short causal attention handle a complete tile in one launch.
        const int steps = !lw.is_gdn && base+rows > 2048 ? rows : 1;
        for (int r = 0; r < steps; ++r) {
            pos = base+r;
            run_attn_or_gdn(lw,r,rows,false,verifying);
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
    pos = base+rows;
}
