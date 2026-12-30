// loader/alloc helpers for the Cascade drafter (appended to c3_dflash2.cuh via include in namespace c3d)
// included from c3_dflash2.cuh at its end? no: kept in a separate .inc included inside the namespace in c3_dflash2.cuh

// Q8_0 tensor rows [row0, row0+nrows) into a split matrix (the vocabulary halves of the target head)
inline D2Mat upload_rowseg(D2Card& d, const Tensor& t, int row0, int nrows) {
    D2Mat m;
    if (t.type != T_Q8_0) throw std::runtime_error("c3d: " + t.name + " is not Q8_0");
    const int cols = (int) t.ne[0];
    if (cols % 32) throw std::runtime_error("c3d: " + t.name + ": columns not whole blocks");
    if (row0 + nrows > (int) t.nrows()) throw std::runtime_error("c3d: " + t.name + ": row range out of bounds");
    m.rows = nrows;
    m.cols = cols;
    std::vector<int8_t> q((size_t) m.rows * cols);
    std::vector<uint16_t> sc((size_t) m.rows * (cols / 32));
    const size_t rowb = t.row_bytes();
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = t.data + (size_t) (row0 + r) * rowb;
        for (int b = 0; b < cols / 32; ++b) {
            const uint8_t* blk = row + (size_t) b * 34;
            std::memcpy(&sc[(size_t) r * (cols / 32) + b], blk, 2);
            std::memcpy(&q[(size_t) r * cols + (size_t) b * 32], blk + 2, 32);
        }
    }
    m.s.q = (int8_t*) dmalloc(d, q.size());
    m.s.d = (uint16_t*) dmalloc(d, sc.size() * 2);
    ck(cudaMemcpy(m.s.q, q.data(), q.size(), cudaMemcpyHostToDevice), "c3d: head q");
    ck(cudaMemcpy(m.s.d, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice), "c3d: head d");
    return m;
}

// check the drafter GGUF's metadata keys and fill taps/eps/rope base/mask token
struct D2Meta {
    int taps[D2TAPS] = {21, 28, 35, 44, 50};
    int mask_token = 18;
    float eps = 1e-5f, rope_base = 1e7f;
};
inline D2Meta d2c_check_meta(Gguf& g) {
    D2Meta m;
    const auto num = [&](const char* key, long long want) {
        if (!g.has(key)) throw std::runtime_error(std::string("c3d: drafter has no ") + key);
        const long long v = (long long) g.i(key);
        if (v != want) throw std::runtime_error(std::string("c3d: ") + key + " = " + std::to_string(v) + ", the Cascade drafter needs " + std::to_string(want));
    };
    num("dflash.block_count", D2L);
    num("dflash.embedding_length", N);
    num("dflash.feed_forward_length", D2FF);
    num("dflash.attention.head_count", D2H);
    num("dflash.attention.head_count_kv", D2KVH);
    num("dflash.block_size", D2BLK);
    num("dflash.conv_kernel_size", 2);
    num("dflash.conv_group_size", D2G);
    num("dflash.selector_rank", D2RANK);
    num("dflash.selector_top_k", D2K);
    num("dflash.attention.sliding_window", D2WIN);
    const std::vector<int64_t> tl = g.ia("dflash.target_layers");
    if ((int) tl.size() != D2TAPS) throw std::runtime_error("c3d: target_layers size");
    for (int k = 0; k < D2TAPS; ++k) {
        m.taps[k] = (int) tl[(size_t) k];
        if (m.taps[k] < 0 || m.taps[k] >= NL || (k > 0 && m.taps[k] <= m.taps[k - 1])) throw std::runtime_error("c3d: target_layers must ascend in the model");
    }
    if (g.has("dflash.rope.freq_base")) m.rope_base = (float) g.num("dflash.rope.freq_base");
    if (g.has("dflash.attention.layer_norm_rms_epsilon")) m.eps = (float) g.num("dflash.attention.layer_norm_rms_epsilon");
    if (g.has("tokenizer.ggml.mask_token_id")) m.mask_token = (int) g.i("tokenizer.ggml.mask_token_id");
    return m;
}

// load the drafter weights + allocate its buffers on one device; head_opt: the target's output head (whole vocab rows)
inline void d2c_load(Gguf& g, int dev, D2Card& d, bool with_head, const Tensor* outw, int head_row0 = 0, int head_nrows = -1) {
    d = D2Card();
    d.dev = dev;
    ck(cudaSetDevice(dev), "c3d: set");
    size_t part_max = 0;
    const auto part_of = [&](const D2Mat& mt) { part_max = std::max(part_max, gemv_part_floats(mt.rows, mt.cols)); };
    const auto bt = [&](int il, const char* name) { return &g.t("blk." + std::to_string(il) + "." + name); };
    const Tensor* fc = &g.t("fc.weight");
    if (fc->ne[0] != (int64_t) D2TAPS * N || fc->nrows() != N) throw std::runtime_error("c3d: fc.weight is not [N][5 N]");
    for (int k = 0; k < D2TAPS; ++k) d.fck[k] = upload(d, {fc}, k * N, N), part_of(d.fck[k]);
    std::vector<const Tensor*> kv, kn;
    for (int il = 0; il < D2L; ++il) {
        kv.push_back(bt(il, "attn_k.weight")), kv.push_back(bt(il, "attn_v.weight"));
        kn.push_back(bt(il, "attn_k_norm.weight"));
        d.qkv[il] = upload(d, {bt(il, "attn_q.weight"), bt(il, "attn_k.weight"), bt(il, "attn_v.weight")});
        d.wo[il] = upload(d, {bt(il, "attn_output.weight")});
        d.gu[il] = upload(d, {bt(il, "ffn_gate.weight"), bt(il, "ffn_up.weight")});
        d.down[il] = upload(d, {bt(il, "ffn_down.weight")});
        d.aproj[il] = upload(d, {bt(il, "attn_conv_proj.weight")});
        d.mproj[il] = upload(d, {bt(il, "ffn_conv_proj.weight")});
        if (d.qkv[il].rows != D2QKV || d.qkv[il].cols != N || d.wo[il].rows != N || d.wo[il].cols != D2Q ||
            d.gu[il].rows != 2 * D2FF || d.gu[il].cols != N || d.down[il].rows != N || d.down[il].cols != D2FF ||
            d.aproj[il].rows != D2DYN || d.mproj[il].rows != D2DYN)
            throw std::runtime_error("c3d: layer " + std::to_string(il) + ": shapes the Cascade drafter does not have");
        for (const D2Mat* mt : {&d.qkv[il], &d.wo[il], &d.gu[il], &d.down[il], &d.aproj[il], &d.mproj[il]}) part_of(*mt);
        d.anorm[il] = upload_f32(d, {bt(il, "attn_norm.weight")}, N);
        d.fnorm[il] = upload_f32(d, {bt(il, "ffn_norm.weight")}, N);
        d.qn[il] = upload_f32(d, {bt(il, "attn_q_norm.weight")}, D2HD);
        d.abase[il] = upload_f32(d, {bt(il, "attn_conv_base")}, (size_t) 4 * N);
        d.mbase[il] = upload_f32(d, {bt(il, "ffn_conv_base")}, (size_t) 4 * N);
    }
    d.kv_all = upload(d, kv);
    part_of(d.kv_all);
    d.kn_all = upload_f32(d, kn, D2HD);
    d.selh = upload(d, {&g.t("selector_hidden.weight")});
    part_of(d.selh);
    if (d.selh.rows != D2RANK || d.selh.cols != N) throw std::runtime_error("c3d: selector_hidden is not [256][N]");
    d.hnorm = upload_f32(d, {&g.t("enc.output_norm.weight")}, N);
    d.onorm = upload_f32(d, {&g.t("output_norm.weight")}, N);
    if (with_head && outw) {
        const int n0 = head_nrows > 0 ? head_nrows : (int) outw->nrows() - head_row0;
        d.head = upload_rowseg(d, *outw, head_row0, n0);
        part_of(d.head);
    }
    d.kc = dnew<uint16_t>(d, (size_t) D2L * D2RING * D2KVD);
    d.vc = dnew<uint16_t>(d, (size_t) D2L * D2RING * D2KVD);
    d.cx = dnew<float>(d, (size_t) MAXT * N);
    d.xin = dnew<float>(d, (size_t) MAXT * N);
    d.kvb = dnew<float>(d, (size_t) MAXT * D2L * 2 * D2KVD);
    d.emb = dnew<float>(d, (size_t) 2 * N);
    d.x = dnew<float>(d, (size_t) D2BLK * N);
    d.xn = dnew<float>(d, (size_t) D2BLK * N);
    d.c = dnew<float>(d, (size_t) D2BLK * N);
    d.dyn = dnew<float>(d, (size_t) D2BLK * D2DYN);
    d.qkvb = dnew<float>(d, (size_t) D2BLK * D2QKV);
    d.ao = dnew<float>(d, (size_t) D2BLK * D2Q);
    d.o = dnew<float>(d, (size_t) D2BLK * N);
    d.gub = dnew<float>(d, (size_t) D2BLK * 2 * D2FF);
    d.h = dnew<float>(d, (size_t) D2BLK * D2FF);
    d.part = dnew<float>(d, (size_t) D2BLK * D2H * D2NP * (D2HD + 2));
    d.hid = dnew<float>(d, (size_t) D2BLK * N);
    d.ctl = dnew<int>(d, 4);
    d.pos1 = dnew<int>(d, 1);
    d.gpart = dnew<float>(d, std::max<size_t>(part_max, 1));
    if (d.head.rows > 0) {
        d.logits = dnew<float>(d, (size_t) (D2BLK - 1) * d.head.rows);
        d.tv1 = dnew<float>(d, (size_t) (D2BLK - 1) * D2TS * D2K);
        d.ti1 = dnew<int>(d, (size_t) (D2BLK - 1) * D2TS * D2K);
        d.tv = dnew<float>(d, (size_t) (D2BLK - 1) * D2K);
        d.ti = dnew<int>(d, (size_t) (D2BLK - 1) * D2K);
        d.gout = dnew<float>(d, (size_t) (D2BLK - 1) * D2RANK);
    }
}

// the block pass on one card: d.emb holds the anchor row (row 0) and the mask rows (rows 1..D2BLK-1), d.ctl holds
// {P, vlo} (device int[2]); runs the 5 layers, the output norm, and when the head is present the top-D2K candidates
// per row and the selector gate.
inline void d2c_block(D2Card& d, const D2Conf& conf, void* st) {
    cudaStream_t s = S(st);
    const int R = D2BLK;
    const dim3 cg(grid(N), R);
    k_d2_block_in<<<grid((size_t) R * N), 256, 0, s>>>(d.emb, d.x, R);
    for (int il = 0; il < D2L; ++il) {
        k_d2_rms<<<R, 256, 0, s>>>(d.x, d.anorm[il], d.xn, conf.eps);
        gemv(d.aproj[il], d.xn, N, d.dyn, D2DYN, R, d.gpart, s);
        k_d2_conv<<<cg, 256, 0, s>>>(d.xn, d.dyn, d.abase[il], 0, d.c, 0);
        gemv(d.qkv[il], d.c, N, d.qkvb, D2QKV, R, d.gpart, s);
        k_d2_headrope<<<dim3(D2H, R), D2HD, 0, s>>>(d.qkvb, D2QKV, d.qn[il], conf.eps, d.ctl, conf.rope_base);
        k_d2_kvstore<<<dim3(D2KVH, R), D2HD, 0, s>>>(d.qkvb + D2Q, D2QKV, d.kn_all + (size_t) il * D2HD, conf.eps, d.ctl, conf.rope_base,
                                                      (__half*) d.kc + (size_t) il * D2RING * D2KVD, (__half*) d.vc + (size_t) il * D2RING * D2KVD);
        k_d2_attn<<<dim3(D2NP, D2KVH * D2QG), 256, 0, s>>>(d.qkvb, D2QKV, (const __half*) d.kc + (size_t) il * D2RING * D2KVD,
                                                           (const __half*) d.vc + (size_t) il * D2RING * D2KVD, d.ctl, R, d.part);
        k_d2_comb<<<dim3(D2H, R), D2HD, 0, s>>>(d.part, d.ao);
        gemv(d.wo[il], d.ao, D2Q, d.o, N, R, d.gpart, s);
        k_d2_conv<<<cg, 256, 0, s>>>(d.o, d.dyn, d.abase[il], 1, d.x, 1);
        k_d2_rms<<<R, 256, 0, s>>>(d.x, d.fnorm[il], d.xn, conf.eps);
        gemv(d.mproj[il], d.xn, N, d.dyn, D2DYN, R, d.gpart, s);
        k_d2_conv<<<cg, 256, 0, s>>>(d.xn, d.dyn, d.mbase[il], 0, d.c, 0);
        gemv(d.gu[il], d.c, N, d.gub, 2 * D2FF, R, d.gpart, s);
        k_d2_swiglu<<<grid((size_t) R * D2FF), 256, 0, s>>>(d.gub, d.h, R);
        gemv(d.down[il], d.h, D2FF, d.o, N, R, d.gpart, s);
        k_d2_conv<<<cg, 256, 0, s>>>(d.o, d.dyn, d.mbase[il], 1, d.x, 1);
    }
    k_d2_rms<<<R - 1, 256, 0, s>>>(d.x + N, d.onorm, d.hid, conf.eps);
    if (d.head.rows > 0) {
        const int nv = d.head.rows;
        gemv(d.head, d.hid, N, d.logits, nv, R - 1, d.gpart, s);
        const int span = (nv + D2TS - 1) / D2TS;
        k_d2_top16<<<dim3(R - 1, D2TS), 128, 0, s>>>(d.logits, nullptr, nv, nv, span, d.tv1, d.ti1);
        k_d2_top16<<<dim3(R - 1, 1), 128, 0, s>>>(d.tv1, d.ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, d.tv, d.ti);
        gemv(d.selh, d.hid, N, d.gout, D2RANK, R - 1, d.gpart, s);
    }
}

__global__ void k_d2_setint(int* p, int v) { p[0] = v; }

// d2_ingest with the start position as a scalar (sets d.pos1 on the stream, then the k/v store)
inline void d2_ingest_at(const D2Conf& conf, const D2Card& d, const float* cx, int T, int pos0, void* st) {
    k_d2_rms<<<T, 256, 0, S(st)>>>(cx, d.hnorm, d.xin, conf.eps);
    gemv(d.kv_all, d.xin, N, d.kvb, D2L * 2 * D2KVD, T, d.gpart, S(st));
    k_d2_setint<<<1, 1, 0, S(st)>>>(d.pos1, pos0);
    k_d2_kvstore<<<dim3(D2L * D2KVH, T), D2HD, 0, S(st)>>>(d.kvb, D2L * 2 * D2KVD, d.kn_all, conf.eps, d.pos1, conf.rope_base,
                                                           (__half*) d.kc, (__half*) d.vc);
}
