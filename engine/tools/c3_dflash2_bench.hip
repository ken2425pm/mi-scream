// c3_dflash2_bench.hip — the Cascade-3 DFlash2 drafter block pass (t_04818eee) on one card of the box:
// loader shape checks against the drafter GGUF, then ingest of synthetic context rows + the 8-row block, checksum
// and timing. Usage: c3_dflash2_bench CASCADE_DFLASH2.gguf [iters]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "c3_dflash2.cuh"

using namespace fnx;
using namespace fnx::c3d;
#include "c3_dflash2_ref.inc"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "c3_dflash2_bench: %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// selector row of a Q8_0 [vocab][256] table as D2RANK floats (as dflash2.cpp sel_row)
static void sel_row(const Tensor* t, int id, float* out) {
    const uint8_t* row = t->data + (size_t) id * t->row_bytes();
    for (int b = 0; b < D2RANK / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, row + b * 34, 2);
        __half h; std::memcpy(&h, &dh, 2);
        const float d = __half2float(h);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) row[b * 34 + 2 + j];
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s drafter.gguf [iters] [target.gguf for the head/selector walk]\n", argv[0]); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;
    const char* target_path = argc > 3 ? argv[3] : nullptr;
    Gguf g(argv[1]);
    // metadata gates
    const auto ck_num = [&](const char* key, long long want) {
        if (!g.has(key)) { std::fprintf(stderr, "missing %s\n", key); std::exit(2); }
        const long long v = (long long) g.i(key);
        if (v != want) { std::fprintf(stderr, "%s = %lld, want %lld\n", key, v, want); std::exit(2); }
        return v;
    };
    ck_num("dflash.block_count", D2L);
    ck_num("dflash.embedding_length", N);
    ck_num("dflash.feed_forward_length", D2FF);
    ck_num("dflash.attention.head_count", D2H);
    ck_num("dflash.attention.head_count_kv", D2KVH);
    ck_num("dflash.block_size", D2BLK);
    ck_num("dflash.conv_kernel_size", 2);
    ck_num("dflash.conv_group_size", D2G);
    ck_num("dflash.selector_rank", D2RANK);
    ck_num("dflash.selector_top_k", D2K);
    ck_num("dflash.attention.sliding_window", D2WIN);
    const std::vector<int64_t> tl = g.ia("dflash.target_layers");
    if (tl.size() != D2TAPS) { std::fprintf(stderr, "target_layers size %zu\n", tl.size()); return 2; }
    std::printf("meta ok: %d layers, block %d, taps", D2L, D2BLK);
    for (auto v : tl) std::printf(" %lld", (long long) v);
    std::printf(", N %d FF %d Q %d KV %d\n", N, D2FF, D2Q, D2KVD);

    D2Conf conf;
    if (g.has("dflash.rope.freq_base")) conf.rope_base = (float) g.num("dflash.rope.freq_base");
    if (g.has("dflash.attention.layer_norm_rms_epsilon")) conf.eps = (float) g.num("dflash.attention.layer_norm_rms_epsilon");

    D2Card d;
    d.dev = 0;
    CK(cudaSetDevice(0));
    size_t part_max = 0;
    const auto part_of = [&](const D2Mat& mt) { part_max = std::max(part_max, gemv_part_floats(mt.rows, mt.cols)); };
    const auto bt = [&](int il, const char* name) { return &g.t("blk." + std::to_string(il) + "." + name); };
    const Tensor* fc = &g.t("fc.weight");
    if (fc->ne[0] != (int64_t) D2TAPS * N || fc->nrows() != N) { std::fprintf(stderr, "fc.weight dims %lld x %lld\n", (long long) fc->ne[0], (long long) fc->nrows()); return 2; }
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
            d.aproj[il].rows != D2DYN || d.mproj[il].rows != D2DYN) {
            std::fprintf(stderr, "layer %d shapes: qkv %d x %d, wo %d x %d, gu %d x %d, down %d x %d, conv %d x %d\n", il,
                         d.qkv[il].rows, d.qkv[il].cols, d.wo[il].rows, d.wo[il].cols, d.gu[il].rows, d.gu[il].cols,
                         d.down[il].rows, d.down[il].cols, d.aproj[il].rows, d.aproj[il].cols);
            return 2;
        }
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
    if (d.selh.rows != D2RANK || d.selh.cols != N) { std::fprintf(stderr, "selector_hidden %d x %d\n", d.selh.rows, d.selh.cols); return 2; }
    d.hnorm = upload_f32(d, {&g.t("enc.output_norm.weight")}, N);
    d.onorm = upload_f32(d, {&g.t("output_norm.weight")}, N);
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
    D2Mat head;            // the target's output head over the whole vocabulary (draft logits), when a target gguf is given
    bool head_ok = false;
    Gguf* gm = nullptr;
    if (target_path) {
        gm = new Gguf(target_path);
        const Tensor& ow = gm->t("output.weight");
        if (ow.type != T_Q8_0 || ow.ne[0] != N) { std::fprintf(stderr, "target output.weight: not [vocab][%d] Q8_0\n", N); return 2; }
        head = upload(d, {&ow});
        part_of(head);
        head_ok = head.rows > 0 && head.cols == N;
        std::printf("target head: %d x %d (vocab %d)\n", head.rows, head.cols, head.rows);
    }
    d.gpart = dnew<float>(d, std::max<size_t>(part_max, 1));
    float *d_tv1 = nullptr, *d_tv = nullptr, *d_logits = nullptr;
    int *d_ti1 = nullptr, *d_ti = nullptr;
    if (head_ok) {
        const size_t nv = (size_t) head.rows;
        d_logits = dnew<float>(d, (size_t) (D2BLK - 1) * nv);
        d_tv1 = dnew<float>(d, (size_t) (D2BLK - 1) * D2TS * D2K);
        d_ti1 = dnew<int>(d, (size_t) (D2BLK - 1) * D2TS * D2K);
        d_tv = dnew<float>(d, (size_t) (D2BLK - 1) * D2K);
        d_ti = dnew<int>(d, (size_t) (D2BLK - 1) * D2K);
        d.gout = dnew<float>(d, (size_t) (D2BLK - 1) * D2RANK);
    }
    std::printf("loaded: part_max %.2f MB, kv_all %d x %d, gu %d x %d, down %d x %d, fc[0] %d x %d\n", part_max * 4 / 1e6,
                d.kv_all.rows, d.kv_all.cols, d.gu[0].rows, d.gu[0].cols, d.down[0].rows, d.down[0].cols, d.fck[0].rows, d.fck[0].cols);

    // synthetic inputs: 4 context rows at positions 0..3 (taps), anchor + mask emb rows, block at P = 4
    uint64_t s = 0x5EEDC3D0ull;
    auto rnd = [&]() { s += 0x9E3779B97F4A7C15ull; uint64_t z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return (float) (((z ^ (z >> 31)) >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; };
    const int CT = 4;   // context rows
    std::vector<float> htap((size_t) CT * N), hemp((size_t) 2 * N);
    for (auto& v : htap) v = rnd();
    for (auto& v : hemp) v = rnd();
    float *d_tap = dnew<float>(d, (size_t) CT * N);
    CK(cudaMemcpy(d.emb, hemp.data(), hemp.size() * 4, cudaMemcpyHostToDevice));
    int hpos[2] = {0, 0};

    auto run = [&](bool reset_ring) {
        if (reset_ring) {
            CK(cudaMemset(d.kc, 0, (size_t) D2L * D2RING * D2KVD * 2));
            CK(cudaMemset(d.vc, 0, (size_t) D2L * D2RING * D2KVD * 2));
            CK(cudaMemset(d.cx, 0, (size_t) MAXT * N * 4));
            // ingest context rows at positions 0..CT-1 through the 5 fc taps + k/v ring
            for (int k = 0; k < D2TAPS; ++k) {
                CK(cudaMemcpy(d_tap, htap.data(), htap.size() * 4, cudaMemcpyHostToDevice));
                d2_fc(d, d.fck[k], d_tap, CT, k > 0, 0);
            }
            hpos[0] = 0;
            CK(cudaMemcpy(d.ctl, hpos, 8, cudaMemcpyHostToDevice));
            d2_ingest(conf, d, d.cx, CT, d.ctl, 0);   // k/v at positions 0..CT-1
        }
        // block at P = CT
        hpos[0] = CT; hpos[1] = 0;   // P, vlo
        CK(cudaMemcpy(d.ctl, hpos, 8, cudaMemcpyHostToDevice));
        const int R = D2BLK;
        CK(cudaDeviceSynchronize());
        const dim3 cg(grid(N), R);
        k_d2_block_in<<<grid((size_t) R * N), 256>>>(d.emb, d.x, R);
        for (int il = 0; il < D2L; ++il) {
            k_d2_rms<<<R, 256>>>(d.x, d.anorm[il], d.xn, conf.eps);
            gemv(d.aproj[il], d.xn, N, d.dyn, D2DYN, R, d.gpart, 0);
            k_d2_conv<<<cg, 256>>>(d.xn, d.dyn, d.abase[il], 0, d.c, 0);
            gemv(d.qkv[il], d.c, N, d.qkvb, D2QKV, R, d.gpart, 0);
            k_d2_headrope<<<dim3(D2H, R), D2HD>>>(d.qkvb, D2QKV, d.qn[il], conf.eps, d.ctl, conf.rope_base);
            k_d2_kvstore<<<dim3(D2KVH, R), D2HD>>>(d.qkvb + D2Q, D2QKV, d.kn_all + (size_t) il * D2HD, conf.eps, d.ctl, conf.rope_base,
                                                   (__half*) d.kc + (size_t) il * D2RING * D2KVD, (__half*) d.vc + (size_t) il * D2RING * D2KVD);
            k_d2_attn<<<dim3(D2NP, D2KVH * D2QG), 256>>>(d.qkvb, D2QKV, (const __half*) d.kc + (size_t) il * D2RING * D2KVD,
                                                         (const __half*) d.vc + (size_t) il * D2RING * D2KVD, d.ctl, R, d.part);
            k_d2_comb<<<dim3(D2H, R), D2HD>>>(d.part, d.ao);
            gemv(d.wo[il], d.ao, D2Q, d.o, N, R, d.gpart, 0);
            k_d2_conv<<<cg, 256>>>(d.o, d.dyn, d.abase[il], 1, d.x, 1);
            k_d2_rms<<<R, 256>>>(d.x, d.fnorm[il], d.xn, conf.eps);
            gemv(d.mproj[il], d.xn, N, d.dyn, D2DYN, R, d.gpart, 0);
            k_d2_conv<<<cg, 256>>>(d.xn, d.dyn, d.mbase[il], 0, d.c, 0);
            gemv(d.gu[il], d.c, N, d.gub, 2 * D2FF, R, d.gpart, 0);
            k_d2_swiglu<<<grid((size_t) R * D2FF), 256>>>(d.gub, d.h, R);
            gemv(d.down[il], d.h, D2FF, d.o, N, R, d.gpart, 0);
            k_d2_conv<<<cg, 256>>>(d.o, d.dyn, d.mbase[il], 1, d.x, 1);
        }
        k_d2_rms<<<R - 1, 256>>>(d.x + N, d.onorm, d.hid, conf.eps);
        if (head_ok) {
            const int nv = head.rows;
            gemv(head, d.hid, N, d_logits, nv, R - 1, d.gpart, 0);
            const int span = (nv + D2TS - 1) / D2TS;
            k_d2_top16<<<dim3(R - 1, D2TS), 128>>>(d_logits, nullptr, nv, nv, span, d_tv1, d_ti1);
            k_d2_top16<<<dim3(R - 1, 1), 128>>>(d_tv1, d_ti1, D2TS * D2K, D2TS * D2K, D2TS * D2K, d_tv, d_ti);
            gemv(d.selh, d.hid, N, d.gout, D2RANK, R - 1, d.gpart, 0);
        }
        CK(cudaDeviceSynchronize());
    };
    auto grab = [&]() {
        std::vector<float> h((size_t) (D2BLK - 1) * N);
        CK(cudaMemcpy(h.data(), d.hid, h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    run(true);
    std::vector<float> y1 = grab();
    run(true);
    std::vector<float> y2 = grab();
    int nbad = 0; float worst = 0;
    for (size_t i = 0; i < y1.size(); ++i)
        if (std::memcmp(&y1[i], &y2[i], 4) != 0) { ++nbad; worst = std::max(worst, std::abs(y1[i] - y2[i])); }
    std::printf("block (T=%d anchor + %d mask, P=%d): hid chk %016llx, repeat mismatches %d (%.3e)\n", D2BLK, D2BLK - 1, CT,
                (unsigned long long) fnv(y1.data(), y1.size()), nbad, worst);
    if (head_ok) {
        std::vector<float> htv((size_t) (D2BLK - 1) * D2K), hgate((size_t) (D2BLK - 1) * D2RANK);
        std::vector<int> hti((size_t) (D2BLK - 1) * D2K);
        CK(cudaMemcpy(htv.data(), d_tv, htv.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hti.data(), d_ti, hti.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hgate.data(), d.gout, hgate.size() * 4, cudaMemcpyDeviceToHost));
        const Tensor* sp = &gm->t("selector_predecessor.weight");
        const Tensor* sn = &gm->t("selector_successor.weight");
        int prev = 1;   // a seed token for the walk's first <A[prev]>
        std::printf("walk (anchor prev=%d):", prev);
        for (int e = 0; e < D2BLK - 1; ++e) {
            float A[D2RANK], B[D2RANK];
            sel_row(sp, prev, A);
            const float* gv = hgate.data() + (size_t) e * D2RANK;
            for (int r = 0; r < D2RANK; ++r) A[r] *= gv[r];
            std::vector<std::pair<float, int>> cand;
            for (int k = 0; k < D2K; ++k) {
                const int tok = hti[((size_t) 0 * D2BLK + e) * D2K + k];
                if (tok < 0) continue;
                sel_row(sn, tok, B);
                float a = 0.0f;
                for (int r = 0; r < D2RANK; ++r) a += A[r] * B[r];
                cand.emplace_back(htv[((size_t) 0 * D2BLK + e) * D2K + k] + a, tok);
            }
            std::sort(cand.begin(), cand.end(), [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            if (cand.empty()) break;
            std::printf(" [%d]=%d(%.3f, logit %.3f)", e, cand[0].second, cand[0].first, htv[((size_t) 0 * D2BLK + e) * D2K]);
            prev = cand[0].second;
        }
        std::printf("\n");
    }
    // double-precision host reference for block row 1 (hid row 0)
    const std::vector<double> href = h_ref_hid1(g, CT, htap, hemp, conf.eps, conf.rope_base);
    double worst_e = 0.0, refmax = 0.0;
    for (int i = 0; i < N; ++i) refmax = std::max(refmax, std::abs(href[(size_t) i]));
    for (int i = 0; i < N; ++i) worst_e = std::max(worst_e, std::abs((double) y1[(size_t) i] - href[(size_t) i]));
    const double rel = worst_e / std::max(refmax, 1e-30);
    std::printf("hid row1 vs fp64 host ref: max abs %.3e, rel %.3e (refmax %.2f) -> %s\n", worst_e, rel, refmax, rel <= 2e-3 ? "PASS" : "FAIL");
    const bool ref_ok = rel <= 2e-3;
    // finite check
    int nnan = 0;
    for (float v : y1) if (!std::isfinite(v)) ++nnan;
    std::printf("non-finite hid values: %d / %zu\n", nnan, y1.size());

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    run(true);
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) run(true);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("block pass: %.2f us a block (incl the ingest of %d context rows), %d iters\n", ms * 1000.0 / iters, CT, iters);
    std::printf("RESULT: %s\n", (nnan == 0 && nbad == 0 && ref_ok) ? "PASS" : "FAIL");
    return (nnan == 0 && nbad == 0 && ref_ok) ? 0 : 1;
}
