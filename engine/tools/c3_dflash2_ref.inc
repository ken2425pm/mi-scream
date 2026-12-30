// host double-precision reference for the Cascade-3 drafter block rows t = 0, 1 (GPU hid row 0 is block row 1)
// included by c3_dflash2_bench.hip

static inline double h2d_h(uint16_t u) { __half h; std::memcpy(&h, &u, 2); return (double) __half2float(h); }
static inline uint16_t d2h_h(double v) { __half h = __float2half((float) v); uint16_t u; std::memcpy(&u, &h, 2); return u; }
static inline double h_round16(double v) { return h2d_h(d2h_h(v)); }

// Q8_0 tensor row-major (ne0 = cols values, rows = ne1) times x[0..ncols) sliced at col0; y gets rows r0..r1
static void h_mm(const Tensor& t, size_t col0, size_t ncols, const double* x, double* y, int r0, int r1) {
    const size_t rowb = t.row_bytes();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = t.data + (size_t) r * rowb;
        double acc = 0.0;
        for (size_t b = 0; b < ncols / 32; ++b) {
            const uint8_t* blk = row + (col0 / 32 + b) * 34;
            const double d = h2d_h(*(const uint16_t*) blk);
            const int8_t* qs = (const int8_t*) (blk + 2);
            for (int j = 0; j < 32; ++j) acc += d * (double) qs[j] * x[(size_t) b * 32 + j];
        }
        y[r - r0] = acc;
    }
}
static std::vector<double> h_mmv(const Tensor& t, const std::vector<double>& x, int col0, int ncols) {
    std::vector<double> y((size_t) t.nrows());
    h_mm(t, (size_t) col0, (size_t) ncols, x.data(), y.data(), 0, (int) t.nrows());
    return y;
}
static std::vector<double> h_f32v(const Tensor& t) {
    std::vector<double> v((size_t) (t.nbytes / 4));
    const float* f = (const float*) t.data;
    for (size_t i = 0; i < v.size(); ++i) v[i] = (double) f[i];
    return v;
}
static std::vector<double> h_rms(const std::vector<double>& x, const std::vector<double>& w, double eps) {
    double ss = 0.0;
    for (size_t i = 0; i < x.size(); ++i) ss += x[i] * x[i];
    const double k = 1.0 / std::sqrt(ss / (double) x.size() + eps);
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * k * w[i];
    return y;
}
static std::vector<double> h_conv(const std::vector<double>& y0, const std::vector<double>* y1, const std::vector<double>& dyn,
                                  const std::vector<double>& base, int side, const std::vector<double>* acc_into) {
    const double* b = base.data() + (size_t) side * 2 * N;
    const double* dd = dyn.data() + (size_t) side * 2 * D2NG;   // the conv's side slice of the projection
    std::vector<double> out(N);
    for (int e = 0; e < N; ++e) {
        double o = (b[e] + dd[(size_t) e / D2G]) * y0[(size_t) e];
        if (y1) o += (b[N + e] + dd[(size_t) D2NG + (size_t) e / D2G]) * (*y1)[(size_t) e];
        out[(size_t) e] = acc_into ? (*acc_into)[(size_t) e] + o : o;
    }
    return out;
}
static void h_rope_head(std::vector<double>& v, const std::vector<double>& wq, double eps, int pos, double base) {
    double ss = 0.0;
    for (int i = 0; i < D2HD; ++i) ss += v[(size_t) i] * v[(size_t) i];
    const double k = 1.0 / std::sqrt(ss / (double) D2HD + eps);
    double hv[D2HD];
    for (int i = 0; i < D2HD; ++i) hv[i] = v[(size_t) i] * k * wq[(size_t) i];
    for (int i = 0; i < D2HD; ++i) {
        const int j = i & 63;
        const double th = (double) pos * std::pow(base, -2.0 * (double) j / (double) D2HD);
        const double c = std::cos(th), s = std::sin(th);
        v[(size_t) i] = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
    }
}
static void h_knorm_rope(std::vector<double>& v, const std::vector<double>& wk, double eps, int pos, double base) {
    double ss = 0.0;
    for (int i = 0; i < D2HD; ++i) ss += v[(size_t) i] * v[(size_t) i];
    const double k = 1.0 / std::sqrt(ss / (double) D2HD + eps);
    double hv[D2HD];
    for (int i = 0; i < D2HD; ++i) hv[i] = v[(size_t) i] * k * wk[(size_t) i];
    for (int i = 0; i < D2HD; ++i) {
        const int j = i & 63;
        const double th = (double) pos * std::pow(base, -2.0 * (double) j / (double) D2HD);
        const double c = std::cos(th), s = std::sin(th);
        v[(size_t) i] = i < 64 ? hv[i] * c - hv[i + 64] * s : hv[i - 64] * s + hv[i] * c;
    }
}

// block row 1's hid (GPU d.hid row 0): synthetic taps/emb same as the bench; context CT rows at positions 0..CT-1
static std::vector<double> h_ref_hid1(Gguf& g, int CT, const std::vector<float>& htap, const std::vector<float>& hemp,
                                      double eps, double base) {
    const Tensor& fc = g.t("fc.weight");
    // context fc sums over the 5 taps -> cx[CT][N]
    std::vector<std::vector<double>> cxr((size_t) CT, std::vector<double>(N, 0.0));
    for (int k = 0; k < D2TAPS; ++k)
        for (int t = 0; t < CT; ++t) {
            std::vector<double> x(N);
            for (int i = 0; i < N; ++i) x[(size_t) i] = (double) htap[(size_t) t * N + i];
            const std::vector<double> y = h_mmv(fc, x, k * N, N);
            for (int i = 0; i < N; ++i) cxr[(size_t) t][(size_t) i] += y[(size_t) i];
        }
    // per-layer ring: [1][DRING?] store positions 0..CT+1 only: k/v [D2KVD]
    std::vector<std::vector<std::vector<double>>> rk((size_t) D2L), rv((size_t) D2L);
    for (int il = 0; il < D2L; ++il) {
        rk[(size_t) il].assign((size_t) (CT + 2), std::vector<double>(D2KVD, 0.0));
        rv[(size_t) il].assign((size_t) (CT + 2), std::vector<double>(D2KVD, 0.0));
        const std::vector<double> hnorm = h_f32v(g.t("enc.output_norm.weight"));
        const Tensor& wk = g.t("blk." + std::to_string(il) + ".attn_k.weight");
        const Tensor& wv = g.t("blk." + std::to_string(il) + ".attn_v.weight");
        const std::vector<double> kn = h_f32v(g.t("blk." + std::to_string(il) + ".attn_k_norm.weight"));
        for (int t = 0; t < CT; ++t) {
            const std::vector<double> xin = h_rms(cxr[(size_t) t], hnorm, eps);
            std::vector<double> kv = h_mmv(wk, xin, 0, N);
            std::vector<double> vv = h_mmv(wv, xin, 0, N);
            for (int h = 0; h < D2KVH; ++h) {
                std::vector<double> kh(kv.begin() + h * D2HD, kv.begin() + (h + 1) * D2HD);
                h_knorm_rope(kh, kn, eps, t, base);
                for (int i = 0; i < D2HD; ++i) {
                    rk[(size_t) il][(size_t) t][(size_t) (h * D2HD + i)] = h_round16(kh[(size_t) i]);
                    rv[(size_t) il][(size_t) t][(size_t) (h * D2HD + i)] = h_round16(vv[(size_t) (h * D2HD + i)]);
                }
            }
        }
    }
    // block rows 0, 1
    std::vector<std::vector<double>> x((size_t) 2, std::vector<double>(N));
    for (int i = 0; i < N; ++i) {
        x[0][(size_t) i] = (double) hemp[(size_t) i];
        x[1][(size_t) i] = (double) hemp[(size_t) (N + i)];
    }
    for (int il = 0; il < D2L; ++il) {
        const std::string bt = "blk." + std::to_string(il) + ".";
        const std::vector<double> anorm = h_f32v(g.t(bt + "attn_norm.weight"));
        const std::vector<double> fnorm = h_f32v(g.t(bt + "ffn_norm.weight"));
        const std::vector<double> qn = h_f32v(g.t(bt + "attn_q_norm.weight"));
        const std::vector<double> abase = h_f32v(g.t(bt + "attn_conv_base"));
        const std::vector<double> mbase = h_f32v(g.t(bt + "ffn_conv_base"));
        const std::vector<double> kn = h_f32v(g.t(bt + "attn_k_norm.weight"));
        const Tensor& wq = g.t(bt + "attn_q.weight");
        const Tensor& wk = g.t(bt + "attn_k.weight");
        const Tensor& wv = g.t(bt + "attn_v.weight");
        const Tensor& wo = g.t(bt + "attn_output.weight");
        const Tensor& wgu = g.t(bt + "ffn_gate.weight");
        const Tensor& wup = g.t(bt + "ffn_up.weight");
        const Tensor& wdn = g.t(bt + "ffn_down.weight");
        const Tensor& wap = g.t(bt + "attn_conv_proj.weight");
        const Tensor& wmp = g.t(bt + "ffn_conv_proj.weight");
        std::vector<std::vector<double>> xn((size_t) 2), dyn((size_t) 2), cc((size_t) 2), qkv((size_t) 2), ao((size_t) 2), oo((size_t) 2), dyn2((size_t) 2), c2((size_t) 2), hh((size_t) 2), o2((size_t) 2);
        for (int t = 0; t < 2; ++t) xn[(size_t) t] = h_rms(x[(size_t) t], anorm, eps);
        for (int t = 0; t < 2; ++t) {
            dyn[(size_t) t] = h_mmv(wap, xn[(size_t) t], 0, N);
            cc[(size_t) t] = h_conv(xn[(size_t) t], t > 0 ? &xn[(size_t) (t - 1)] : nullptr, dyn[(size_t) t], abase, 0, nullptr);
            std::vector<double> qv = h_mmv(wq, cc[(size_t) t], 0, N);
            std::vector<double> kvv = h_mmv(wk, cc[(size_t) t], 0, N);
            std::vector<double> vvv = h_mmv(wv, cc[(size_t) t], 0, N);
            qkv[(size_t) t].resize(D2QKV);
            for (int h = 0; h < D2H; ++h) {
                std::vector<double> qh(qv.begin() + h * D2HD, qv.begin() + (h + 1) * D2HD);
                h_rope_head(qh, qn, eps, CT + t, base);
                for (int i = 0; i < D2HD; ++i) qkv[(size_t) t][(size_t) (h * D2HD + i)] = qh[(size_t) i];
            }
            for (int h = 0; h < D2KVH; ++h) {
                std::vector<double> kh(kvv.begin() + h * D2HD, kvv.begin() + (h + 1) * D2HD);
                h_knorm_rope(kh, kn, eps, CT + t, base);
                for (int i = 0; i < D2HD; ++i) {
                    rk[(size_t) il][(size_t) (CT + t)][(size_t) (h * D2HD + i)] = h_round16(kh[(size_t) i]);
                    rv[(size_t) il][(size_t) (CT + t)][(size_t) (h * D2HD + i)] = h_round16(vvv[(size_t) (h * D2HD + i)]);
                }
            }
        }
        for (int t = 0; t < 2; ++t) {
            ao[(size_t) t].resize(D2Q);
            const int npos = CT + t + 1;
            for (int h = 0; h < D2H; ++h) {
                const int gh = h / D2QPK;
                const double sc = 1.0 / std::sqrt((double) D2HD);
                std::vector<double> s((size_t) npos);
                double mx = -1e300;
                for (int j = 0; j < npos; ++j) {
                    double a = 0.0;
                    for (int d = 0; d < D2HD; ++d)
                        a += qkv[(size_t) t][(size_t) (h * D2HD + d)] * rk[(size_t) il][(size_t) j][(size_t) (gh * D2HD + d)];
                    s[(size_t) j] = a * sc;
                    if (s[(size_t) j] > mx) mx = s[(size_t) j];
                }
                double sum = 0.0;
                for (int j = 0; j < npos; ++j) { s[(size_t) j] = std::exp(s[(size_t) j] - mx); sum += s[(size_t) j]; }
                for (int d = 0; d < D2HD; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < npos; ++j) acc += s[(size_t) j] * rv[(size_t) il][(size_t) j][(size_t) (gh * D2HD + d)];
                    ao[(size_t) t][(size_t) (h * D2HD + d)] = acc / sum;
                }
            }
            oo[(size_t) t] = h_mmv(wo, ao[(size_t) t], 0, D2Q);
        }
        for (int t = 0; t < 2; ++t) x[(size_t) t] = h_conv(oo[(size_t) t], t > 0 ? &oo[(size_t) (t - 1)] : nullptr, dyn[(size_t) t], abase, 1, &x[(size_t) t]);
        for (int t = 0; t < 2; ++t) xn[(size_t) t] = h_rms(x[(size_t) t], fnorm, eps);
        for (int t = 0; t < 2; ++t) {
            dyn2[(size_t) t] = h_mmv(wmp, xn[(size_t) t], 0, N);
            c2[(size_t) t] = h_conv(xn[(size_t) t], t > 0 ? &xn[(size_t) (t - 1)] : nullptr, dyn2[(size_t) t], mbase, 0, nullptr);
            const std::vector<double> g1 = h_mmv(wgu, c2[(size_t) t], 0, N);
            const std::vector<double> u1 = h_mmv(wup, c2[(size_t) t], 0, N);
            hh[(size_t) t].resize(D2FF);
            for (int e = 0; e < D2FF; ++e) {
                const double gv = g1[(size_t) e];
                hh[(size_t) t][(size_t) e] = gv / (1.0 + std::exp(-gv)) * u1[(size_t) e];
            }
            o2[(size_t) t] = h_mmv(wdn, hh[(size_t) t], 0, D2FF);
        }
        for (int t = 0; t < 2; ++t) x[(size_t) t] = h_conv(o2[(size_t) t], t > 0 ? &o2[(size_t) (t - 1)] : nullptr, dyn2[(size_t) t], mbase, 1, &x[(size_t) t]);
    }
    const std::vector<double> onorm = h_f32v(g.t("output_norm.weight"));
    return h_rms(x[1], onorm, eps);
}
