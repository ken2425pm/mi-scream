#if FNX_C3   // the FNX_C3 geometry is the only build that reads this file
// c3_load.cpp — Nemotron Cascade 3 30B-A3B (nemotron_h_moe) loader for the FNX_C3 build: GGUF validation against the
// geometry, the per-card placement plan, the Model constructor path, and the Q5_0 -> Q5_1 block repack (C3-4).
// Host code only (no CUDA): the same translation unit builds into the host-only check tool (tools/c3_load_check.cpp)
// and into the engine.
#include "c3_load.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fnx {
namespace {

const char* const P = "nemotron_h_moe.";

int64_t ki(const Gguf& g, const char* key) { return g.i(std::string(P) + key); }
double kf(const Gguf& g, const char* key) { return g.f(std::string(P) + key); }

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("c3: " + what);
}
void eq_i(const Gguf& g, const char* key, int64_t want) {
    const int64_t got = ki(g, key);
    expect(got == want, std::string("nemotron_h_moe.") + key + " is " + std::to_string(got) + ", want " + std::to_string(want));
}
void eq_f(const Gguf& g, const char* key, double want) {
    const double got = kf(g, key);
    expect(std::fabs(got - want) <= 1e-6 * std::max(1.0, std::fabs(want)),
           std::string("nemotron_h_moe.") + key + " is " + std::to_string(got) + ", want " + std::to_string(want));
}
void eq_s(const Gguf& g, const char* key, const std::string& want) {
    const std::string got = g.s(std::string(P) + key);
    expect(got == want, std::string("nemotron_h_moe.") + key + " is '" + got + "', want '" + want + "'");
}
void shape(const Tensor& t, int ndim, std::initializer_list<int64_t> want, const char* what) {
    // this file writes 4 dims (trailing 1s) even for vectors
    expect(t.n_dims >= ndim, std::string(t.name) + ": " + std::to_string(t.n_dims) + " dims, " + what);
    int i = 0;
    for (const int64_t w : want) {
        expect(t.ne[i] == w, std::string(t.name) + " ne[" + std::to_string(i) + "] is " + std::to_string(t.ne[i]) +
                                 ", want " + std::to_string(w) + " (" + what + ")");
        ++i;
    }
    for (int j = ndim; j < t.n_dims; ++j)
        expect(t.ne[j] == 1, std::string(t.name) + " ne[" + std::to_string(j) + "] is " + std::to_string(t.ne[j]) +
                                 ", want 1 (trailing dim, " + what + ")");
}
void type_in(const Tensor& t, std::initializer_list<uint32_t> ok, const char* what) {
    for (const uint32_t ty : ok)
        if (t.type == ty) return;
    throw std::runtime_error("c3: " + t.name + " is ggml type " + std::to_string(t.type) + ", want " + what);
}
void type_is(const Tensor& t, uint32_t ty, const char* what) { type_in(t, {ty}, what); }

// device bytes of n values of a ggml type on the card: Q5_0 is held after the Q5_1 repack (24 B / 32, C3-4)
double c3_dev_bytes(uint32_t ty, double n) {
    switch (ty) {
        case T_Q5_0: return n / 32 * 24;     // repacked to Q5_1
        case T_Q8_0: return n / 32 * 34;
        case T_Q4_K: return n / 256 * 144;
        case T_Q5_K: return n / 256 * 176;
        case T_F32: return n * 4;
        default: throw std::runtime_error("c3: c3_dev_bytes: ggml type " + std::to_string(ty) + " not handled");
    }
}

// the five ssm_in row runs of a card's 32 heads (of 10304): z / x (64 rows a head), B / C (128 rows a group, 8
// heads a group) and dt (1 row a head)
struct SsmRuns {
    int z0, nz;   // z rows [z0, z0 + nz)
    int x0, nx;
    int b0, nb;
    int c0, nc;
    int dt0, ndt;
    int total() const { return nz + nx + nb + nc + ndt; }
};
SsmRuns ssm_runs(const C3CardPlan& pc) {
    SsmRuns r{};
    r.z0 = pc.k0 * HS;          r.nz = pc.nk * HS;                                    // [0, 4096)
    r.x0 = 4096 + pc.k0 * HS;   r.nx = pc.nk * HS;                                    // [4096, 8192)
    const int gi = pc.k0 / (NVH / SSM_GROUPS);                                        // group index (4 groups a card)
    r.b0 = 8192 + gi * SSM_STATE; r.nb = (pc.nk / (NVH / SSM_GROUPS)) * SSM_STATE;    // [8192, 9216)
    r.c0 = 8192 + SSM_GROUPS * SSM_STATE + gi * SSM_STATE; r.nc = r.nb;               // [9216, 10240)
    r.dt0 = 8192 + 2 * SSM_GROUPS * SSM_STATE + pc.k0; r.ndt = pc.nk;                 // [10240, 10304)
    return r;
}

}  // namespace

void c3_validate(const Gguf& g) {
    expect(g.s("general.architecture") == "nemotron_h_moe", "the GGUF's architecture is not nemotron_h_moe");
    expect(!g.has_key(std::string(P) + "nextn_predict_layers"), "this GGUF names nextn_predict_layers; the FNX_C3 loader expects the 52-block file without an MTP head");
    expect(g.find("blk.52.attn_norm.weight") == nullptr, "this GGUF has a blk.52 (MTP); the FNX_C3 loader expects 52 blocks");

    eq_i(g, "block_count", NL);
    eq_i(g, "context_length", 1048576);
    eq_i(g, "embedding_length", N);
    eq_i(g, "vocab_size", 131072);
    eq_i(g, "attention.head_count", NQH);
    eq_i(g, "attention.key_length", HD);
    eq_i(g, "attention.value_length", HD);
    eq_f(g, "attention.layer_norm_rms_epsilon", 1e-5);
    eq_f(g, "attention.layer_norm_epsilon", 1e-5);
    // the file carries rope.dimension_count 84 and rope.freq_base 10000; the attention is NoPE (llama.cpp's
    // nemotron-h graph and the HF reference apply no rotary) — the keys are NOT read as a rotary dimension
    eq_i(g, "rope.dimension_count", 84);
    eq_f(g, "rope.freq_base", 10000.0);
    eq_i(g, "expert_count", NEXP);
    eq_i(g, "expert_used_count", TOPK);
    eq_i(g, "expert_shared_count", 1);
    eq_i(g, "expert_feed_forward_length", FF);
    eq_i(g, "expert_shared_feed_forward_length", FF_SH);
    eq_f(g, "expert_weights_scale", 2.5);
    eq_i(g, "expert_weights_norm", 1);
    eq_i(g, "expert_group_count", 1);
    eq_i(g, "ssm.conv_kernel", SSM_CONV);
    eq_i(g, "ssm.group_count", SSM_GROUPS);
    eq_i(g, "ssm.state_size", SSM_STATE);
    eq_i(g, "ssm.time_step_rank", NVH);
    eq_i(g, "ssm.inner_size", NVH * HS);

    // the two per-block arrays against the layer table (feed_forward_length / attention.head_count_kv)
    const std::vector<int64_t> ff = g.ia(std::string(P) + "feed_forward_length");
    const std::vector<int64_t> kv = g.ia(std::string(P) + "attention.head_count_kv");
    expect((int) ff.size() == NL && (int) kv.size() == NL, "feed_forward_length / attention.head_count_kv are not NL long");
    for (int l = 0; l < NL; ++l) {
        const std::string b = "block " + std::to_string(l) + ": ";
        expect(ff[(size_t) l] == (c3_is_moe(l) ? FF : 0), b + "feed_forward_length does not match the block table (MoE)");
        expect(kv[(size_t) l] == (c3_is_attn(l) ? NKVH : 0), b + "head_count_kv does not match the block table (attention)");
    }

    // every block's tensors: shapes and quant types as the file has them (C3-4: Q5_0 is repacked to Q5_1 at load)
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        shape(g.t(b + "attn_norm.weight"), 1, {N}, "attn_norm");
        type_is(g.t(b + "attn_norm.weight"), T_F32, "attn_norm (F32)");
        if (c3_is_ssm(l)) {
            const Tensor& si = g.t(b + "ssm_in.weight");
            shape(si, 2, {N, 2 * NVH * HS + 2 * SSM_GROUPS * SSM_STATE + NVH}, "ssm_in");
            type_is(si, T_Q5_0, "ssm_in (Q5_0)");
            shape(g.t(b + "ssm_conv1d.weight"), 2, {SSM_CONV, NVH * HS + 2 * SSM_GROUPS * SSM_STATE}, "ssm_conv1d");
            shape(g.t(b + "ssm_conv1d.bias"), 1, {NVH * HS + 2 * SSM_GROUPS * SSM_STATE}, "ssm_conv1d.bias");
            shape(g.t(b + "ssm_a"), 2, {1, NVH}, "ssm_a");
            shape(g.t(b + "ssm_d"), 2, {1, NVH}, "ssm_d");
            shape(g.t(b + "ssm_dt.bias"), 1, {NVH}, "ssm_dt.bias");
            shape(g.t(b + "ssm_norm.weight"), 2, {NVH * HS / SSM_GROUPS, SSM_GROUPS}, "ssm_norm.weight");
            for (const char* nm : {"ssm_conv1d.weight", "ssm_conv1d.bias", "ssm_a", "ssm_d", "ssm_dt.bias", "ssm_norm.weight"})
                type_is(g.t(b + nm), T_F32, nm);
            shape(g.t(b + "ssm_out.weight"), 2, {NVH * HS, N}, "ssm_out");
            type_in(g.t(b + "ssm_out.weight"), {T_Q4_K, T_Q8_0}, "ssm_out (Q4_K or Q8_0)");
        } else if (c3_is_attn(l)) {
            const Tensor& q = g.t(b + "attn_q.weight");
            shape(q, 2, {N, NQH * HD}, "attn_q");
            type_in(q, {T_Q5_0, T_Q8_0}, "attn_q (Q5_0 or Q8_0)");
            shape(g.t(b + "attn_k.weight"), 2, {N, NKVH * HD}, "attn_k");
            shape(g.t(b + "attn_v.weight"), 2, {N, NKVH * HD}, "attn_v");
            shape(g.t(b + "attn_output.weight"), 2, {NQH * HD, N}, "attn_output");
            type_is(g.t(b + "attn_k.weight"), T_Q8_0, "attn_k (Q8_0)");
            type_is(g.t(b + "attn_v.weight"), T_Q8_0, "attn_v (Q8_0)");
            type_is(g.t(b + "attn_output.weight"), T_Q5_K, "attn_output (Q5_K)");
        } else {   // MoE FFN block
            shape(g.t(b + "ffn_gate_inp.weight"), 2, {N, NEXP}, "ffn_gate_inp");
            type_is(g.t(b + "ffn_gate_inp.weight"), T_F32, "ffn_gate_inp (F32)");
            shape(g.t(b + "exp_probs_b.bias"), 1, {NEXP}, "exp_probs_b.bias");
            type_is(g.t(b + "exp_probs_b.bias"), T_F32, "exp_probs_b.bias (F32)");
            shape(g.t(b + "ffn_up_exps.weight"), 3, {N, FF, NEXP}, "ffn_up_exps");
            shape(g.t(b + "ffn_down_exps.weight"), 3, {FF, N, NEXP}, "ffn_down_exps");
            type_is(g.t(b + "ffn_up_exps.weight"), T_Q5_0, "ffn_up_exps (Q5_0)");
            type_in(g.t(b + "ffn_down_exps.weight"), {T_Q5_0, T_Q8_0}, "ffn_down_exps (Q5_0 or Q8_0)");
            shape(g.t(b + "ffn_up_shexp.weight"), 2, {N, FF_SH}, "ffn_up_shexp");
            shape(g.t(b + "ffn_down_shexp.weight"), 2, {FF_SH, N}, "ffn_down_shexp");
            type_is(g.t(b + "ffn_up_shexp.weight"), T_Q8_0, "ffn_up_shexp (Q8_0)");
            type_is(g.t(b + "ffn_down_shexp.weight"), T_Q8_0, "ffn_down_shexp (Q8_0)");
        }
    }
    shape(g.t("token_embd.weight"), 2, {N, 131072}, "token_embd");
    shape(g.t("output.weight"), 2, {N, 131072}, "output");
    shape(g.t("output_norm.weight"), 1, {N}, "output_norm");
    type_is(g.t("token_embd.weight"), T_Q5_0, "token_embd (Q5_0)");
    type_is(g.t("output.weight"), T_Q8_0, "output (Q8_0)");
    type_is(g.t("output_norm.weight"), T_F32, "output_norm (F32)");

    // no unknown tensors: every name is one the block table (and the three globals) allows
    for (const auto& kvp : g.tensors()) {
        const std::string& n = kvp.first;
        if (n == "token_embd.weight" || n == "output.weight" || n == "output_norm.weight") continue;
        expect(n.rfind("blk.", 0) == 0, "unexpected tensor " + n);
        const size_t dot = n.find('.', 4);
        expect(dot != std::string::npos, "unexpected tensor " + n);
        const int l = std::atoi(n.substr(4, dot - 4).c_str());
        expect(l >= 0 && l < NL && std::to_string(l) == n.substr(4, dot - 4), "unexpected tensor " + n);
        const std::string suf = n.substr(dot + 1);
        bool ok = suf == "attn_norm.weight";
        if (c3_is_ssm(l))
            ok = ok || suf == "ssm_in.weight" || suf == "ssm_conv1d.weight" || suf == "ssm_conv1d.bias" || suf == "ssm_a" ||
                 suf == "ssm_d" || suf == "ssm_dt.bias" || suf == "ssm_norm.weight" || suf == "ssm_out.weight";
        if (c3_is_attn(l)) ok = ok || suf == "attn_q.weight" || suf == "attn_k.weight" || suf == "attn_v.weight" || suf == "attn_output.weight";
        if (c3_is_moe(l))
            ok = ok || suf == "ffn_gate_inp.weight" || suf == "exp_probs_b.bias" || suf == "ffn_up_exps.weight" ||
                 suf == "ffn_down_exps.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight";
        expect(ok, "block " + std::to_string(l) + " has no tensor " + suf + " in the block table");
    }
}

C3Plan c3_plan(const Gguf& g) {
    C3Plan plan;
    const int vstep = (131072 + NCARD - 1) / NCARD;
    for (int c = 0; c < NCARD; ++c) {
        plan.cards.emplace_back();
        C3CardPlan& pc = plan.cards.back();
        pc.k0 = khead_first(NCARD, c);
        pc.nk = khead_count(NCARD, c);
        pc.q0 = c * (NQH / NCARD);
        pc.nq = NQH / NCARD;
        pc.kv0 = pc.q0 / (NQH / NKVH);   // the card's 16 Q heads attend ONE KV head: h // 16
        pc.nkv = 1;
        pc.ff0 = ff_lo(NCARD, c);
        pc.ff1 = ff_hi(NCARD, c);
        pc.sh0 = c * (FF_SH / NCARD);
        pc.sh1 = (c + 1) * (FF_SH / NCARD);
        pc.v0 = c * vstep;
        pc.v1 = std::min(131072, (c + 1) * vstep);
        pc.n_experts = C3_NMOE * NEXP;
    }
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (int c = 0; c < NCARD; ++c) {
            C3CardPlan& pc = plan.cards[(size_t) c];
            // attn_norm copied on every card
            pc.b_norm += (double) g.t(b + "attn_norm.weight").nbytes;
            if (c3_is_ssm(l)) {
                const Tensor& si = g.t(b + "ssm_in.weight");
                const Tensor& so = g.t(b + "ssm_out.weight");
                const Tensor& cw = g.t(b + "ssm_conv1d.weight");
                const Tensor& cb = g.t(b + "ssm_conv1d.bias");
                const Tensor& sn = g.t(b + "ssm_norm.weight");
                const SsmRuns r = ssm_runs(pc);
                // ssm_in: this card's 5152 rows of N (Q5_0 -> Q5_1 on the device)
                pc.b_ssm += c3_dev_bytes(si.type, (double) r.total() * (double) N);
                // ssm_out: N output rows, this card's nk*HS input columns
                pc.b_ssm += c3_dev_bytes(so.type, (double) N * (double) (pc.nk * HS));
                // conv weight [4][channels] and bias: this card's channels (z and x heads, B and C groups)
                const double ch = 2.0 * (double) (pc.nk * HS) + 2.0 * (double) (r.nb);
                pc.b_norm += ch * SSM_CONV * 4 + ch * 4;
                pc.b_norm += (double) pc.nk * 4 * 3;                                  // ssm_a, ssm_d, ssm_dt.bias
                pc.b_norm += (double) (sn.ne[0] * (pc.nk / (NVH / SSM_GROUPS))) * 4;  // ssm_norm: 4 groups of 512
            } else if (c3_is_attn(l)) {
                const Tensor& q = g.t(b + "attn_q.weight");
                const Tensor& k = g.t(b + "attn_k.weight");
                const Tensor& v = g.t(b + "attn_v.weight");
                const Tensor& o = g.t(b + "attn_output.weight");
                pc.b_attn += c3_dev_bytes(q.type, (double) (pc.nq * HD) * (double) N);
                pc.b_attn += c3_dev_bytes(k.type, (double) (pc.nkv * HD) * (double) N);
                pc.b_attn += c3_dev_bytes(v.type, (double) (pc.nkv * HD) * (double) N);
                pc.b_attn += c3_dev_bytes(o.type, (double) N * (double) (pc.nq * HD));
            } else {
                const Tensor& gi = g.t(b + "ffn_gate_inp.weight");
                const Tensor& ue = g.t(b + "ffn_up_exps.weight");
                const Tensor& de = g.t(b + "ffn_down_exps.weight");
                const Tensor& su = g.t(b + "ffn_up_shexp.weight");
                const Tensor& sd = g.t(b + "ffn_down_shexp.weight");
                // the router and its bias are replicated: both cards must pick the same experts
                pc.b_norm += (double) gi.nbytes + (double) g.t(b + "exp_probs_b.bias").nbytes;
                // shared expert, this card's FF slice: up rows [sh0, sh1), down input columns [sh0, sh1)
                pc.b_moe_other += c3_dev_bytes(su.type, (double) (pc.sh1 - pc.sh0) * (double) N);
                pc.b_moe_other += c3_dev_bytes(sd.type, (double) N * (double) (pc.sh1 - pc.sh0));
                // routed experts: up rows [ff0, ff1), down input columns [ff0, ff1)
                const double per_up = c3_dev_bytes(ue.type, (double) (pc.ff1 - pc.ff0) * (double) N);
                const double per_dn = c3_dev_bytes(de.type, (double) N * (double) (pc.ff1 - pc.ff0));
                pc.b_experts += (double) NEXP * (per_up + per_dn);
                pc.expert_slot = per_up + per_dn;
            }
        }
    }
    for (int c = 0; c < NCARD; ++c) {
        C3CardPlan& pc = plan.cards[(size_t) c];
        const Tensor& out = g.t("output.weight");
        pc.b_out = c3_dev_bytes(out.type, (double) (pc.v1 - pc.v0) * (double) N);
        pc.b_norm += (double) g.t("output_norm.weight").nbytes;
    }
    for (const auto& kvp : g.tensors())
        plan.total_tensors += (double) kvp.second.nbytes;
    plan.tok_embd = (double) g.t("token_embd.weight").nbytes;
    // the device total is the cards' shares; the Q5_0 repack is counted on the tensors that go to the cards
    // (token_embd stays a Q5_0 host-side tensor: one row gathered a token, C3-4/C3-10)
    plan.q5_0_file = plan.q5_1_dev = 0;
    for (const auto& kvp : g.tensors()) {
        if (kvp.second.type != T_Q5_0 || kvp.first == "token_embd.weight") continue;
        plan.q5_0_file += (double) kvp.second.nbytes;
    }
    plan.q5_1_dev = plan.q5_0_file / 22.0 * 24.0;
    plan.total_tensors = 0;
    for (const auto& pc : plan.cards) plan.total_tensors += pc.total();
    return plan;
}

void c3_print_plan(const C3Plan& p, std::FILE* f) {
    const double GB = 1e9, GIB = 1073741824.0;
    std::fprintf(f, "fnx: c3 placement plan (nemotron_h_moe, NCARD=%d): device tensors %.3f GB = %.2f GiB; token_embd host %.4f GiB\n",
                 NCARD, p.total_tensors / GB, p.total_tensors / GIB, p.tok_embd / GIB);
    std::fprintf(f, "fnx: c3   %-4s %9s %9s %9s %9s %9s %9s | %8s %7s\n", "card", "norm", "ssm", "attn", "shexp", "experts", "out", "total GiB", "headroom");
    for (int c = 0; c < (int) p.cards.size(); ++c) {
        const C3CardPlan& pc = p.cards[(size_t) c];
        const double total = pc.total();
        // KV at 512K: 6 attention layers x 1 KV head x 128 dim x 2 (K,V) int8 + f16 scale/32 = 1632 B a token; state 23 MiB
        const double kv = 1632.0 * 524288;
        const double state = 23.0 * 1048576.0;
        const double room = 15.98 * GIB - total - kv - state;
        std::fprintf(f, "fnx: c3   %-4d %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f | %8.3f %7.3f\n", c, pc.b_norm / GB, pc.b_ssm / GB,
                     pc.b_attn / GB, pc.b_moe_other / GB, pc.b_experts / GB, pc.b_out / GB, total / GIB, room / GIB);
        std::fprintf(f, "fnx: c3   card %d split: mamba heads [%d,%d) nk=%d | q[%d,%d) nq=%d kv[%d,%d) | ff[%d,%d) | shexp[%d,%d) | vocab[%d,%d)\n",
                     c, pc.k0, pc.k0 + pc.nk, pc.nk, pc.q0, pc.q0 + pc.nq, pc.nq, pc.kv0, pc.kv0 + pc.nkv, pc.ff0, pc.ff1,
                     pc.sh0, pc.sh1, pc.v0, pc.v1);
        std::fprintf(f, "fnx: c3   card %d: one expert on this card %.0f B; %d experts over %d MoE blocks; all resident (no expert cache); KV@512K %.3f GiB, Mamba state %.1f MiB\n",
                     c, pc.expert_slot, pc.n_experts, C3_NMOE, kv / GIB, state / 1048576.0);
    }
    std::fprintf(f, "fnx: c3   Q5_0 -> Q5_1 repack (C3-4, exact): file %.3f GB -> device %.3f GB (+%.3f GB = +%.1f%%)\n",
                 p.q5_0_file / GB, p.q5_1_dev / GB, (p.q5_1_dev - p.q5_0_file) / GB,
                 p.q5_0_file > 0 ? 100.0 * (p.q5_1_dev - p.q5_0_file) / p.q5_0_file : 0.0);
}

void c3_load(Model& m, Load how, Store* store, const std::string* image) {
    (void) store;
    (void) image;
    if (how != Load::PLAIN) throw std::runtime_error("fnx: c3: plain loads only (no holder / attach)");
    const Gguf& g = m.g;
    c3_validate(g);
    const C3Plan plan = c3_plan(g);
    c3_print_plan(plan);
    m.eps = (float) g.f(std::string(P) + "attention.layer_norm_rms_epsilon");
    m.rope_base = (float) g.f(std::string(P) + "rope.freq_base");   // unused: the attention is NoPE
    m.ctx_train = (int) g.i(std::string(P) + "context_length");
    m.tok_embd = &g.t("token_embd.weight");
    m.vocab = (int) m.tok_embd->ne[1];
    m.ple_table = nullptr;
    m.cards.resize((size_t) NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardW& cw = m.cards[(size_t) c];
        const C3CardPlan& pc = plan.cards[(size_t) c];
        cw.dev = c;
        cw.k0 = pc.k0;
        cw.nk = pc.nk;              // Mamba-2 heads [k0, k0 + nk)
        cw.q0 = pc.q0;
        cw.nq = pc.nq;
        cw.kv0 = pc.kv0;            // the card's one KV head
        cw.nkv = pc.nkv;
        cw.ff0 = pc.ff0;
        cw.ff1 = pc.ff1;
        cw.v0 = pc.v0;
        cw.v1 = pc.v1;
        cw.vheads.clear();
        for (int v = 0; v < NVH; ++v)
            if (vhead_card(NCARD, v) == c) cw.vheads.push_back(v);
        cw.L.resize(NL);
        cw.bytes = (size_t) pc.total();
        cw.host_bytes = 0;          // all experts resident: no host copy
    }
    // The device placement (tensor slices, the Q5_0 -> Q5_1 repack, the Mamba-2 state and KV pools) is the C3-4..10
    // work: C3-5..8 the kernel families, C3-10 the assembled forward and serve.
    throw std::runtime_error(
        "fnx: c3: the geometry validated and the placement plan printed, but the device loader is not built yet "
        "(C3-5..10: Mamba-2, attention, MoE FFN decode, the Q5_0 -> Q5_1 repack, the assembled forward)");
}

// ---- C3-4: Q5_0 -> Q5_1 block conversion ----

namespace {

inline float c3_h2f(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}
inline uint16_t c3_f2h(float f) {
    _Float16 h = (_Float16) f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

}  // namespace

void c3_q5_0_block_to_q5_1(const uint8_t* src, uint8_t* dst) {
    // block_q5_0: d(2) qh(4) qs(16); block_q5_1: d(2) m(2) qh(4) qs(16)
    uint16_t d;
    std::memcpy(&d, src, 2);
    const float fd = c3_h2f(d);
    const uint16_t m = c3_f2h(-16.0f * fd);   // exact while |d| <= 4096 (c3_q5_0_scan checks the file)
    std::memcpy(dst, src, 2);
    std::memcpy(dst + 2, &m, 2);
    std::memcpy(dst + 4, src + 2, 4);         // qh
    std::memcpy(dst + 8, src + 6, 16);        // qs
}

bool c3_q5_0_block_repack_exact(const uint8_t* src) {
    uint16_t d;
    std::memcpy(&d, src, 2);
    const float fd = c3_h2f(d);
    if (!std::isfinite(fd)) return false;
    uint16_t m;
    const uint16_t mu = c3_f2h(-16.0f * fd);
    std::memcpy(&m, &mu, 2);
    return c3_h2f(m) == -16.0f * fd;
}

void c3_q5_0_block_dequant(const uint8_t* src, float* y) {
    uint16_t db;
    std::memcpy(&db, src, 2);
    const float d = c3_h2f(db);
    uint32_t qh;
    std::memcpy(&qh, src + 2, 4);
    const uint8_t* qs = src + 6;
    for (int j = 0; j < 16; ++j) {
        const uint8_t x = qs[j];
        const int q0 = (int) ((x & 0x0F) | (((qh >> j) << 4) & 0x10));      // unsigned arithmetic: cast before -16
        const int q1 = (int) ((x >> 4) | ((qh >> (j + 12)) & 0x10));
        y[j]      = d * (float) (q0 - 16);
        y[j + 16] = d * (float) (q1 - 16);
    }
}

void c3_q5_1_block_dequant(const uint8_t* src, float* y) {
    uint16_t db, mb;
    std::memcpy(&db, src, 2);
    std::memcpy(&mb, src + 2, 2);
    const float d = c3_h2f(db), m = c3_h2f(mb);
    uint32_t qh;
    std::memcpy(&qh, src + 4, 4);
    const uint8_t* qs = src + 8;
    for (int j = 0; j < 16; ++j) {
        const uint8_t x = qs[j];
        y[j]      = d * ((x & 0x0F) | (((qh >> j) << 4) & 0x10)) + m;
        y[j + 16] = d * ((x >> 4) | ((qh >> (j + 12)) & 0x10)) + m;
    }
}

C3Q5Scan c3_q5_0_scan(const Gguf& g) {
    C3Q5Scan s;
    for (const auto& kvp : g.tensors()) {
        const Tensor& t = kvp.second;
        if (t.type != T_Q5_0) continue;
        const uint64_t nb = t.nbytes / 22;
        const uint8_t* p = t.data;
        for (uint64_t i = 0; i < nb; ++i, p += 22) {
            uint16_t d;
            std::memcpy(&d, p, 2);
            const float fd = c3_h2f(d);
            const double ad = std::fabs((double) fd);
            if (ad > s.max_abs_d) s.max_abs_d = ad;
            if (!c3_q5_0_block_repack_exact(p)) ++s.inexact;
        }
        s.blocks += nb;
    }
    return s;
}

}  // namespace fnx
#endif  // FNX_C3
