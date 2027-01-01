// c3_load.hpp — Nemotron Cascade 3 30B-A3B (nemotron_h_moe) loader for the FNX_C3 geometry: validation of the GGUF
// against the geometry (C3-3), the per-card placement plan (host only, no CUDA), the Model constructor path, and
// the Q5_0 -> Q5_1 block repack (C3-4: exact, Q5_1's d*q + m with m = -16 d equals Q5_0's d*(q - 16)).
#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

#include "model.hpp"

#if FNX_C3
namespace fnx {

// What one card holds of the Cascade-3 model, by category (device bytes after the Q5_0 -> Q5_1 repack).
struct C3CardPlan {
    // the split (card_split.hpp's rule; card_split.hpp checks the two-card table)
    int k0 = 0, nk = 0;              // Mamba-2 heads [k0, k0 + nk) (32 of 64)
    int q0 = 0, nq = 0;              // attention query heads [q0, q0 + nq) (16 of 32)
    int kv0 = 0, nkv = 0;            // the card's KV head: [kv0, kv0 + nkv) = the one its Q heads attend (nkv = 1)
    int ff0 = 0, ff1 = 0;            // routed-expert FF slice [ff0, ff1) of FF (928 = 29 x 32)
    int sh0 = 0, sh1 = 0;            // shared-expert FF slice [sh0, sh1) of FF_SH (1856 = 58 x 32)
    int v0 = 0, v1 = 0;              // output (vocabulary) rows [v0, v1)
    // bytes on the device
    double b_norm = 0;               // norms, conv weights/bias, ssm_a/d/dt, ssm_norm, router + bias (replicated or sliced)
    double b_ssm = 0;                // Mamba-2 projections: ssm_in rows (z|x|B|C|dt, this card's heads) + ssm_out columns
    double b_attn = 0;               // attention q/k/v rows (this card's heads) + attn_output columns
    double b_moe_other = 0;          // shared expert (this card's slice)
    double b_experts = 0;            // routed experts, this card's FF slice, all C3_NMOE * NEXP
    double b_out = 0;                // output head rows [v0, v1)
    double expert_slot = 0;          // one expert's slice of a MoE block on this card (up + down)
    int n_experts = 0;               // C3_NMOE * NEXP
    double total() const { return b_norm + b_ssm + b_attn + b_moe_other + b_experts + b_out; }
};

struct C3Plan {
    std::vector<C3CardPlan> cards;
    double total_tensors = 0;   // device bytes of every card's share, summed over cards (all tensors but token_embd)
    double tok_embd = 0;        // token_embd's bytes (host RAM, gathered rows)
    double q5_0_file = 0;       // bytes of the Q5_0 tensors in the file (before the repack)
    double q5_1_dev = 0;        // their bytes after the repack on the devices
};

// Throws with a specific message when the GGUF is not the FNX_C3 geometry (keys, arrays, tensor shapes, types).
void c3_validate(const Gguf& g);
// The placement plan and its report (host only). Throws when the key/shape checks fail.
C3Plan c3_plan(const Gguf& g);
void c3_print_plan(const C3Plan& p, std::FILE* f = stderr);
// The Model constructor's FNX_C3 path (model.cpp): validates, fills the split tables and prints the plan; the device
// placement and the assembled forward are the C3-5..10 cards and throw until then.
void c3_load(Model& m, Load how, Store* store, const std::string* image);

// ---- C3-4: Q5_0 (ggml type 6) -> Q5_1 (type 7) block conversion, value-exact ----
// Q5_0: f16 d; qh[4]; qs[16]  (22 B / 32 values), value = d*(q - 16)
// Q5_1: f16 d; f16 m; qh[4]; qs[16]  (24 B / 32 values), value = d*q + m
// Same q bits; m = -16*d. With -16*d exact in f16, d*q + m equals d*(q-16) bit-for-bit in f32 (d*q is exact for
// 5-bit q, and the sum is exact too). c3_q5_0_block_repack_exact says whether that held for a block.
void c3_q5_0_block_to_q5_1(const uint8_t* src, uint8_t* dst);
bool c3_q5_0_block_repack_exact(const uint8_t* src);
// Dequantize one Q5_0 block (32 values) to f32, the ggml reference (dequantize_row_q5_0).
void c3_q5_0_block_dequant(const uint8_t* src, float* y);
// Dequantize one Q5_1 block (32 values) to f32, the ggml reference (dequantize_row_q5_1).
void c3_q5_1_block_dequant(const uint8_t* src, float* y);
// Scan every Q5_0 block in the file: the largest |d| seen (and whether every block's m = -16 d is exact in f16).
// Reads the whole Q5_0 tensors from the mapping (16 GB from the disk on a cold page cache).
struct C3Q5Scan {
    uint64_t blocks = 0;
    double max_abs_d = 0;
    uint64_t inexact = 0;   // blocks whose -16*d is not exact in f16 (d above f16's 4096 or d not finite)
};
C3Q5Scan c3_q5_0_scan(const Gguf& g);

}  // namespace fnx
#endif  // FNX_C3
