# NOTES — Nemotron Cascade 3 30B-A3B on gfx900

| | |
|---|---|
| **LLM** | **Nemotron-Labs-Cascade-3-30B-A3B** — hybrid Mamba-2 / attention / MoE, Q4_K_M (`nemotron_h_moe`) |
| **GPU** | 2 × AMD Radeon Instinct **MI-25** (Vega10, **gfx900**), 16 GB HBM2 each |
| **Build** | `C3=1 bash build.sh` (host loader check) then `bash engine/tools/build-c3-serve.sh` → `build-gfx900-c3/c3_serve` |
| **Geometry** | `FNX_C3`: `N=2688, NL=52, NEXP=128, TOPK=6, FF=1856, FF_SH=3712`; Mamba-2 `64 heads x 64 x state 128` / 8 groups / conv 4; NoPE GQA `32 Q / 2 KV / 128` |
| **Status** | **merged into `main` 2026-12-31** (merge commit `294955a`, branch `c3/geometry` @ `011ad23`; merged-tree gate `ref/c3_merged_gate.log`, binary `0b023386…`) — oracle, component kernels, load/serve, 4K/16K/32K NIAH gates and the 125 W cells are measured (stage-3+4 binary `6141366…`, code `06ceab2`; DFlash2 drafter in scratch build `build-gfx900-c3-d2` binary `11963e0…`, code `93bce81`; before it stage-2 `7e3057e3…` / `5d0d097`, MoE-v2 `15e5c07e…` / `54bc624`, v3 `b216fb1b…` / `afe14d3`); 16K prompt answer matches the llama.cpp oracle; prompt attention v3 (`t_9d5f19bd`) and MoE v2 decode + grouped grow v2 (`t_71b32e2b` stage 1) landed; gates complete except the 512K NIAH / 512K depth decode cell, deferred by Ken 2026-12-29 (`t_f168ae43`); the 75 W cap was waived by Ken 2026-12-29 (the 500+500 gate is the 125 W run: gsm8k 208/500, mmlu 239/500). C3-11 and C3-12 done; not merged to `main`, not pushed. |
| **Also see** | [NOTES.md](NOTES.md), the plan `queries/mi-scream-cascade3-plan-2026-12-28.md` in the wiki, and the template [NOTES_QWEN4_35B_A3B_GFX900.md](NOTES_QWEN4_35B_A3B_GFX900.md) |

### Greedy decode speed (2026-12-31 evening, t_greedy_fast; receipt ref/card_greedy_fast_receipt.md)

- Baseline `066c03d5` per round (ocean greedy): draft 10-12 ms, verify 73-84 ms, host 0.5-1.3 ms. Verify = embed + T=8 forward
  (~53 ms prof: S 21 / A 7 / E 25) + `logits_multi` via `c3_pgemm16` on the 65536-row output head (~20 ms at T=8) + 4 MB host
  copy/argmax. The decode-identical verify kernels read weight rows once per token (grid.y = T): ~8.6 GB/card dense weights per
  T=8 round.
- Weight-shared verify kernels (bitwise equal per token, bench `c3_dense_bench` checks T=2..8 bitwise yes on every shape):
  `c3_dense_gemv_shared` — Q8_0 uses `k_c3_dense_gemv_t` (RB=4 warps/block, hoisted x pointers, 1.6-1.8x at T=8), Q5_1/Q4_K/
  Q5_K use `k_c3_dense_gemv_s` (RB=8, 4-token tiles, x staged in 17 KB shared, 1.2-1.5x); engine uses it for `tok_snap &&
  2<=T<=8 && n_out>=512`. `c3_gemv_v2_shared` (`k_c3_gemv_v2_t`, SoA layout preserved) covers the shared-expert Q8_0 up/down
  in `c3_moe(..., wsh)`. `logits_multi` T<=8 uses the weight-shared dense kernel instead of `c3_pgemm16`.
- Gate lessons: one-warp-per-block shared kernels were 0.08-0.26x slower (occupancy: 32-thread blocks cap at 16 blocks/CU;
  and per-j x pointer recompute inside the t loop) — use RB warps/block and hoist x pointers outside the j loop. Shared-x
  staging helps Q5_1/Q4_K/Q5_K but hurts Q8_0 at these sizes (dispatch by quant type). 128-row attn k/v stay on the base kernel.
- Fallback probe rule: `severe` = 0 accepted through round 3 (keeps the 1-token ocean prompt: 0/7 r1-2 then 7/7, 85.7 %; `diag`
  and 4k needle fall back at r3); `marginal` = r>=2, accepted>0, accepted/drafted <25 % (p8 2/14 falls back at r2); `low` = <40 %
  from r4. `FNX_C3_SPECDBG=1` prints per-round draft/verify/host ms and m.
- Results (125 W, paired default vs FNX_C3_SPEC=0, tokens identical every pair): ocean 71.5-74.3 plain -> 88.5-95.4 spec (+19-28 %; d3f
  95.4, verify 57-60 ms) vs 79.2 before; p32 (97.8 %) 94.3; gen300g96 (100 %) 97.4-104.9 vs 72.4 plain; p8 fallback r2 65.6 vs 72.3; diag 56.1 vs 72.6;
  4k 10-token answer 21.5-26.8 vs 70.7 plain. GSM8K-40 default 13/40 md5 `ad55849c…` unchanged. Draft_k: k=7 best (ocean 78.9,
  k=6 79.6, k=5 69.4, k=3 70.3). After change per round: draft ~10.3-10.7 ms, verify 57-60 ms (ocean) / ~64 ms (300-token), host ~1.2 ms.
- Next levers: drafter `k_d2_gemv` (head 65536x2688 Q8/card; uncoalesced per-row-thread loads) ~10.4 ms/round; verify S 25 ms
  (ssm dense ~18 + mamba scan T=8 + token snapshots), E 21 ms (routed experts grid.y=T); device argmax for logits_multi;
  cheaper probe rounds for low-acceptance prompts.

## Geometry (measured from the GGUF header: `gguf_facts.out` beside the plan)

- **52 blocks, one sublayer each** (pattern `SESESAESESESAESESESAESESESAESESESAESESESESAESESESESE`):
  23 Mamba-2 (`S`), 6 attention (`A`: blocks **5, 12, 19, 26, 33, 42**), 23 MoE (`E`: blocks 1, 3, 6, 8, 10, 13, 15, 17,
  20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51). Every block has one `attn_norm` RMSNorm first.
- **Mamba-2** (23 blocks): `ssm_in` `N -> 10304` = z(4096) | x(4096) | B(8x128) | C(8x128) | dt(64); conv1d kernel 4
  over `x|B|C` (6144 ch) + bias then SiLU; `dt_sp = softplus(dt + ssm_dt.bias)` **no clamp** (the HF config default
  `mamba_dt_limit = (0, inf)` makes its clamp a no-op; llama.cpp applies none); `A = ssm_a` used directly (already
  `-exp(A_log)`); `S = exp(dt* A) S + (x*dt) outer B`, `y = C.S + D*x`; gate `silu(z) * y`, grouped RMSNorm
  512-wide (8 heads a group, eps 1e-5, gate before norm), `ssm_norm`; `ssm_out` `4096 -> N`.
- **Attention** (6 blocks): **NoPE**, GQA 32 Q / 2 KV / head_dim 128, scale `1/sqrt(128)`, dense causal, no q/k norm,
  no bias. (`rope.dimension_count = 84` in the GGUF is unused; llama.cpp `nemotron-h.cpp` applies no rope.)
  The decode attention is the v2 kernel (`k_c3_attn_decode2`: split-K over the key list, 4 keys in flight a warp,
  32-bit int8 loads, deterministic split merge; `c3_attn2`).
- **MoE** (23 blocks): 128 routed experts, top-6; **ungated relu(x)^2** up `N -> 1856` then down `1856 -> N`;
  router `ffn_gate_inp` F32 `[N, 128]` on the block input, `probs = sigmoid(logits)`, selection on
  `probs + exp_probs_b` (score space), top-6 ties lower expert index first, `weights = probs / max(sum, 6.103515625e-5) * 2.5`;
  shared expert 3712 wide, Q8_0, relu^2, no gate tensor.
- **Vocab / context**: 131,072 (tekken, `gpt2` pre-tokeniser), EOS 11, BOS 1; training context 1,048,576; the engine
  serves `--max-context 32768` by default. No MTP / draft block (and no vision tower): `--mtp` and friends are
  accepted by `c3_serve` and ignored.
- **Quant types (mixed, kept in their own type — no conversion except Q5_0)**: routed `up_exps` **Q5_0** all 23
  blocks; `down_exps` Q8_0 in 11 blocks / Q5_0 in 12; `ssm_in` Q5_0; `ssm_out` Q4_K 12 / Q8_0 11; `attn_q` Q5_0 4 /
  Q8_0 2; `attn_k`, `attn_v` Q8_0; `attn_output` Q5_K; shared expert Q8_0; `token_embd` Q5_0 (host); `output` Q8_0;
  router, norms, conv F32.
- **Q5_0 is handled by an exact load-time Q5_0 -> Q5_1 repack** (`m = -16 d`, same q bits: `d q + m = d (q - 16)`
  exactly in f32), because the engine's kernels read Q5_1, not Q5_0. Verified over all 730,743,552 blocks in the
  file (max |d| 0.0511, 0 inexact) — cost +9.1 % on those tensors, already in the placement number below.
- **Split across two cards (KV-head-per-card)**: Mamba heads `[0,32)` / `[32,64)`; Q heads `[0,16)` / `[16,32)`,
  each card holds the whole KV cache of **its own one KV head** (int8 + f16 scale per 32 values, per position:
  272 B a position a layer, 1632 B a token a card over the 6 layers = 0.797 GiB a card at 512K); routed FF
  `[0,928)` / `[928,1856)`; shared FF `[0,1856)` / `[1856,3712)`; vocab `[0,65536)` / `[65536,131072)`.
  Mamba state 23.0 MiB a card. **All weights resident**: per card 12.084 GiB of weights + KV + state, 3.077 GiB
  headroom against 15.98 GiB (printed by the loader plan).

## What is not done

- **No MTP / draft inside the GGUF** (the file has none); the companion DFlash2 drafter GGUF is auto-discovered beside the model and speculative decode is ON by default for greedy requests (`FNX_C3_SPEC=0` opts out; `FNX_C3_DFLASH2=0|none|off` skips the drafter; taps/ingest only on requests that draft, temp > 0 stays plain). `--mtp`, `--draft-vocab`, `--spec`, `--lookup`,
  `--conversation-cache-mib`, `--batch` are accepted and ignored). **No vision.**
- **Prompt path**: dense projections, router logits and the shared expert are prompt GEMMs; the MoE routed experts
  use a warp-per-row grouped GEMM (device routing tables: histogram -> offsets -> pairs) which is the default for
  prompt chunks (`FNX_C3_GROUPED=0` turns it off); the decode-style dense GEMV is kept (`FNX_C3_PROMPT=0`).
  **Attention**: prompt chunks (T > 1) use the query-tiled kernel v3 (`k_c3_attn_prompt`, TQ=16 rows a block for
  T>=48 else TQ=8; 32-key tile staged in shared as [32][132] f32; lane = key; 2 LDS + 1 FMA a dim; grid =
  ceil(T/TQ) x 16). Decode T=1 keeps the v2 split-K kernel. v3 is x2.1 (n_kv 4096) .. x3.1-3.2 (16384/32768) the
  v2 kernel at T=64 (bench, 26.5 / 72.4 / 146.0 us a token a layer). In-engine at 16k: A 1.08 -> 0.614 ms/token
  (13.8 % -> 8.2 %), last chunk A 111.4 -> 51.6 ms; 16k prompt 130.9 -> 120.8 s (132.3 tok/s), NIAH 32K prompt
  113.6 -> 127.8 tok/s. Still: 16 heads re-dequantize the same K/V tile (16 blocks a head-group) — the next lever
  if more is wanted. **MoE** (t_71b32e2b, 2026-12-30): decode MoE block T=1 449.2 -> 236.7 us in the bench
  (x1.90: gemv_v2 256-thread 8-row blocks with padded [nb][33] shared x, Q5_1 as 3x uint2 / Q8_0 as 17x uint16,
  relu2 folded, parallel router topk 28.5 -> 15.8 us, shared expert on a second stream); bit-identical outputs;
  engine decode E 9.0 -> 6.0 ms/token, decode 15.5 -> 12.3-12.6 ms (greedy step -23 %). Grouped prompt MoE grow
  v2 (256-thread 8-row blocks, vector wsub, relu2 fold) x1.26-1.54 over the old grow; prompt E 4.742 -> 3.651
  ms/token (57 % of prompt). Stage 2 (5d0d097, 2026-12-30): prompt grouped MoE p4 (32 rows x 4 pairs a block,
  shared padded x/w tiles, dequant once, float4 dot; x traffic 4x down) and pgemm16 (16 rows x 16 tokens) for the
  shared expert, router logits and the six dense prompt projections: grouped T=64 9.98 -> 6.51 ms (x2.36 over the
  original grow), 16k prompt 148.4 -> 238.6 tok/s (4.144 ms/token: S 1.025 / A 0.442 / E 2.557 / add 0.120),
  4K needle 16.45 s, 32K 223.1 tok/s, G7 50.53 (sampling-capped). Next levers: prompt E 2.557 (62 %): router
  pgemm / gather / m>4 bucket passes / sum. Stage 3+4 (06ceab2, 2026-12-30): SoA expert rows (chunk-of-32
  blocks: Q5_1 A + uint4 Q, Q8_0 f16 D + 2x uint4 Q; engine loader repacks, decode gemv / p4 / pgemm16 /
  c3_wval_soa read, hw f16 convert; every bench checksum and prompt token unchanged; block call 236.7 -> 223.9 us,
  grouped T=64 6,510 -> 6,139 us) and the device-resident T=1 decode step (pinned staging + cross-device events +
  k_c3_add3; removes the per-layer host sync/upload/add: greedy 67.7 -> 75.4 tok/s, temp 0.8 56.1 -> 62.7, G7
  50.53 -> 61.88, 16k prose prompt 244.7 tok/s, prefill_long 16K 244.5 / 32K 230.2, filler 245.9/267.8/265.2).
  DFlash2 MTP drafter (t_04818eee; **default ON for greedy since 1cfb4ae / binary `066c03d5…`**, drafter auto-discovered, FNX_C3_SPEC=0 opts out; 79.2 vs 74.1 tok/s ocean greedy 85.7 % acceptance, adaptive fallback to plain on low acceptance; receipt `ref/card_spec_default_receipt.md`): Cascade drafter unit (N 2688, 32Q/2KV-128, FF 7168, taps = layer residual at
  21/28/35/44/50), block + selector walk, verify with per-token Mamba snapshots and decode-identical verify
  kernels: token-identical to plain decode on 300-token/4k needle/diag/ocean and GSM8K 40 (md5 4210d5d3
  unchanged); acceptance 85.7 % on the ocean prompt (llama.cpp oracle 90.1 %), 100 % on the 300-token round,
  28.6 % diag, 3.6 % 4k; decode +7 % on prose (ocean 74.5 -> 79.7 tok/s greedy) but slower on low-acceptance
  prompts (adaptive fallback not done); standard 125 W cells on the d2 binary within noise (G7 60.47, 16K
  243.0 / 32K 229.9). Receipt: ref/card_dflash2_receipt.md.
  Next levers: gemv kernels at 60-75 % of the measured streaming ceiling (210-274 vs 360-378 GB/s), cross-card
  hand-off ~35 us/layer (P2P untested), router logits+topk fusion (~20 us/block), moe_sum fold, DFlash2 MTP
  (t_04818eee). A 512K prompt read is still hours (~4.4 h estimated at 125 W; per-token attention at 512K
  depth: 6 layers x 12.4 ms = 74 ms/token from the bench, so a 512K depth decode is affordable, the prompt is not).
  The Mamba-2 scan stays sequential over the chunk (7.0 us a token a layer = ~0.16 ms/token, ~8 % of the S stage;
  a chunked SSD product form is not warranted). The dense prompt GEMMs use a 16-token tile (4 weight reads per
  64-token chunk) — the obvious S-stage win is a 32/64-token tile.
- **Not run (deferred / waived)**: NIAH 512K and the 512K depth decode cell — deferred by Ken (2026-12-29),
  tracked on `t_f168ae43` (a 512K prompt read was estimated ~4.4 h on the v3 kernel); the 500+500 GSM8K+MMLU
  gate at 75 W — the 75 W cap was waived by Ken (2026-12-29) and the gate is the 125 W run (gsm8k 208/500, mmlu
  239/500). Everything else is measured: NIAH 4K/16K/32K, the 125 W `perf.py` cells, the prefill ladder and the
  125 W 500+500 accuracy cells.
- **Sampling**: temperature 0 greedy (argmax) and temperature > 0 plain softmax over the vocab with optional
  top_k; top_p/min_p are not implemented. No chat template in the engine (the harness tokenises and feeds ids).
- **The engine is a two-card build** (`NCARD == 2` assert in `c3_engine.cu`); the split tables admit 2/4/8 cards
  mathematically but only the two-card path is built.

## Gates for this model

Component kernels (card 0 under `gpu-lease`; standalone benches beside the kernel headers):

| kernel | bench | gate |
|---|---|---|
| Mamba-2 (`c3_mamba.cuh`) | `c3_mamba_bench.hip` | fp64 <= 1.5e-7, 64-token chunk carry 0/131072 differ, T=1 26.6 us a call |
| attention (`c3_attn.cuh`) | `c3_attn_bench.hip`, `c3_attn2_bench.hip` | v2 (split-K + 4-key ILP + word loads, in the engine): KV write bit-exact; fp64 <= 2.7e-7 (T=1..16, n_kv 1/31/32/33/300/4096 incl split 8); checksums stable; T=1 1024 65 us / 4096 142 us / 32768 1.11 ms / 524288 12.4 ms a call (x4.4..x11.6 over the C3-6 kernel) |
| prompt attention v3 (`c3_attn.cuh`, t_9d5f19bd) | `c3_attn3_bench.hip` | query-tiled (TQ=16/512 thr T>=48, TQ=8/256 below): T=1..16 pos0=300 2.26e-7..2.39e-7, T=64 2.57e-7, edges 0..7.1e-7, T=2@pos0=31 2.41e-7, stable; T=64 26.5/72.4/146.0 us a token at n_kv 4096/16384/32768 = x2.1/x3.1/x3.2 v2 |
| MoE (`c3_moe.cuh`) | `c3_moe_bench.hip` | router vs llama.cpp layer-1 dump: probs 1.2e-7, top-6 identical in order, weights 1.4e-7; block vs fp64 1.0e-7 |
| dense mixed-quant (`c3_dense.cuh`) | `c3_dense_bench.hip` | Q5_1/Q8_0/Q4_K/Q5_K vs fp64 <= 1.8e-7, column slice ok, checksums stable |
| prompt GEMMs (`c3_prompt.cuh`) | `c3_prompt_bench.hip` | fp64 <= 1.7e-6, vs decode gemv <= 1.7e-6 |
| grouped MoE (`c3_moe_grouped.cuh`) | `c3_moe_grouped_bench.hip` | vs decode-style <= 1.3e-6, routing tables ok (off[NEXP]=6T, ppos a permutation), stable |

Engine gates (`c3_serve`, both cards under `gpu-lease`):

- **Load**: validates every GGUF key/tensor, prints the placement plan, 38.8 s warm HDD load.
- **Oracle logits** (llama.cpp `fb64e15` CPU, F16 KV): 6 positions of the short prompt — median KL over llama's
  top-50 **0.00757** (greedy agreement 5/6; top-64 overlap 57..63/64). NOTE: measured against the oracle's F16 KV
  while the engine serves INT8 KV; the attribution of the residual to the KV dtype is not verified separately.
- **Greedy, three oracle prompts**: "The capital of France is" -> the oracle's 8 tokens; the arithmetic prompt
  -> ` 1161.`; the 4,239-token needle prompt -> ` crimson-heron-4821` (and the same through the prompt GEMM path
  and the grouped MoE path).
- **40-item GSM8K sanity** (decoded with the GGUF vocabulary; misses are mostly the 256-token budget cutting the
  chain): reference streams at the stage-3+4 HEAD (binary `6141366…`, commit `06ceab2`): default fast prompt path
  13/40, md5 `4210d5d3120668e18b68c8b5acde6039`; decode path (`FNX_C3_PROMPT=0`) 15/40, md5
  `b7e3b48c21c861730cf764d7a231f5c4` — both identical to stage 2 (stage 3 SoA reads and the stage-4 device sum are
  bit-identical; bench checksums). Earlier streams: MoE v2 18/40 `c0836fd7…`, pre-v3 15/40 `58e6cd52…` / decode
  19/40 `4c22e847…`. 500+500 refresh on this binary (125 W): default path gsm8k 206/500 md5 `5fae75d5424b…`, mmlu 243/500 md5 `d0bd32ce012b…`; decode path gsm8k 215/500 md5 `d0bee9c2dfea…`, mmlu 241/500 md5 `8240d74cbf2a…` (ref/c3_accuracy_500_s34_default.json / _decode.json) — vs c4b9e74 (default 208/239, decode 212/242).
- **NIAH 4K**: `niah.py --lengths 4096 --depths 50 --max-new 64` -> PASS (`5193-NA`); its default max_new 16 only
  fits the model's preamble, not the code.
- **NIAH 32K**: `niah.py --lengths 32768 --depths 50 --max-new 64` -> PASS (`6690-RK`); with attention v2 prompt
  32,830 tokens read in 289.0 s = 113.6 tok/s, decode 160 ms for 7 tokens at 32K depth.
- **Prompt-path equality**: a 300-token prompt through the prompt path and through repeated decode windows gives
  the same tokens (both the ungrouped and the grouped MoE paths).
- **16K prompt**: a 15,988-token NIAH-prose passphrase prompt gets the same greedy answer as the llama.cpp oracle
  (' crimson-heron-4821</think>\nThe secret passphrase'), prompt read 130.9 s = 122.1 tok/s; NIAH 16K PASS
  ('1159-AB'). Footnote: on a pathological 4x-repeated 4k prompt (16,956 tok) the oracle answers while the engine
  continues the repeated filler (2x repeats answer; 4K/32K NIAH pass) — a marginal greedy boundary, cause not
  isolated (INT8 KV / fp32 order suspected).
- **Prompt attention v3** (t_9d5f19bd; binary `b216fb1b…`; `ref/c3_attn3_gates.log`): 300-token prompt tokens
  identical to the decode path; 4k needle ' crimson-heron-4821' in 30.61 s; 16k prose prompt same answer as the
  llama.cpp oracle in 120.8 s = 132.3 tok/s (was 130.9 s); NIAH 16K PASS ('1159-AB', prompt 131.9 tok/s) and
  NIAH 32K PASS ('6690-RK', prompt 127.8 tok/s, was 113.6); decode T=1 path unchanged (c3_attn2).
- **500+500 accuracy, 125 W** (runner `ref/c3_accuracy.py`: Cascade GGUF vocab via `ref/detok_ids.py`,
  prompts / extract rules / dataset keys from `tests/regression.py`, one engine load):
  default fast prompt path gsm8k **208/500 (41.6 %)** md5 `9bb70197a6476bd69ca836d1e4882d7e` (111,758 tokens),
  mmlu **239/500 (47.8 %)** md5 `e189d3e57490a8d77ddaa7688771ed11` (3,598 tokens), 1,000 requests in 2,764 s;
  decode path (`FNX_C3_PROMPT=0`) gsm8k **212/500 (42.4 %)** md5 `49f7a5de42c3b09d2520adb29e61eb00`,
  mmlu **242/500 (48.4 %)** md5 `b629971a368afec9532729a6de43266e`, 3,002 s. At 500 items the prompt-path
  accumulation-order delta is ~1 pp (gsm8k -4 items, mmlu -3) — the 15/40 vs 19/40 split on the 40-item subset was
  noise. references.json lines 398/500, 408/500 are Qwen4's arm-B — not comparable. Measured at 125 W — Ken
  waived the 75 W cap (2026-12-29).

## Measured (caps quoted; every number traces to a receipt beside the plan, `/media/ken/data/scratch/mi-scream-cascade3/ref/`)

Cap: **125 W per card** (the gpu-lease card cap; no lower cap applied in these runs). Final binary:
`build-gfx900-c3/c3_serve` sha256 `b216fb1b113e79a16faa41a38c13568c109b462927b7a6619a5004189d8f851b`, built from code
`afe14d3` on `c3/geometry` (worktree `/media/ken/data/scratch/mi-scream-c3`, merged into `main` 2026-12-31 in merge
`294955a`): chunk-64 prompt path, grouped-MoE default, prompt attention v3 + decode attention v2 split-K, async two-card.
The later prefill rounds 1–4 and greedy/DFlash2 sections above carry the current cells (16K 529.2 / 32K 482.5 tok/s;
greedy spec ocean 95.4 / gen300g96 104.9 tok/s); merged-tree gate `ref/c3_merged_gate.log`: tokens equal to plain and
branch d3f (ocean, gen300g96; 4k equal to the dsh3 gate stream), GSM8K-40 13/40 md5 `ad55849c…`. Rows below name the earlier binaries
where they were measured on them: `176b1e74…` (code `c4b9e74`, pre-v3) and `99b70511…` (git `442082b`,
pre-grouped-default/attention v2).

| cell | value | receipt |
|---|---|---|
| G7 decode (temp 0.8, seed 1, 128 new, 5 rounds, 3 prompts) | **61.88 tok/s** per-prompt mean on the stage-3+4 binary (medians 60.59 / 62.64 / 62.41; pooled 62.11, n=15); 50.53 on stage 2, 48.92 on MoE v2, 47.41 on v3. G7 is temp 0.8: the host pick_token sampling costs ~3.8 ms/token (`ref/c3_decode_diag.log`), still ~25 % of the ~16 ms step | `c3_perf_125w_s34.out`, `c3_perf_125w_moev3.out`, `c3_decode_diag.log` |
| decode, short context, 8 greedy tokens | 22.4 ms a token = 44.6 tok/s | `c3_9_async.log` |
| decode at 4K depth | 24.9 ms a token = 40.2 tok/s (41.0 with grouped MoE default) | `c3_9_async.log`, `c3_9_default.log` |
| decode at 32K depth (NIAH answer) | **43.8 tok/s** (160 ms / 7 tokens) with attention v2 (13.9 before) | `c3_niah32k_v2.log` |
| prompt read 4K (4,239-token needle) | **7.35 s** = 576.4 tok/s on the r4 binary (`1312f317…`, `e8f31a4`); 7.83 s = 541.6 tok/s on the r3 binary (`48078f3e…`, `2705882`); 8.74 s = 485.3 tok/s on the prefill binary (`a90c9dd`; chunk 256 + p8 MoE + pgemm32); 11.37 s (372.9) round 1; 15.61 s = 271.5 tok/s on the stage-3+4 binary; answer `crimson-heron-4821` | `c3_r2_4k.out`, `c3_pref_4k.out`, `c3_s34_full.log` |
| prompt read 16K (NIAH prose, prefill_long, n=3) | **529.2 tok/s** (528.7-530.4), sclk 1146/1116 MHz on the r4 binary (`1312f317…`); 502.3 (501.3-503.2), sclk 1157/1135 MHz on the r3 binary (`48078f3e…`); 442.2 (441.9-442.4), sclk 1196/1173 MHz on the prefill binary (`a90c9dd`); 344.5 round 1; 244.5 (243.3-245.6), sclk 1142/1114 on the stage-3+4 binary | `c3_prefill_long_r2.out`, `c3_prefill_long_pref.out`, `c3_prefill_long_s34.out` |
| prompt read 32K (NIAH prose, prefill_long, n=3) | **482.5 tok/s** (481.9-482.9), sclk 1150/1111 MHz on the r4 binary (`1312f317…`); 459.4 (458.9-460.8), sclk 1156/1134 MHz on the r3 binary (`48078f3e…`); 399.0 (399.0-400.1), sclk 1201/1178 MHz on the prefill binary (`a90c9dd`); 317.5 round 1; 230.2 (229.6-231.0), sclk 1149/1119 on the stage-3+4 binary | `c3_prefill_long_r2.out`, `c3_prefill_long_pref.out`, `c3_prefill_long_s34.out` |
| filler prefill 100 / 1k / 4k (legacy cell, 3 reps) | **458.7 / 582.1 / 577.8 tok/s** on the r4 binary (`1312f317…`; G7 60.93); 438.2 / 551.2 / 543.0 on the r3 binary (`48078f3e…`; G7 59.65); 394.0 / 496.7 / 492.6 on the prefill binary (`a90c9dd`; G7 62.05); 312.9 / 374.3 / 375.3 round 1; 250.8 / 267.3 / 268.1 on the DFlash2 build; 245.9 / 267.8 / 265.2 on the stage-3+4 binary | `c3_perf_125w_r2.out`, `c3_perf_125w_pref.out`, `c3_perf_125w_d2.out`, `c3_perf_125w_s34.out` |
| 500-item accuracy, 125 W, fast prompt path | gsm8k **208/500 (41.6 %)** md5 `9bb70197…` (111,758 tok); mmlu **239/500 (47.8 %)** md5 `e189d3e5…` (3,598 tok) | `c3_accuracy_500_default.json`, `c3_11_acc500.log` |
| 500-item accuracy, 125 W, decode path (`FNX_C3_PROMPT=0`) | gsm8k **212/500 (42.4 %)** md5 `49f7a5de…`; mmlu **242/500 (48.4 %)** md5 `b629971a…` | `c3_accuracy_500_decode.json` |
| prompt read 300 tokens | 2.185 s | `c3_9_default.log` |
| load from warm page cache | 38.8 s | `c3_serve_smoke.err` |
| grouped MoE vs decode-style (per block) | x1.20 @T=32, x1.40 @T=64, x1.74 @T=128 | `c3_moe_grouped_bench_v2.out` |
| stage table, prompt 64-token chunk (stage-2 HEAD, prompt kernels unchanged in stage 3+4: SoA reads bit-identical) | 16k prompt: per token 4.144 ms — S 1.025 (24.7 %) / A 0.442 (10.7 %) / E 2.557 (61.7 %) / add 0.120; 16k prose prompt 65.3 s = 244.7 tok/s on the stage-3+4 binary | `c3_16k_moev3_prof.err`, `c3_s34_full.log` |
| stage table, prompt 64-token chunk (default build at the MoE-v2 HEAD:
| stage table, prompt 64-token chunk (default build at the MoE-v2 HEAD:
| stage table, prompt 64-token chunk (attention v3, before MoE v2) | 16k prompt: per token 7.524 ms — S 2.044 (27.2 %) / A 0.614 (8.2 %) / E 4.742 (63.0 %) / add 0.125; 16k prose prompt 120.8 s = 132.3 tok/s; A per chunk 24.1 -> 51.6 ms across 16k (was 24.2 -> 111.4) | `c3_16k_a3_prof.err` |
| stage table, prompt 64-token chunk (attention v2, before t_9d5f19bd) | per token: 300 tok 7.24 ms (S 2.07 / A 0.39 / E 4.66 / add 0.12); 4k 7.31 (S 2.03 / A 0.54 / E 4.62); 16k 7.85 (S 2.04 / A 1.08 / E 4.60 / add 1.7 %); 16k prompt 133.0 s = 127.5 tok/s; attention per chunk 24 -> 111 ms across 16k (MoE and Mamba flat) | `c3_prof_{300,4k,16k}.err` |
| decode T=1, greedy | stage-3+4 binary: 13.27 ms/token greedy (849.4 ms/64, 75.35 tok/s; temp 0.8 62.68 tok/s); devres off 14.97 ms (67.66 / 56.07) — the device-resident decode step removed the per-layer host sync/upload/add. Stage table at 300 ctx (devres off prof, unchanged in stage 3): S 5.1 / A 1.5 / E 5.8 / add 0.14 = 12.5 ms — 52 layers x ~70 us was host round-trip, not kernel time | `c3_decode_diag_s34.out`, `c3_decode_diag_s34_off.out`, `c3_prof_s34_off.err` |
| stage table, 64-token chunk (before grouped default) | S 127-134 ms, A 23.6-25.0 ms, E 370-374 ms, host-add 7.2 ms, total 530-539 ms | `c3_p300_async_prof.err` |

**Prefill speed (t_6abfc5e4, 2026-12-31; binary `14d7f48…`, commit `a90c9dd`; receipt `ref/card_prefill_receipt.md`)**: PROMPT_CHUNK 64 -> 256, adaptive P4/8/12/16 grouped-MoE kernel (bitwise == p4; bench T=256 1.38x) and a 32x32-tile prompt GEMM `k_c3_pgemm32` dispatched from `c3_pgemm16` for T>=32 (bitwise == pgemm16; bench T=256 x1.8-3.15: ssm_in 6142->2154 us). 16K prefill 243.0 -> 442.2 tok/s, 32K 229.9 -> 399.0, filler 1k 267.3 -> 496.7, 4k needle 15.61 -> 8.74 s. Stage split at 16k per 256-token chunk (prof-on): S 114 / A 147 / E 328 / add 32-50 ms (was S 264 / A 168 / E 624 / add 31 at 4x64). Prompt outputs bitwise equal round to round; 300-token prompt == decode path; GSM8K 40 md5 re-baselined `4210d5d3` -> `ad55849c` (13/40 both; item 10 only: its 65-token prompt at chunk 64 put token 65 through the T=1 decode path, at chunk 256 through the prompt path; p4/p8 A/B shows the kernel is neutral). NIAH 16K/32K PASS ('1159-AB', '6690-RK'). Switches: FNX_C3_CHUNK (<= PROMPT_CHUNK), FNX_C3_P8_MIN (default 48; 99999 = p4). Next levers: E 52 % again (P-ladder tail, Q5_1 dequant ALU), attention A 23 % at 16k.

**Prefill round 3 (t_5ba5cab2, 2026-12-31; binary `48078f3e…`, code `f6530cb`/`bfd4946`/`2705882`; receipt `ref/card_prefill_r3_receipt.md`)**: software-pipelined grouped MoE (double-buffered shared ws/xs, prefetch, 1 sync/k-step; bitwise == p8; bench T=256 12549->10554 us), attention prompt v4 (2 query rows/warp; bitwise; bench T=256 nkv16k 18.45->12.70 ms), mamba conv parallel over tokens (216->34 us/layer) + pipelined scan staging (1035->775 us/layer). Rejected: pgemm32b (double shared halves occupancy x0.47-0.65), p8c 64-row (x0.94-1.03), scan_w512 (x1.15, not bitwise). 16K prefill 442.2 -> 502.3 tok/s, 32K 399.0 -> 459.4, filler 1k 496.7 -> 551.2, 4k needle 8.74 -> 7.83 s; G7 59.65 (noise). Stage split per 256-tok chunk @16k: S 114 / A 112 / E 289 / add 31 (total 545; was 625). All gates bitwise: 300-token == decode, GSM8K 40 md5 ad55849c, NIAH 16K/32K PASS, spec == plain. Accuracy short check on r3 (`ref/c3_acc50_r3.json`, --items 50, 235 s lease): gsm8k 16/50 (32.0 %, md5 `5f89483c…`), mmlu 23/50 (46.0 %, md5 `09af93d8…`) — within the path/500-cell band; 500+500 stays the record cell (208/239 @c4b9e74). Next: E 53 % (P20/24 tiers, ws bank-conflict swizzle, k-step 64), A v5 (4 rows/warp, not measured yet), S ssm_out Q8_0 pgemm.

**Prefill round 4 (t_7d212393, 2026-12-31; binary `1312f317…`, code `e8f31a4`; receipt `ref/card_prefill_r4_receipt.md`)**: threaded host partial add (7-worker pool; host-add 31 -> 14 ms/chunk), pinned xh buffer in c3_serve + forward uploads directly from it (no per-layer memcpy), fast K-quant c3_w4_rm fill (Q4_K/Q5_K bitwise; ssm_out_q4 1407->1111 us, attn_out 1516->1161 us at T=256). 16K prefill 502.3 -> 529.2 tok/s, 32K 459.4 -> 482.5, filler 1k 551.2 -> 582.1, 4k needle 7.83 -> 7.35 s; G7 60.93 (noise). Rejected: p8e P20 MoE tier (x0.86-0.98), attn v5 4 rows/warp (x0.69-0.85), pgemm32b (still x0.45-0.74). Stage split @16k/256tok: S 112 / A 111 / E 289 / add 14 (total 527). All gates bitwise: 300-token == decode, GSM8K 40 md5 ad55849c, NIAH 16K/32K PASS, spec == plain; 50+50 accuracy gsm8k 16/50, mmlu 23/50.

Not measured / not published: 500+500 GSM8K+MMLU at 75 W (measured at 125 W above; the 75 W cap needs root), any
512K prompt or 512K depth decode (the depth kernel now exists: 12.4 ms a call, 74 ms/token for the 6 layers at
512K, but a 512K prompt read is hours at the measured attention share).

## Traps specific to this model

- **`attn_q` existing does not classify the block** — the S/A/E split comes from the 52-entry table (`c3_is_ssm`,
  `c3_is_attn`), 23/6/23 blocks; `--mtp nextn` is not needed (and must not be required).
- **`A = ssm_a` is already negative** — do not take `-exp` again (the file stores `-exp(A_log)`).
- **dt is not clamped** (see above) — the HF clamp is a no-op and llama.cpp applies none; adding one is a bug.
- **KV-head-per-card**: card c owns Q heads 16c..16c+15 **and** KV head c; every Q head on the card attends that
  one KV head (16 Q a KV head). Its KV cache is int8 + f16 scale per 32 per position; the oracle used F16 KV.
- **The Q5_0 -> Q5_1 repack must stay value-exact** (`m = -16 d`, compare numerically: ±0 sign differences are
  not a failure — 4,180 of the sampled values are ±0).
- **Prompt chunk is 64 tokens** (`C3Engine::PROMPT_CHUNK`); decode windows are 1. If you raise it, resize the
  workspaces **and** the host partial buffers (`hb`) — both were sized for 16 once and produced an out-of-range
  error and then an illegal memory access.
- **Repetitive prompts pit the head against the question** at long context (4x the same passage: the engine
  continues the pattern, the llama.cpp oracle answers; 2x answers, prose prompts answer). Do not read one
  repeated-prompt miss as a long-context fault: NIAH 4K/16K/32K pass.
- **The tiled prompt-GEMM body is slow** (4 rows x 16 tokens in shared, ~350 GFLOP/s, no faster than the decode
  GEMV) — the grouped MoE works only with the warp-per-row body (`k_c3_moe_grow`); do not select the tiled body
  for real work.
- **engine/tools/c3_serve.cpp is the bench-harness peer of `sfnx`** (same line protocol: `READY <max_ctx> stop`,
  `GEN <max_new> [k=v ...] <ids>`, `T <id>`, `DONE <generated> <prompt> <pms> <dms> <finish> 0 0 0`); no chat
  template, no stop strings, EOS 11 from the GGUF.

## Verifying a claim about this model

| claim | check |
|---|---|
| a kernel is unchanged | its standalone bench (above) PASS at T=1..16 |
| the engine still answers | `c3_serve` GEN on the short prompt (oracle 8 tokens) and the 4K needle (` crimson-heron-4821`) |
| a prompt-path change | 300-token prompt tokens identical to the decode path (`FNX_C3_PROMPT=0`) |
| the MoE routing is unchanged | `c3_moe_grouped_bench`: tables ok + agreement <= 1.3e-6 |

## Build and run

```sh
C3=1 bash build.sh                                   # host-only loader check: build-gfx900-c3/c3_load_check
bash engine/tools/build-c3-serve.sh                  # build-gfx900-c3/c3_serve (+ c3_oracle_gate)
build-gfx900-c3/c3_serve --serve --native /media/ken/data/llm/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf \
  --max-context 32768
```

Switches: `FNX_C3_PROMPT=0` decode-style GEMVs for prompt chunks; `FNX_C3_GROUPED=0` ungrouped prompt MoE; `FNX_C3_CHUNK=<n>` <= PROMPT_CHUNK prompt chunk (256); `FNX_C3_P8_MIN=<t>` adaptive grouped kernel threshold (48; 99999 = p4);
`FNX_C3_PROF=1` prints per-block-kind ms (S/A/E/host-add) per forward call on stderr.
