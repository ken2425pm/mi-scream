# Cascade-3 DFlash2 drafter — port plan (t_04818eee)

Oracle (established 2026-12-30, CPU, llama-m5 `llama-speculative-simple`):
- `--spec-type draft-dflash2 -md Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf`
- loads (`block_size=8, mask_token_id=18, n_extract=5`, target features via device buffer)
- acceptance datapoint: prompt "Write a short paragraph about the ocean.", -n 96, temp 0:
  81 drafted / 73 accepted = 90.1 % (ref/c3_dflash2_oracle_accept.err)
- tap semantics (llama.cpp common/speculative.cpp): `dflash.target_feature_tap` absent -> default
  `layer_input`: the five taps are the residual stream ENTERING blocks 21/28/35/44/50 (before RMSNorm).

## Where the existing code couples to Qwen4 (engine/src/dflash2.{hpp,cu}, #if FNX_Q35)
Nothing can be reused verbatim: dflash2.cu is entangled with Mi-Scream's Qwen4 Engine (mtp_, DW head
split layout, q8s_gemv, embed_token, window graphs, hyper-connection tap k_d2_tap). The Cascade
integration belongs in a new c3 module (engine/src/c3_dflash2.cuh / .cu) reusing the kernels with
Cascade constants; the kernels are mostly generic over rows/cols.

## Constants (Cascade vs Qwen4)
| constant | Qwen4 | Cascade |
|---|---|---|
| N | 2048 | 2688 |
| D2H (Q heads) | 16 | 32 |
| D2Q (=D2H*128) | 2048 == N | 4096 != N (drop the D2Q==N static_assert; audit D2Q uses) |
| D2KVH (KV heads) | 2 | 2 |
| D2QPK = D2H/D2KVH | 8 | 16 |
| D2FF | 6144 | 7168 |
| D2NG = N/16 | 128 | 168 |
| D2DYN = 4*D2NG | 512 | 672 |
| D2L, D2HD, D2K, D2RANK, D2BLK, D2WIN, D2RING | 5,128,16,256,8,2048,2560 | same |
| taps | 20,24,28,32,36 | 21,28,35,44,50 |
| eps / rope base | 1e-5 / 1e7 | 1e-5 / 1e7 |
| conv kernel/group | 2 / 16 | 2 / 16 |
| selector top_k / rank | 16 / 256 | 16 / 256 |

D2QKV = D2Q + 2*D2KVD = 4096 + 512 = 4608 (was 2560). fc = [5*N][N] = [13440][2688].
Weights (all Q8_0 except norms/conv_base): q/k/v/output, ffn gate/up/down, attn/ffn_conv_proj,
effn/attn_norm, q/k_norm [128] f32, conv_base [4N] f32, fc, selector_hidden [256][N],
selector_predecessor/successor [256][131072].

## Kernel drift found in the Qwen4 code (must fix for Cascade; generic rewrite safe for Qwen4)
1. `k_d2_rms`: `float v[N / 256]` and `for k < N/256` — integer division. 2688/256 = 10.5 -> 10
   of 11 chunks. Use `(N + 255)/256` with a masked load (N=2048 stays 8 chunks, same code).
2. `k_d2_attn` tiling: 4 query heads per block, `g = blockIdx.y >> 1; hb = g*D2QPK + (blockIdx.y&1)*4`
   (= 2 blocks per KV head); grid `dim3(D2NP, D2KVH*2)`. For QPK=16: D2QG = D2QPK/4 = 4 blocks per
   KV head; `g = blockIdx.y / D2QG; hb = g*D2QPK + (blockIdx.y % D2QG) * 4`; grid `D2KVH*D2QG`.
   `qs[D2BLK*4][D2HD]` per-block (4 heads) stays; part indexing uses D2H total heads (generic).
3. `k_d2_headrope` grid dim3(D2H, R) — generic with D2H; rope pairs (i, i+64) = full 128 rotary
   (Cascade rope.dimension_count = 128 -> same).
4. `k_d2_tap` / `d2_tap_rows` is hyper-connection specific (Qwen4 only) — drop for Cascade; the tap
   is the layer's residual input row directly.
5. `d2_gemv` family: generic over rows/cols; requires cols % 32 == 0 (2688, 7168, 4096, 256, 672,
   13440? fc cols = N=2688 ✓). cch rounding to 32 ✓.
6. Loader checks in dflash2.cu (d.qkv rows D2QKV, wo [N][D2Q], gu [2*D2FF][N], down [N][D2FF],
   aproj/mproj [D2DYN][N]) become correct once the constants are the Cascade ones.
7. `PLE_LAYER` guard in the taps check is Qwen4-only (n-gram layer); Cascade check = taps ascend in [0, NL).

## Cascade integration (engine/src/c3_engine.cu + c3_serve.cpp)
- VRAM: drafter is 569 MB; "both cards hold the whole drafter" as Qwen4 does. c3 currently holds
  ~12.4 GB/card of weights -> +0.57 GB/card fits in 15.98 GB (verify free at load).
- Taps: in `C3Engine::forward`, at the top of block l where l in {21,28,35,44,50}, the layer input
  is `cd.x` on the device (both the prompt path and the stage-4 device-resident decode path keep it
  there before rmsnorm). Copy the T rows to `d2.taps[k]` (device copy), then `d2_fc` accumulate over
  the 5 taps and `d2_ingest` k/v into the ring at positions pos0..pos0+T-1 (as d2_window_tap does).
- Block pass: at the anchor position P: embedding row of anchor + mask rows (c3_engine::embed is
  host-side Q5_0 rows; write the 8 block rows to a device emb buffer: 1 anchor + 7 mask), run the
  5 layers on the drafter kernels, output norm, head over each card's vocabulary half
  (outW Q8_0 raw rows [65536][84 blocks]; upload once into the D2Mat split layout like `upload()`
  does, or call the c3 head gemv per card; +187 MB/card if split-uploaded), top-16 per row,
  selector walk on the host (identical to the Qwen4 host walk: sel_prev/sel_next rows over
  [131072][256] Q8_0 from the GGUF mapping, gate = selector_hidden . hid).
- Verify: `forward` T = 1 + n_drafts (the chunk path already supports T>1):
  * per-position logits: today `C3Engine::logits` handles one host row; add a T-row path over
    cd.vout per card (c3_dense_gemv already takes T) -> top-k per position;
  * greedy accept prefix; the correcting token is the argmax at the last accepted position;
  * Mamba rollback: `c3_mamba` updates S [32][64][128] and CS in place per layer. Snapshot S/CS
    (23 SSM layers, ~1 MB + small per layer per card, ~24 MB/card) before the verify forward; on
    partial accept restore and re-run forward for the accepted tokens only (T <= 8 chunk; fast).
    KV int8 pool is position-indexed and overwritten by the next write -> no rewind needed if the
    next forward starts at the true accepted position+1 (verify with the exact-position math).
  * c3_serve decode loop: anchor = last accepted token; use the draft block only when MTP enabled
    (`--mtp` flag accepted today and ignored); default off.
- Gates: drafts match the llama.cpp oracle drafts on a fixed prompt; token-identical outputs to
  plain decode on 300-token/4k needle/GSM8K 40 (greedy); acceptance rate on the fixed prompt set
  (target ~ the 90.1 % oracle figure); G7 / standard cells before/after at 125 W.

## Order of work
1. c3 constants + generic kernel fixes (R 1-2) in a new c3_dflash2 unit; compile-only, then a
   loader dry run on the drafter file (shape checks pass).
2. Block pass unit vs the llama.cpp oracle: for a fixed anchor hidden/emb and ring rows, compare
   the 8 draft candidates (top-16 lists and selector walk) with a llama.cpp dump (LLAMA_DFLASH_DEV=0
   host-copy path gives the same; or compare acceptance behaviour end to end).
3. Tap ingestion path at layers 21/28/35/44/50 + prompt/verify integration.
4. Verify + rollback + serve flags; gates; 125 W cells; docs/wiki/card.
