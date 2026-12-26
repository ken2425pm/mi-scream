---
title: Scream on gfx900: adding Qwen4-35B-A3B - plan and gates
created: 2026-12-06
updated: 2026-12-06
type: runbook
tags: [gpu, inference, model, rocm]
sources: []
author: Hestia@per720
confidence: high
---
# Scream on gfx900: adding Qwen4-35B-A3B — plan and gates

Qwen4-35B-A3B is Flash-Next's architecture (`qwen4exp`) at a smaller size, so it runs on the same
all-cards split engine that already works on mi25: 40 layers, 256 experts top-8, `n_embd` 2048,
32 GDN value heads, 16 query heads, and its MTP draft layer is in the GGUF itself (`blk.40`). The
engine support exists upstream and is being merged into our gfx900 port; this page is the plan, the
pre-flight measurements, and the gates that decide when the lane counts as working.

**Scope: Scream only.** No Strata split-engine pull-up (its decode dots, `memlock.hpp` and pool
window retention answer problems Scream has already answered differently), no NVIDIA tensor-core
paths, no RCCL or peer all-to-all, no DFlash2, no six-card lane, no remote push.

**Two cards, NCARD=2** — the only configuration the port has verified at any length
(scream-gfx900-per720).

## Where this stands — 2026-12-06

**The lane works, and the merge plus one revert is a 37 % decode win.** Qwen4-35B-A3B loads on PER720's
two MI-25 through the merged engine, all 10240 experts resident, 32k context, deterministic across
processes, 16 of 16 first tokens matching llama.cpp, and it serves through Strata's own server with the chat
template applied. At the P100's **125 W** per-card cap, with `FNX_ROWS_W=1 WRB=16 FNX_FOLD_ALL=1` and
**`hc.cuh` reverted to the pre-merge kernel**, sampled decode is **79.3 tok/s** and 4k prefill **1,157
tok/s**; with the switches off it is **57.8** decode and **1,161** prefill. Against the P100's 145.2 / 1,681
at the same cap: **0.546× decode** and **0.688× prefill**. Before this session's merge the same protocol
gave 57.7 decode (0.397×), so the lane has moved **+37.4 %** decode.

**The merge (upstream `20e8f0b`, six commits, 2,052 engine lines) is committed and built, and three things
are settled with measurements rather than inference: `FNX_ROWS_W` is worth **+32 %** over the merge's own
off arm with all arms passing the byte-identical logits gate; the merge's own `hc.cuh` costs **10 %** decode
*and* changes one prompt's sums (15 of 16 vectors matched the pre-merge capture, prompt 0 did not, by 1.26
on a scale of 17.1); and **reverting `hc.cuh` alone fixes both** — 16/16 byte-identical and +15.6 % on top
of the switches. Sections "The switch A/B after the merge" and "The hc arm" below carry the numbers.

## State at hand-off — 2026-12-06

- **Branch `gfx900-q35`, tagged `qwen4-79tps-2026-12-06`**, at `c7ccb1b`: `6333b71` merges upstream
  `20e8f0b`; `c7ccb1b` adds `engine/src/dflash2.cu` to `build.sh`'s hand-written source
  list (without it the link fails on `fnx::Dflash2`); `07bf8f9` is the measured arm that reverts `hc.cuh`
  to `e16647b`'s kernel and is the state the keep.
- **Binaries.** Lane engine `mi-scream` sha256 `a26e6e37…` (hc reverted; the switches come from the
  profile, not the binary). Profiling copy `mi-scream-prof` sha256 `9dddfa11…` — the same objects with
  one TU replaced to honour `SFNX_CLEAN_EXIT=1`, which is what makes rocprofv3 write a CSV. Pre-merge
  reference kept as `mi-scream.premerge-e16647b`, sha256 `2e584577…`. These were built and archived under
  the engine's old name `strata-split-2`; the copies are referred to here by the current name.
- **Artifacts are out of scratch** (scratch prunes after 24 h idle): `artifacts-2026-12-06/` under the
  model dir holds the six-arm A/B results and logs, the hc-arm results, the bench/gate/profiling
  scripts, and the 16-vector logit captures for `A0_off`, `PRE_merge`, `POST_rerun`, `POST_second` and
  `HC_REVERT`. The kernel traces stay under `prof-trace/` and `prof-trace2/` in the same directory.
- **Where the time goes now**: hc 30.2 %, Q8_0 dense (`k_q8s*`) 29.7 %, expert rows 11.6 %, ring 6.9 %,
  router 5.1 % — [gfx900-profiling](gfx900-profiling.md) §8 has the table and the caveat that shares are per-binary.
- **Hand-off for the kernel work, newest first** (in the notes store, `files/messages/`):
  `2026-12-07_per720_khc-next-session.md` (the state, the two-tier standard, and the one action left: put
  the split live and re-baseline); `2026-12-06_per720_khc-evening-handoff.md` (the night's measurements,
  p00, the CPU reference); `2026-12-06_per720_scream-qwen4-hc-handoff.md` (the morning's orientation and traps)
  — the state, the harness, the `H_RG` experiment and every trap, written for a fresh session.
- **Next lever:** `k_q8s`. It reports LDS 0 (pure streaming) and the work is integer-dot shaped, but
  gfx900 has no dot instruction — `strata_hip.h` emulates `dp4a` in four multiplies (see
  [gfx900-profiling](gfx900-profiling.md) §8) — and its compile-time tiling choices were measured null
  ([NOTES_Q8S_TUNING.md](NOTES_Q8S_TUNING.md)); the lever is the ~15 µs fixed cost per call.

**Context (Ken, 2026-12-06).** Upstream's Qwen4 profile is **786,432** tokens and ours is **32,768**,
deliberately, to match the Flash-Next matched A/B on this box (per720-scream-vs-strata-ab-2026-12-05:
`--max-context 32768`, int8 KV, spec 4, lookup off). Our 32k is a test configuration, not a limit of the
port; raising it is a profile change.

## Pre-flight, measured 2026-12-06

| fact | reading |
|---|---|
| fork base is P100 `b9e9c66`; tip `8325dd1` is 19 commits ahead | dry-run merge in `~/.hermes/cache/scratch/scream-dry` |
| that merge conflicts in **one** file, `README.md`; every engine file auto-merges, including `model.cpp` and `hc.cuh` (both sides touched, different hunks) | same dry run |
| q35 is a compile-time geometry and a build without it is refused | `Scream-P100/engine/src/model.hpp:30-31`; `engine/CMakeLists.txt:66` |
| q35 sizes: N=2048, NL=40, NEXP=256, TOPK=8, FF=512, NKH=16/NVH=32, NQH=16/NKVH=2 | `model.hpp:44-52` |
| the file on disk has the same shape — `qwen4exp`, 41 blocks (40 + in-file MTP `blk.40`), 256 experts, n_embd 2048, 912 tensors | header parse recorded in per720-strata-qwen4-gfx900-2026-12-05 |
| model: the single GGUF `Qwen4-35B-A3B-UD-Q4_K_XL.gguf` in the model dir, 36,239,364,256 B | `ls` on per720, 2026-12-06 |
| the port's build script defines `FNX_NCARD=2 FNX_ARCH=60 FNX_27B=0` and no `FNX_Q35` | `build.sh` FLAGS |
| it takes its hip_compat shim headers from a Strata checkout (`STRATA=`) and applies `strata-intrinsics-wave64.patch` | same script — headers, not a code pull |
| `fnx_gfx900.h` maps `__match_any_sync` to a 32-lane shuffle loop and says nothing about `__ballot_sync` | `hip-gfx900/shim/fnx_gfx900.h:14-19` |
| ballot call sites on the QSA/topk path: `qsa.cuh:455,610,718,752,779,804`, `topk.cuh:120` | `grep -n __ballot engine/src` |

The last two rows were why Phase 0 ran first: Qwen4 uses the QSA selector, and a truncated ballot
would surface there as a wrong answer rather than a crash. **Measured 2026-12-06: it does not happen in
this fork's builds** — see "Phase 0 results".

## Phase 0 — measure before changing anything

0.1 **Oracle.** Confirm the llama.cpp HIP binary used carries `qwen4exp` (the tree does:
`src/llama-arch.cpp:50` at `0570c9701`; the binary is checked separately, since a built library can
predate its source). Then 16 fixed prompts, one token each, first-token top-50 captured per prompt.
This is the reference for gate 4.

0.2 **Ballot probe.** Compile a 64-lane probe through the port's own shim path (`-DFNX_HIP=1`,
`--offload-arch=gfx900`, `-include $H/shim/fnx_gfx900.h`) comparing `__ballot_sync(0xffffffffu, p)`
and `__match_any_sync` against a shared-memory reference, in 32- and 1024-thread blocks. Wrong ⇒ a
one-line shim fix as its own commit before the q35 work. Right ⇒ nothing changes and the finding is
recorded here.

0.3 **Baseline state.** `power1_cap` per card, the stack prefix and the sonames the binary resolves,
`RLIMIT_MEMLOCK`, and the PLE residency the engine chooses. Every later number is quoted with these.

## Phase 0 results, measured 2026-12-06

| item | result |
|---|---|
| oracle binary | the llama.cpp build's `bin/llama-server` reports `build 12993, commit 0570c9701` — byte-for-byte the tree HEAD — and `libllama.so` carries `qwen4exp` (134 string hits). The older `build-hip` has no `llama-cli`, and `build/bin/llama-cli` alone shows 0 hits because the arch table lives in `libllama.so`. |
| oracle run | 16 prompts, 1 token each, `n_probs` 50, temperature 0, raw `/completion` (no chat template); `-ngl 32 -sm tensor -c 1024 -ot per_layer_token_embd=CPU`, `llama-server` build 12993. Saved per prompt under `~/.hermes/cache/scratch/qwen4-oracle/p00..p15.json`, meta in `_meta.json`. Prefill 0.4–9.9 s per prompt, ~4 s median. Greedy tops are sane (Paris / ` ls` / ` cos` / ` id`). |
| ballot probe, patched arm (the arm the build script makes) | `ballot(0xffffffff)` **0/64 wrong**, `ballot(FULL)` 0/64, `match_any` 0/64, `shfl_xor` 0/64 — at 32, 64, 256 and 1024 threads |
| ballot probe, control arm (same tree, patch not applied) | 32 threads: 0/64. 64/256/1024 threads: **32/64 wrong** — lane 40 gets `0x49249249` (lane 0's half) where the 32-lane half expects `0x92492492`. This is strata-gfx900-bug-inventory B26 reproduced in this tree. `match_any` and `shfl_xor` are 0/64 wrong in both arms. |
| verdict | **No shim change is pending.** `build.sh` applies `strata-intrinsics-wave64.patch` before compiling, so every build of this fork gets the fixed ballot. The probe's job was to find out whether Qwen4 would inherit the B26 shape; it will not. The control arm also shows the fix is load-bearing, not cosmetic — remove the patch and 32 of 64 lanes go wrong at every block size over one warp. |
| baseline | both MI-25 at `power1_cap` 150000000 (150 W); `RLIMIT_MEMLOCK` 171798691840 B (160 GiB) — the 23.6 GiB ceiling recorded on 2026-12-05 is gone after the reboot, so the host-read table can be locked; stack TheRock 10.3 (`/opt/rocm` symlinks to it), clang 24 |
| stack note | `__ballot_sync(unsigned, …)` and `__shfl_xor_sync(unsigned, …)` do **not compile** against HIP's own headers on this stack (static_assert: "The mask must be a 64-bit integer"). The engine compiles only because Strata's `engine/include/strata/hip_compat/intrinsics.hpp` macro-maps those names to its shim (`#define __ballot_sync(mask, predicate) …`, lines 151–155). The fork's `fnx_gfx900.h` then supplies `__match_any_sync`, which Strata's header does not map. |

## Phase 1 — the merge (product only)

Worktree on the data drive; merge `8325dd1`; resolve `README.md` by keeping the port's front page and
appending upstream's Qwen4 section. Commit. No build-script edit in this commit.

## Phase 2 — the q35 build (its own commit)

`build.sh` gains `Q35=${Q35:-0}`, `-DFNX_Q35=$Q35` and a `build-gfx900-q35` build
dir when it is 1. Build **both** geometries: the fnx binary stays as the regression control. Record
size and sha256 of each.

## Phase 3 — model preparation

Use the single GGUF on disk rather than `setup.sh`'s two-shard download (same quantisation the fork
measured). Build the tokenizer folder from that GGUF; write `profile.json` from
`profile/qwen4-35b-q4_k_xl-768k.template.json`. Record the expert-slot count the engine *allocates*,
not its estimate: 20.4 GiB of experts is ~10.2 GiB a card and should all be resident.

## Phase 3 results, measured 2026-12-06

| item | result |
|---|---|
| tokenizer | Strata's `tools/strata_tokenizer.py` **refuses this model**: its GGUF declares `tokenizer.ggml.pre = qwen4` and the tool has no rule for it ("running it with the wrong rule would change what it reads"). Upstream reads `qwen4` as `qwen35` — `docs/QWEN4-35B.md` and `engine-q35/serve_qwen4.py` both say the pinned llama.cpp does not know the name and a newer one maps it to `qwen35`. A **scratch copy** of the tool with that one alias extracted the folder: 248,320 tokens, 247,587 merges, round-trip 16/16. The operator's Strata tree was not edited. |
| the alias is proven, not assumed | 18 of 18 strings encode to **identical token ids** to llama.cpp's own `qwen4` tokenizer (`llama-tokenize`, build 12993 @ `0570c9701`): emoji, combining marks, CJK, C0 control bytes, CRLF, code, URLs, digit runs, trailing whitespace. A wrong pre-tokenizer rule round-trips perfectly and still changes every prompt, so the round-trip check alone would not have caught it; the id comparison is the check that can fail. |
| tokenizer tool needs | `PYTHONPATH=<strata>/terminal/tools` and Strata's `.venv` (`regex`, `gguf_reader`); plain `python3` fails on both |
| profile | written from `profile/qwen4-35b-q4_k_xl-768k.template.json`, `family: qwen4`, `--mtp nextn`, `--draft-vocab engine/data/draft_vocab_sl.bin`, `FNX_EXPERT_PROFILE engine/data/expert-routes-q35.bin`. Two deliberate deviations: `--native` is the **single 36.2 GB file** (`fill_profile.py` insists on the two shard names and refuses to write), and `--max-context 32768` for the first trial instead of 786432. Vision block removed — no projector, no encoder. |
| one env change | `FNX_P100_DMA` 1 → **0**: the template carries the P100 value and 1 is measured to hang on gfx900 (scream-instinct-port §3, "warm-up hangs, then `window: a ring sum timed out`"). The earlier Flash-Next run on these cards used 0. |
| available, not yet used | `FNX_STAGE_COPY` **is** in the merged tree (`engine/src/prefill.cu`) — the kernel-driven expert staging that took prefill 37 s → 8.4 s on gfx900. Tuning after the load gate, not part of it. |
| model dir | the model directory — `tokenizer/`, `profile.json`, `logs/` |

## Issues found on this lane

Kept in one list so none of them is buried in the phase narrative. Each says what happened, the
evidence, and where it stands.

1. **Qwen4's GGUF names a pre-tokenizer Strata does not know.** `tokenizer.ggml.pre = qwen4`;
   `tools/strata_tokenizer.py` refuses it by design ("running it with the wrong rule would change what it
   reads"). Upstream maps it to `qwen35`. **Worked around** with a scratch copy of the tool carrying that
   alias, proven 18/18 against llama.cpp's own tokenizer. Not fixed in the operator's Strata tree.
2. **`profile/fill_profile.py` refuses to write a Qwen4 profile without the two shard filenames.** It
   checks for `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and `-00002-of-00002.gguf`; the file here is a
   single 36.2 GB GGUF. **Worked around** by filling the template directly (same substitutions, three
   documented deviations). Upstream has no single-file path.
3. **The profile's `args` do not include `--serve`.** Strata's server prepends it; a direct engine run that
   uses the profile verbatim dies with `sfnx: sfnx runs as --serve`. **Known**, cost one attempt.
4. **A Hermes worker terminal cannot load this engine.** The load never passes the expert plan because the
   worker cgroup OOM-kills it (`dmesg`: `mi-scream invoked oom-killer ... oom_score_adj=200` — the process
   still carried the old name `strata-split-2` in that log) and
   `amdgpu_amdkfd_restore_userptr_worker` spins on the pages it keeps getting back — 1024 hogged-CPU
   reports. Reproduced with the **fnx binary and Flash-Next**, so it is the harness, not Qwen4.
   **Worked around**: `systemd-run --user --collect --wait -p MemoryMax=140G`. `oom_score_adj` stays 200
   inside the scope; the `MemoryMax` is what saves it.
5. **`FNX_P100_DMA=1` ships in the q35 template and hangs on gfx900** (scream-instinct-port §3).
   **Changed to 0** in this lane's profile; the template still carries the P100 value.
6. **The tokenizer tool needs two things a bare `python3` lacks**: `PYTHONPATH=<strata>/terminal/tools`
   (`gguf_reader`) and Strata's `.venv` (`regex`).
7. **`build.sh` takes `STRATA=` expecting `include/` at the top of the checkout.** Strata's
   0.2.16 layout moved it to `engine/include`, so the value must be `<checkout>/engine`.
8. **The port's build script had no way to build the q35 geometry.** Fixed on branch `gfx900-q35`
   (`Q35=1`, commit `e16647b`); the flag reaches both compilers and picks `build-gfx900-q35/`.
9. **A `systemd-run` unit's `Memory peak` is not the engine's footprint** — the units report `332.0K` for
   runs that hold ~40 GiB. Never quote it; use `/proc/<pid>/status` or the OOM line in `dmesg`.
10. **`FNX_STAGE_COPY` was written up as an open prefill lever before its default was read.** It is the
    tree's default (`"batch 6"`, `prefill.cu:777`) and it only stages experts that are *missing* from
    VRAM — of which Qwen4 has none (`0 of 10240 ... in RAM`). Listing it as pending was my error, not a
    gap in the port. **Closed.**
11. **The prefill measurement itself is noisy on this box.** Two runs of the *same* default at 4,000
    tokens gave 2,629 ms and a 3,382 ms median (2,600 / 3,551 / 3,382 across three requests), and at
    1,000 tokens 836 ms vs 905 ms. Quote a median over several requests, never a single prefill run.
13. **The engine's `major faults N` round line is misleading.** `tools/sfnx.cpp:900-904` divides
    `ru_majflt - flt0` by the request's round count, but `flt0` is a function-local `static` initialised
    once, so the *first* request after a load reports the load's faults as if they were per-round decode
    faults (we saw 62.4 and 27.1 on first requests, 0.0 afterwards, against 456 major faults in the whole
    process). Read it as a delta since the previous request, not as a rate.
14. **The KL gap was the reference's spread, not a defect signature — measured 2026-12-06.** llama.cpp
    against itself with `-ngl 32` and `-ngl 0` differs by a median KL of **0.0433** on the same prompts;
    the engine's 0.0386 (f16 K/V) sits inside that. Recorded as "indistinguishable from a
    reference-configuration change", not as "the engine is correct": the fork's 0.0013 came from a
    reference configured like its own arm, which this box cannot reproduce (33.75 GiB does not fit
    2×16 GB).

## Open items — do not lose these

- **`FNX_STAGE_COPY` — closed, and it was never a lever here.** The switch is in the merged tree
  (`engine/src/prefill.cu:756-788`) and its **default is already `"batch 6"`**, the value the P100 notes
  recommended, so the G7 numbers were taken with it in force. More decisively, it stages *missing* experts
  on the prompt path, and Qwen4-35B-A3B has **none missing**: the load line reads `0 of 10240 routed
  experts (0.0 GiB) in RAM`. The 37 s → 8.4 s win was measured on Flash-Next, where 51.6 GiB of experts
  lived in RAM. So the switch cannot move this model's prefill, and nothing is pending.

## G2 and G3, measured 2026-12-06

**G2 — per-card selftest: PASS on both cards.** `dense product`, `dp4a` and `recurrent step` each PASS
against a scalar reference; `wmma` and `expert tile` SKIPPED, as they must be below `FNX_ARCH=70`.

**G3 — load: PASS.** `sfnx: loaded in 64.6 s, context 32768, MTP K=4, lookup 15, 1 slot(s); 2 cards, sums
between them fp16; K/V pool (int8) 722112 positions free; VRAM free 1550 / 1550 MiB`, then `READY 32768
stop`. Every expert is on the cards (`0 of 10240 routed experts (0.0 GiB) in RAM`), the Q6_K experts are
repacked as half blocks, 142 merged tensors are read as their parts, 163 dense/small tensors convert at
load. Log: `logs/load-g3-scope.log` under the model dir.

**The trap that cost an hour, and it was ours.** Launched from a Hermes background terminal, the load
never passed the expert plan: the GPUs sat at 0 %, two host threads spun, no disk I/O, RSS frozen around
9.6 GiB, and `dmesg` showed `mi-scream invoked oom-killer ... oom_score_adj=200` (old name in that log) plus
`amdgpu_amdkfd_restore_userptr_worker ... hogged CPU for >10000us 1024 times` — the engine was being
OOM-killed inside the worker cgroup and the KFD worker was thrashing the pages it kept getting back. The
same stall then reproduced with the **fnx binary and the Flash-Next model**, a configuration that loaded
on this box on 2026-12-05, which is what proved it was the harness and not the q35 code. Under
`systemd-run --user --collect --wait -p MemoryMax=140G -p Nice=5` it loaded first try. **Rule: never load
an engine from a Hermes worker terminal**; use a transient scope with a real `MemoryMax`, or the
operator's own terminal.

**Two smaller facts.** The profile's `args` do **not** include `--serve` — Strata's server prepends it, so a
direct engine run needs it added. And `oom_score_adj` stays 200 inside a `systemd-run` scope (it is
inherited), so the `MemoryMax` is what saves the run, not the score.

## G4 — the oracle, measured 2026-12-06

| what | reading |
|---|---|
| our own determinism | two runs of the same binary, 16 requests, 1 token each: token streams identical and **logits byte-identical in 16 of 16**. The noise floor is zero, so a stream difference in a later A/B would be real. |
| first token against llama.cpp | **16 of 16 the same token**, in both KV modes |
| KL over llama.cpp's top 50 | int8 K/V: median **0.0423**, mean 0.0831, max 0.268. f16 K/V (`FNX_KV8=0`): median **0.0386**, mean 0.0826, max 0.262 |
| K/V precision is not the explanation | int8 → f16 moves the median by 9 % and nothing else; the load line changes from `K/V pool (int8) 722112 positions` to `(f16) 403584 positions` |
| where the KL sits | largest where llama.cpp's own top-1 probability is low (0.13–0.25 → KL 0.12–0.26) and smallest where it is confident (0.85–0.97 → KL 0.008–0.020) — the same shape the fork reports for its worst prompts |
| the gap is the reference's own spread | llama.cpp **against itself**, same file and prompts, `-ngl 32` versus `-ngl 0`: median KL **0.0433**, mean 0.0664, max 0.183, same first token 16/16. The engine's 0.0386 sits inside that. A metric whose reference moves by 0.043 when its offload plan changes cannot attribute a 0.04 difference to the engine. |
| what this does and does not show | it shows the 0.042 is the scale of first-token disagreement on this workload, not an engine-specific signature, and that 16/16 first tokens match both references. It does **not** prove the engine's arithmetic correct — the fork's 0.0013 was measured against a reference configured like its own arm. The honest statement is: indistinguishable from a reference-configuration change at this sample size. |

Logs: `logs/g4-run1.log` and `g4-run2.log` (int8), `logs/g4-run3-kv16.log` (f16), logits
`logits/run{1,2,3}.<n>`; the llama.cpp reference is the 16-prompt capture described in Phase 0.1.
Requests: `gen16.txt` (the oracle's prompts, tokenised with the checked tokenizer, `GEN 1 temperature=0 <ids>`).

## Serving through Strata's own server, measured 2026-12-06

`run.sh` from the P100 tree wants a v0.2.9-layout checkout, which this box does not have — `serve/` in
the Strata checkout (`$STRATA`) is now just a `__pycache__`. What does work is the current server with a
config, no patches:

```
STRATA=<Strata checkout>   MODEL=<model dir>
systemd-run --user --collect -p MemoryMax=140G --unit=scream-q4-srv \
    -- bash -c "cd $STRATA/terminal && exec $STRATA/.venv/bin/python \
       -m serve.server --engine strata --config $MODEL/profile.json \
       --port 8098 --host 127.0.0.1"
# stop:  systemctl --user stop scream-q4-srv
```

| check | result |
|---|---|
| `GET /health` | `{"status":"ok","max_context":32768,"model":"qwen4-35b-a3b-ud-q4_k_xl","loaded":true,"service":"strata"}` — the engine is resident and the server reports it |
| `POST /v1/chat/completions` | works, with the model's own chat template applied: the reply came back in `reasoning_content` ("The user asks a simple factual question…") and `usage.prompt_tokens` 26 |
| `GET /v1/models` | one model, `max_model_len` 32768, `limit.output` 32760 |
| `POST /v1/completions` | **404 by design** — this server implements `/v1/chat/completions`, `/v1/messages` and `/v1/responses` only (`server.py:6`) |
| `family` in `/health` | `null`: the profile's `"family": "qwen4"` is not picked up by this server version, so the effort-word mapping that `serve_qwen4.py` installs in a v0.2.9 tree is **not** in force. The chat template itself comes from the tokenizer folder and does work. |
| one data fix needed | the server tokenises from the folder, and `tokenizer/tokenizer.json` still said `"pre": "qwen4"`, which the tool refuses. Set to `"qwen35"` (the pattern in that file was already the qwen35 rule, and the ids were proven identical to llama.cpp's `qwen4` on 18/18 strings). Backup: `tokenizer.json.pre-qwen4.bak`. |

## Why Qwen4 decodes at half the P100's rate — what it is *not*

Ken's first observation was ~55 tok/s on long prompts under the then-current 150 W cap, against the P100's
**145.2** (upstream's 5 Dec kernels; the 4 Dec figure was 121.2). On 2026-12-06 he set both cards to the
P100's **125 W** and the baseline was re-measured ("G7 at the P100's cap" below): **57.7 tok/s decode and
1,109 tok/s on a 4k prefill**, against 145.2 / 1,681 — **0.397× and 0.660×**. **Our fork is on `8325dd1`
(4 Dec) and has not been merged past it:** upstream `20e8f0b` is six commits and 2,052 engine lines beyond,
carrying exactly the performance work — `FNX_FOLD_ALL` (#29), the `FNX_ROWS_W` decode kernels, the Q5_K
prompt tiles (#30) and a DFlash 2 drafter (off by default) — plus a new multi-conversation engine
(`engine-q4e/`, out of scope here). So the comparison is against a build we do not yet have, and 0.397×
will move when we do. The comparison that matters is the one on the same cards: **on Flash-Next the MI-25
pair matched the P100** (31.2 vs 32.0 tok/s, 0.98×, per720-scream-vs-strata-ab-2026-12-05), while on
Qwen4 it reaches 0.397× (57.7 vs 145.2). The deficit is Qwen4-specific and decode-specific — at the matched
cap prefill is not at parity, it is at the bandwidth ratio (0.660×).

Five candidates were eliminated by measurement, each exact where it could be:

| candidate | test | result |
|---|---|---|
| PLE table faulting during decode | RSS of the loaded engine is **34 GiB** (the 11.5 GB table is resident, `FNX_PLE_RAM` defaults to 1) and `ru_majflt` over the whole process was **456**, not per round | dead |
| the `major faults` line in the round log | `sfnx.cpp:900-904` divides the faults since a **static** `flt0` by this request's rounds, so the first request carries the load's faults | artefact, see issue 13 |
| K/V precision | int8 vs f16 (`FNX_KV8=0`): median 0.0423 vs 0.0386 KL, rate unchanged | 9 %, not the gap |
| `FNX_ROWS_G1` 4 vs 8 | **logits byte-identical 16/16**, decode 58.9 vs 58.7 tok/s | exact, neutral |
| Q6_K half-block repack vs Q8_0 experts | `FNX_Q6K_Q8=1` (lossy, diagnostic only): decode **58.6** tok/s | neutral — the Q6_KH kernels are not the cost |
| `FNX_STAGE_COPY` | default already `batch 6`, and it stages only missing experts (none here) | moot |

**What the arithmetic of the two cards says.** The two phases are bound by different resources, and the
matched cap shows it. Decode should track HBM bandwidth above all: MI-25 484 GB/s against the P100's 732 is
**0.661×**, decode measures **0.397×** — 60 % of the line, ~96 tok/s — and decode is **power-insensitive**
(58.7 tok/s at 150 W, 57.7 at 125 W: −1.7 % for a 17 % power cut), which is exactly how a bandwidth-bound
phase behaves. Prefill is the opposite and must not be read off the bandwidth ratio: it fell **1,521 → 1,109
(−27 %) for that same cut**, and ran at 1,280–1,310 MHz of a 1,500 MHz maximum, i.e. **clock-bound at the
cap**, not memory-bound. The hardware it is clock-bound on is the faster of the two — 12.29 vs 9.3 TFLOP/s
FP32 and 24.6 vs 18.7 FP16 (neither card has a hardware int8 dot product: `dp4a` is emulated on gfx900 and
absent on GP100), so on GEMM MI-25's
nominal advantage is at least the 1.32× — and at the 150 W cap this box measured **1,521 tok/s = 0.90×** the
P100's 1,681 on one reading. Its landing on the bandwidth ratio at 125 W is the clock limit crossing the
memory line, not a wall: prompt work is still there to win, but it is kernel shape and clocks, not
bandwidth. The decode residual (~1.66×, the part a switch cannot reach) needs a profile of the verify
kernels (attention, GDN, hyper-connections, expert GEMM tiling) on wave64 with 64 KB of LDS — and
`rocprofv3` is recorded as deadlocking this engine's prompt path (scream-instinct-port §3), so a
decode-only trace is the thing to try first.

## G5 and G6 — determinism across fresh processes, measured 2026-12-06

One prompt (`The capital of France is`), 32 tokens, ten fresh processes — five greedy, five sampled
(`temperature=0.8 seed=1`), one load each:

| arm | arms | streams | verdict |
|---|---|---|---|
| greedy | 5 | **all five identical**, 32 tokens each | PASS |
| sampled, seed 1 | 5 | **all five identical**, 32 tokens each | PASS |

This is the test the per720-strata-rocm103-2026-11-28 lane failed (4 distinct sequences in 5 fresh
processes at `temperature=0.8`); on this lane the same shape is exactly reproducible. Together with G4's
byte-identical logits, the lane has no measurable run-to-run noise at 32 tokens.

## One load, many requests: `sfnx-http.py`

Reloading costs ~70 s plus the request, so the gates were paying it per arm. `sfnx-http.py` (in
the model dir) holds **one** loaded engine and answers HTTP:

```
systemd-run --user --collect -p MemoryMax=140G --unit=scream-q4-http \
    -- $STRATA/.venv/bin/python $MODEL/sfnx-http.py
# stop it with:  systemctl --user stop scream-q4-http

curl -s localhost:8097/health
curl -s localhost:8097/tokenize  -d '{"text":"The capital of France is"}'
curl -s localhost:8097/gen       -d '{"ids":[760,6511,314,9338,369],"max_new":8,"temperature":0}'
curl -s localhost:8097/completion -d '{"prompt":"The capital of France is","max_tokens":16}'
```

It speaks the engine's own line protocol (`GEN <max_new> [k=v …] <ids>` → `PP`/`RESUME`/`T`/`DONE`),
serialises requests behind one lock, and logs the engine's stderr to `logs/sfnx-http-engine.log`.
Sixteen completions of 16 tokens ran in **6.2 s total** (0.39 s each including HTTP) against the ~3.5 min
each a fresh process costs. Decode through it: min 35.2, median 54.7, max 86.7 tok/s, drafts accepted
115 of 180 (64 %). Those are 16-token generations, so they are draft-dominated and n=1 per prompt —
observations for sizing, not G7's numbers.

## G7 — the numbers, measured 2026-12-06, at the then-current 150 W cap

One load, one process, requests interleaved inside it. Box state recorded at the time: both cards
`power1_cap` 150000000 (150 W), 15.4 GiB of VRAM in use on each, K/V int8, context 32768,
`FNX_STAGE_COPY` off, `FNX_P100_DMA=0`.

**Decode, sampled text (the honest figure).** Three prompts, `temperature=0.8 seed=1`, 128 new tokens,
five rounds interleaved = 15 requests:

| prompt | median tok/s | range | drafts accepted | prefill |
|---|---:|---|---:|---:|
| "Write a short paragraph about the ocean." | 58.8 | 58.6–58.9 | 315/440 (72 %) | 55 ms |
| "Explain how a phase-locked loop works." | 59.3 | 55.6–59.7 | 350/550 (64 %) | 72 ms |
| "Describe a spinning rust hard drive." | 54.4 | 53.3–54.5 | 280/426 (66 %) | 57 ms |

All 15: **median 58.7 tok/s**, min 53.3, max 59.7.

**Decode, greedy continuation (a best case, and it says so).** One short prompt, `temperature=0`,
generation length varied, five interleaved requests each:

| new tokens | median tok/s | range | drafts accepted |
|---|---:|---|---:|
| 32 | 102.9 | 102.6–102.9 | 125/135 (93 %) |
| 128 | 124.6 | 124.1–124.9 | 545/555 (98 %) |
| 512 | 131.6 | 130.9–131.9 | 2225/2235 (100 %) |

The greedy arm loops ("The capital of France is Paris." repeated), so the MTP drafts are trivially
accepted and the rate is the ceiling, not a writing rate. The sampled arm above is the figure to quote.
That loop is a property of *this* build: after the merge the same request writes a normal paragraph and
greedy falls to ~73 tok/s — see "The switch A/B after the merge", where the figure is withdrawn.

**Prefill**, one request per length, no reuse:

| prompt tokens | prefill | rate |
|---:|---:|---:|
| 100 | 750 ms | 133 tok/s |
| 1,000 | 836 ms | 1,197 tok/s |
| 4,000 | 2,629 ms | 1,521 tok/s |

The 100-token row is dominated by fixed per-request cost; 1k and 4k are the informative ones. The
fork's 4 Dec P100 figures (121.2 writing, 1,594 on a 36k read) come from a different test set — twelve fresh
answers and a 36,406-token read — so they are context, not a like-for-like comparison. The matched
comparison is the next section's: 145.2 / 1,681 on the 5 Dec kernels at the same 125 W cap.

## G7 at the P100's cap — 125 W, measured 2026-12-06

Ken set both cards to the P100's **125 W** per card on 2026-12-06 so the two engines are compared at the same
cap. The setting is `rocm-smi --setpoweroverdrive 125` and it is **not persistent** — nothing on this box
reapplies it, so a reboot returns both cards to their 260 W default and `power1_cap` must be read back at the
start of any run and quoted with the numbers. Reading at run start: `power1_cap` **125000000** on both cards,
hardware default and maximum **260000000**.

Cap and draw are different numbers, so both are recorded here. Sampled at 10 Hz through every request:
decode drew a mean of **123.7 W (GPU0) / 123.3 W (GPU1)** with peaks of 136 / 135 W at ~1,400 MHz `sclk`;
the 4k prefill drew **129.3 / 127.9 W** with peaks of 152 / 149 W — the cap permits short excursions above
it. Edge temperatures were 61–63 °C throughout.

Same binary as G7 (`mi-scream`, sha256 `2e584577…`), q35 geometry, K/V int8, context 32768, spec 4,
lookup 15; one load and every request interleaved inside it over HTTP (`sfnx-http.py`).

**Decode, sampled text.** Three prompts, `temperature=0.8 seed=1`, 128 new tokens, five rounds interleaved
= 15 requests:

| prompt | median tok/s | range | drafts accepted |
|---|---:|---|---:|
| "Write a short paragraph about the ocean." | 57.9 | 57.7–58.2 | 315/440 (72 %) |
| "Explain how a phase-locked loop works." | 58.2 | 55.4–58.8 | 350/550 (64 %) |
| "Describe a spinning rust hard drive." | 53.5 | 53.5–53.7 | 280/425 (66 %) |

All 15: **median 57.7 tok/s**, min 53.5, max 58.8. Greedy continuation, 128 new tokens, five requests:
**126.4 tok/s** (109/111 drafts) — the looping best case, as in G7.

**Prefill**, three requests per length, medians:

| prompt tokens | prefill | rate |
|---:|---:|---:|
| 100 | 757 ms | 132 tok/s |
| 1,000 | 961 ms | 1,041 tok/s |
| 4,000 | 3,620 ms | 1,105 tok/s |

Five 4k requests ran in all — 1,054, 1,105, 1,109, 1,111 and one **1,437** — so quote **1,105–1,111** and
treat the fast reading as unexplained; this page already notes that single 4k prefill runs here have read
2,629 ms and a 3,382 ms median at one configuration. The median over all five is 1,109 tok/s.

**At matched 125 W, against the P100's 145.2 / 1,681:** decode **0.397×**, prefill **0.660×**. The HBM ratio
is 484/732 = **0.661**.

What that changes. The 150 W numbers (58.7 decode, 1,521 prefill) are not the like-for-like comparison, and
the "prefill at parity" this page argued earlier was an artifact of running 25 % more power than the P100. At
the matched cap the two phases have to be read differently: prefill's landing on the bandwidth ratio is the
clock limit crossing the memory line near 125 W (see "What the arithmetic of the two cards says"), while
decode's 0.60-of-the-line figure survives the cap — it is power-insensitive — and is the one to chase.

Reproduce: the harness is `~/.hermes/cache/scratch/qwen4-125w/bench125.py` — the G7 protocol plus a 10 Hz
sampler over each card's `power1_input`, `pp_dpm_sclk` and `temp1_input` (`power_probe.py` beside it
re-read the decode and 4k arms with watts attached). Scratch prunes after 24 h idle, and the protocol is
short enough to keep here: three prompts, `temperature=0.8 seed=1`, 128 new tokens, five interleaved rounds;
prefills of 100, 1,000 and 4,000 tokens sliced from one repeated paragraph; watts from
`/sys/class/drm/card{1,2}/device/hwmon/hwmon{1,2}/power1_input` (microwatts).

## The switch A/B after the merge, measured 2026-12-06

The merge is committed (`6333b71`) and built (`a2353685…`). Six arms, one load each through `sfnx-http.py`
under `systemd-run -p MemoryMax=140G`, the G7 decode protocol (three prompts, `temperature=0.8 seed=1`, 128
new tokens, five interleaved rounds = 15 requests), package power sampled at 10 Hz. Cap 125 W on both cards
throughout; every arm drew 123.7–124.4 W mean on card 0.

| arm | decode median tok/s | range | greedy | 4k prefill |
|---|---:|---|---:|---:|
| merge, switches off | 51.8 | 48.3–53.3 | 54.3 | 1,160 |
| `FNX_ROWS_W=1 WRB=16` | 68.1 | 63.1–70.5 | 72.7 | 1,158 |
| `FNX_ROWS_W=1 WRB=8` | 68.2 | 63.1–71.1 | 72.5 | 1,153 |
| `FNX_ROWS_W=1 WRB=4` | 66.8 | 61.4–68.4 | 71.4 | 1,158 |
| `FNX_FOLD_ALL=1` alone | 51.9 | 48.2–53.0 | 54.5 | 1,159 |
| both, `WRB=16` | **68.6** | 63.5–70.4 | 73.0 | 1,161 |
| pre-merge binary, same protocol | 57.7 | 53.5–58.8 | 126.4 † | 1,109 |

**Gate: all six arms are byte-identical to the off arm on 16/16 first-token logit vectors**
(`FNX_DUMP_FIRST_LOGITS` over `gen16.txt`), so the kernels are numerically exact on this port, not merely
close.

What the matrix says. `FNX_ROWS_W` is the entire win — **+31.5 %** over the merge's own off arm — and `WRB`
8 and 16 are a tie inside their ranges, so the default 16 is the right setting; `WRB=4` is 2 % behind.
`FNX_FOLD_ALL` adds 0.7 % on top (51.9 alone, 68.6 with the rows kernel) and moves nothing by itself: the
launch it removes is not on the decode path unless the row kernels are in play. Prefill is flat across all
six arms (1,153–1,161), as it must be for decode-window kernels. Net over the pre-merge engine at the same
cap: **68.6 vs 57.7, +18.9 %**.

### Two defects the A/B surfaced

1. **The merge costs 10 % decode before any switch is set** — 51.8 against the pre-merge binary's 57.7 in the
   same protocol, same cap. This is inside the six commits and is not attributable to `FNX_ROWS_W`,
   `FNX_FOLD_ALL` or `WRB` (those are all off in that arm). It is the same merge that makes prompt 0 diverge.
2. **The hc kernel is not bit-exact on this port.** Against the pre-merge capture in `logits/run1.*`, **15 of
   16 first-token vectors are byte-identical and prompt 0 differs materially**: max |Δ| **1.26** on a scale
   of 17.1 (7 %), same argmax (11751). Prompt 0 is the first request of a fresh process. Candidate causes are
   a first-request state difference in the old capture, or a genuine sum change in `hc.cuh` — **not
   established**. The decisive test is one dump of the same 16 vectors from the preserved pre-merge binary
   (the build dir's `mi-scream.premerge-e16647b`, sha `2e584577…`): whichever
   value it reproduces names the culprit.

† **The 126.4 greedy figure is not comparable across builds, and the merged build's version was a symptom.**
In every build with the *pre-merge* hc kernel the greedy arm loops ("The capital of France is Paris." repeated),
so the MTP drafts are trivially accepted (98 %) and the rate is a ceiling, not a writing rate: 126.4 before the
merge, 126.9 with hc reverted, 168.9 with hc reverted and the switches on. With the *merged* hc kernel the same
request instead wrote a normal paragraph at 54.3, accepting 71 % of drafts. That "improvement" was not one: it
was the same hc defect that moved prompt 0's logits, changing which tokens the model picked. Reverting hc.cuh
brings the loop back (see "The hc arm"), which is the pre-merge behaviour and the reference. Quote sampled
decode; treat greedy as a per-build ceiling only.

### The hc arm — both defects were one kernel (measured 2026-12-06)

The two defects above shared a suspect: `hc.cuh`'s diff is body-only inside `k_hc` with an unchanged
signature, the kernel is **43 % of decode dispatch time** in the kernel trace (see
[gfx900-profiling](gfx900-profiling.md)), and it runs in both the prompt path (where prompt 0 diverged) and decode (where the
10 % went). So the arm `07bf8f9` reverts *only* that file to `e16647b`'s kernel and rebuilds (`a26e6e37…`).

| arm | hc | switches | decode median | greedy | 4k prefill |
|---|---|---|---:|---:|---:|
| pre-merge binary | old | off | 57.7 | 126.4 | 1,109 |
| merge | new | off | 51.8 | 54.3 | 1,160 |
| merge | new | `ROWS_W`+`FOLD_ALL` | 68.6 | 73.0 | 1,161 |
| merge, hc reverted | old | off | **57.8** | 126.9 | 1,161 |
| merge, hc reverted | old | `ROWS_W`+`FOLD_ALL` | **79.3** | 168.9 | 1,157 |

Reverting `hc.cuh` closes both defects at once:

1. **The logits gate: 16/16 byte-identical with the pre-merge capture**, prompt 0 included (`4f1a5f11…`).
   The merged kernel's value is deterministic but wrong — two runs of the merged binary reproduce it
   (`8e769567…`), and it does not depend on request order (feeding a throwaway prompt first left it
   unchanged), so it is a changed convolution, not stale first-window state.
2. **The 10 % decode cost is entirely hc**: the off arm returns to 57.8 against the pre-merge 57.7, and the
   switch-on arm gains a further **+15.6 %** (68.6 → 79.3).

**So the merge's "faster hc" — a P100 win — is a regression on gfx900 in both senses**, and it stayed the
largest single item left: `k_hc` was 43 % of decode dispatch time in the first trace and **30.2 %** in the
decode window of the later one (41 rounds), which is the figure to quote. Re-writing it for 64-lane waves
was the next lever; it turned out to be a *partition* change rather than a rewrite, and it is measured in
"k_hc re-partitioned" below. The merged kernel remains upstream's to fix.

### k_hc re-partitioned for 64 CUs (kernel measured 2026-12-06; engine gate pending)

The hand-off's next step holds. `H_RG` 2 → 4 with `H_TPRU` 16 → 8, so the block is **320 threads** instead of
544, takes `k_hc` from **117.9 to 61.9 µs at T=3** in the harness, with every checksum at T=1..16
byte-identical to the pre-change kernel. What the smaller block actually bought is the register cap: at 544
threads `__launch_bounds__(544, 1)` held the kernel at 84 VGPRs and it spilled 116 B a lane to scratch; at
320 the cap is 128 and it spills nothing. Two blocks a CU are not available at this footprint — a grid of 96
faults in the barrier — so the 112 blocks of work run on a grid of 64. Commits `696aa1a` and `4158f5e`; the
second is the wide-window `q8_1` path the smaller block exposed (`if (warp < T)` had assumed 17 warps of 32
lanes and would have left tokens 10..15 stale). Engine binary `d186bfc9…`, previous lane binary archived as
`mi-scream.pre-hcrg4-696aa1a` (`a26e6e37…`).

**The 16-vector gate was run and it fails: 0/16 identical.** 15/16 first tokens keep their argmax and one
moves; the logits differ by up to 2.26 against a median magnitude of 1.5. The control is sound — the previous
binary (`a26e6e37…`, kept as `mi-scream.pre-hcrg4-696aa1a`) reproduces `HC_REVERT` 16/16 today — so the
run is comparable and the difference is the kernel, not the protocol.

The cause is measured and it is one reduction. `ssp` — the square sums every `rs` comes from — is summed
over the block's warps, 17 terms at 544 threads and 10 at 320, and the compiler groups 17 differently from
10, so `ssp` moves by **1 ULP** in 2 of 84 entries. Through the MoE router (top-8 of 256, a discrete choice)
that is enough to move a token. Padding the reduction back to 17 terms does not restore the bits, so **no
change of block size can pass this gate**: it is tied to the pre-merge binary's codegen. That is a rule
collision to settle rather than a defect to fix, and it is with Ken (2026-12-06): either the reference is
re-taken on the new build and the gate becomes "new capture + the llama.cpp oracle", or the lane keeps the
pre-split kernel and its 79.3 tok/s.

**Against the oracle, the two builds cannot be told apart — but that is weaker than it looked, and the
metric itself needed correcting.** G4's number, recomputed offline from the captured logits, reproduces the
published old-build row to four decimals (0.0423 / 0.0831 / 0.268), so the arithmetic is G4's. What a peer
review then showed is that the number is **not a KL between the two distributions**: *q* is the engine's
full-vocabulary softmax restricted to llama's top-50 and never renormalised, so the quantity equals
KL(shape over the 50) − ln Z₅₀, where Z₅₀ — the mass the engine puts inside llama's top 50 — measures
0.775–0.994 on this workload. The tail term is ~67 % of the median, so the published figure mostly measures
tail mass, not agreement of shape. Under the shape-only comparison (both sides renormalised over the 50) the
ordering **reverses**: old 0.0067, split 0.0088. With n=16 a paired bootstrap puts the difference at zero
either way (median delta +0.0003, 95 % CI [−0.0030, +0.0032], 8/16 wins), and the flip rate's 1/16 carries a
Wilson interval of 1.1–28 %. The correct statement is **"cannot tell at this sample size"**, not
"indistinguishable", and the earlier claim here that "the median improves" is withdrawn.

Two further corrections from the same review. `ssp` differs in **11 of 84 entries, not 2** — the earlier
count read the first 28 and called it the whole set. The cause is now **localised to the reduction's own
codegen**: an `HC_DBG_RED` dump (commit `eedc480`) shows `r[]` per thread and `red[]` per warp are
**bit-identical** between the two kernels (0 of 24,192 and 0 of 840), while the reference build's own `ssp`
moves when *its* codegen moves — adding one debug branch changes 7 of 84 entries at the same state with the
same inputs. And the serial form both instrumented builds take does not reproduce the uninstrumented old
value, so no source-level pin makes the row split byte-identical to the reference. See [gfx900-profiling](gfx900-profiling.md) §9
for the table. And prompt 0 of the split capture is byte-identical
to the *merged* kernel's p00 rather than the reverted one's, which cannot be a coincidence of arithmetic —
so that vector is not usable evidence until it is re-captured, and the set is 15 vectors, not 16.

**Re-captured on a fresh build, and the numbers are in.** The engine was rebuilt with the bounds fix
(`8200820e…`) and gated twice: the two captures are **16/16 identical to each other** (deterministic) and
**0/16** against `HC_REVERT`. Decode at the same 125 W cap, same `FNX_ROWS_W=1 FNX_ROWS_WRB=16
FNX_FOLD_ALL=1`, same protocol (3 prompts, 128 new tokens, 5 interleaved rounds, median of 15):
**79.3 → 92.4 tok/s, +16.5 %**; 4k prefill 1,157 → 1,162 (flat, as expected — the change is decode-side).

> **This bullet is about `8200820e` only (re-measured 2026-12-10).** Under the same protocol and the same 125 W
> cap that build reads **90.83 tok/s** (min 86.93, max 99.35), so the figure reproduces. The **shipped** branch
> is not that build: `row-split-nospill` carries the exact-sum `ssp`, measures **79.65 tok/s** on the same
> conditions, and its whole delta from `main` in engine code is one file (`engine/src/hc.cuh`). The exact `ssp`
> makes the float-`ssp` build 14.0 % faster end to end — i.e. it costs 12.3 % of decode — and at the kernel it is
> worth more than the re-partition: `hc_bench` at T=3 reads **61.8 µs** for the float-`ssp` row split, **111.0**
> for pre-merge+nospill and **127.6** for the shipped kernel. The +16.5 % above is a float-`ssp` result and must
> not be quoted for the shipped kernel. Receipts: `eval/g7-hcups.log`, `eval/g7-rsnsp.log` on PER720.
Greedy reads 168.9 → 103.3 and is **not** comparable across builds (the pre-merge hc kernel loops and its
drafts are trivially accepted; it is a ceiling, not a rate).

**The p00 anomaly is explained, and it is the same mechanism.** p00 is "The capital of France is" — five
tokens, so T=5 — and `k_hc<T>` is a separate instantiation per window width, so the compiler chooses the ssp
reduction's form *per T*. Measured on the harness (ssp hash per instantiation):

| T | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|
| pre / merged / new | all same | m=n≠p | m=n≠p | m=n≠p | m=n≠p | m=p≠n | m=p≠n | m=p≠n |

For T=2..5 the merged and row-split kernels compile the sum *identically*, and differently from the pre-split
one; for T≥6 the merged kernel falls back in line with pre-split and the row split is the outlier. That is
exactly why p00 — the only prompt with a five-token window — matches the merged kernel byte for byte
(`8e769567`, max |Δ| 0 across 248,320 floats, reproduced twice on a fresh binary and once with p00 alone in
its own process) while the other fifteen, 7 to 17 tokens, do not. Not a stale dump, not a mystery: the
per-instantiation codegen of one reduction, visible in the one prompt whose width lands in the range where
two different kernels happen to agree.

**The cause of the bit difference is now localised** (see [gfx900-profiling](gfx900-profiling.md) §9): `r[]` and `red[]` are
bit-identical between the kernels and the reference build's own `ssp` moves when *its* codegen moves, so it
is a compiler choice inside the reduction. A float64 CPU reference for `k_hc` (§10) certifies both kernels
compute the right function. What it cannot do is arbitrate between two variants that differ at the float32
rounding level — and, measured, **the merged kernel's defect is in exactly that class** (`mixed` 2.384e-07,
`inject` 5.8e-11, `R` zero, `ssp` 10 of 112 entries at T=4, against the row split's 2.448e-07 and one ULP).
So the rule as written distinguishes the two changes by *which bits* moved, not by magnitude, and the choice
between them is a policy question rather than a numerical one: the merge was reverted for an unexplained
arithmetic change that cost 10 % decode; this is an explained one that gains 16.5 % in the kernel — and, on the
exact-sum `ssp` that actually ships, **0 % end to end** (79.65 against 79.3; see the re-measurement note above).

**The standard is two tiers (decided 2026-12-06).** The regressand — a previous build — is not a quality
standard, and the measurements show why: that build's own `ssp` moves when *its* codegen moves, so "same bits
as the previous build" compares against an arbitrary compiled artefact, and the merged kernel *was* a
previous build that was itself wrong. A quality standard has to be fixed and independent of any build. So:

1. **Quality standard — the gold.** For `k_hc`, `ref_hc.py` at every window width with its derived bounds
   ([gfx900-profiling](gfx900-profiling.md) §10). A change ships when it agrees with the gold; a disagreement is a defect and is
   investigated as one. It does not move when a build moves, and it depends on no previous iteration.
2. **Regression tripwire — the previous accepted build.** Cheap, exact, catches unintended drift; when it
   fires its job is to demand a *cause*, not to be the verdict.

Under that the row split ships: the gold certifies the function, the tripwire's firing is explained, and the
engine is 16.5 % faster. *(2026-12-10: the gold-and-tripwire reasoning stands and the row split still ships on
it, but not for throughput — with the exact-sum `ssp` the engine measures 79.65 against 79.3, so it ships for
determinism and for a reduction that does not depend on block size. See the re-measurement note above.)* What
the record must then carry is that the lane's throughput numbers sit on a
slightly different trajectory — measured, same 10 prompts, greedy: first tokens **10/10** identical between
the two builds and 15/16 on the gate set, with continuations diverging on 6 of 10. **A model-level gold is
still missing**: llama.cpp's top-50 is independent but its own median KL against itself (0.0433) is larger
than the effects in question, and only a double-precision CPU model would remove the dependence on another
engine.

The oracle capture is copied out of scratch to `artifacts-2026-12-06/oracle/` because scratch prunes. The
lane path holds the **gated** binary (rebuilt from `c7ccb1b`'s `hc.cuh` after a peer review's build
overwrote the archived copy); the split build is beside it as `mi-scream.hcups-8200820e` (`8200820e…`),
one `cp` from being live.



## The merge's decode switches, read in the code (2026-12-06)

Both switches exist to recover decode, not prefill, which is where the matched-cap numbers put the gap.

**`FNX_ROWS_W`** (contributed; requires `FNX_ROWS_G1=4`, which this profile already sets) rewrites the
decode-window expert-row kernels — gate|up and down — so a warp owns one row: lane *l* loads 32 bytes of
block *l*/4 plus that block's head, instead of the G=4 launch's two whole groups 288 bytes apart. The sums
are the G=4 / G=1 launches' bit for bit (same half2 chain, same order), which is why the byte-identical
logits gate can hold it. `FNX_ROWS_WRB` sets rows per block at 4, 8 or 16 (default 16). Upstream at 125 W:
fresh writing 122.2 → 145.2 tok/s, code edits 229.8 / 241.3 → 272.0 / 284.5, the answer after a 36k read
115.8 → 137.4. **Those arms both contain the hc kernel of the same patch set** (commit `8a17783`), and that
hc change ships unconditionally in this merge — so the post-merge switch-off arm is *not* this page's 57.7
baseline, and attributing the whole delta to the switch would be wrong.

**`FNX_FOLD_ALL`** applies `FNX_FOLD` bit 2 to windows that miss no expert: the per-layer f32→f16
conversion launch folds into the router's blocks, one launch a layer less. That is this model's case
exactly — `0 of 10240 routed experts in RAM`. Measured 120.0 → 121.3 tok/s at 150 W (`docs/SWITCHES.md`),
about 1.1 %: worth taking, not the 0.40× fix.

## Packing — the repack on this box is Pascal's (2026-12-06)

The loader does repack, on every start: `gguf: 24 Q6_K expert tensors repacked as half blocks (the same
values)` — the down experts of layers 16–39, each 210-byte group of 128 rows split into two 106-byte halves
(`T_Q6_KH`) because one group does not fit the **P100's 48 KB** of shared memory. On MI-25 that premise does
not hold. `rocminfo` on PER720 reports, per CU: group memory **64 KB**, wavefront **64**, cacheline
**64 B**, 64 CUs, max clock 1,500 MHz.

No gfx900-specific packing exists anywhere: no architecture conditional in `gguf.cpp` or
`tensor_convert.hpp`, no offline GGUF rewriter in the tree, and `p100_moe_rows.cuh` carries the 32-lane
structure (`tid & 31`, `tid >> 5`, the shuffle/`__match_any_sync` shim) with no wave64 variant. So the
engine reads a layout justified by a constraint this card does not have. Two candidates, **neither
measured**:

- **Row alignment.** A Q4_K gate|up row is 2,048 values × 4.5 bits = **1,152 B** and a Q5_K row **1,408 B** —
  both exact multiples of the 64-byte line. A Q6_KH down row is 16 half blocks × 106 B = **1,696 B = 26.5
  lines**, so every second down row begins 32 bytes into a line. Padding the half block to 108 B makes it
  1,728 B = exactly 27 lines. Pascal's 32-byte sectors make the odd row harmless there; on a 64-byte line it
  costs a sector a row, and it touches the 24 Q6_K down matrices only.
- **Drop the half-block split for a 64 KB-LDS layout**, since the split exists for a 48 KB limit.

The one related arm does not settle either: `FNX_Q6K_Q8=1` read 58.6 against 58.7, but that arm requants to
Q8_0, so it mixes precision with layout instead of isolating packing.

## Phase 4 — gates, each blocking the next

- **G1** both binaries build clean.
- **G2** per-card selftest passes on each card (the engine runs `src/selftest.cu` before loading).
- **G3** load reaches `sfnx: loaded`; arenas, K/V pool, PLE and expert slots recorded, engine RSS recorded.
- **G4** oracle: 16 prompts, first-token KL against llama.cpp's top-50 (median and mean), 16/16 same
  first token expected at temperature 0. Regression arm: two of *our* builds bit-identical under
  `FNX_DUMP_FIRST_LOGITS`.
- **G5** short greedy generate: two control arms first (the noise floor), then the q35 arm. If the
  controls disagree the lane is irreproducible at that length and the gate reports that instead of a pass.
- **G6** determinism: five fresh processes, greedy first, then the sampled config.
- **G7** numbers — and only here. Rates are n≥5, interleaved, fresh process per arm, with the cap and
  lock state beside them; prefill and decode reported separately; a single reading is labelled an observation.

## Phase 5 — the record

This page carries the outcome of each gate; the run's own numbers and logs go to a `queries/` page
when G4 passes, and per720-topics gains the Scream row in the same pass.

## The `ssp` as a lane-parallel tree — 92.5 tok/s, measured 2026-12-10

The exact-sum `ssp` was one serial FP64 chain per slice: T threads working, ~300 of the block's threads idle, one
dependent add per element, on a card whose FP64 rate is a sixteenth of its FP32. The plan to recover its 12.3 % of
decode was two arms — delete the dead float warp-tree the exact sum had replaced, then re-associate the sum.

- **Arm A, dead code.** The per-warp `wsum` and `red[k][warp]` stores had no reader any more. Deleting them and
  their LDS array moved nothing: six checksums identical at T=1..16 and kernel time 142.6 → 142.6 µs at T=3, so the
  compiler had already been removing it. (`893006c`; superseded by arm B, kept for the measurement.)
- **Arm B, the reduction.** One warp per row: 32 lanes over fixed contiguous blocks of the slice, then a five-step
  double tree. Same terms, same exact sum, different association — so no bit can move. (`f18233b`.)

| measurement | before | after | |
|---|---:|---:|---|
| `hc_bench`, T=3, 200 calls | 142.6 µs | 66.4 µs | −53 % |
| `hc_bench`, T=8 | 183.8 µs | 123.3 µs | −33 % |
| `hc_bench`, T=16 | 240.2 µs | 191.7 µs | −20 % |
| G7 decode, 15 requests, 125 W | 79.77 | **92.5 tok/s** | +17 % |
| 4K filler prefill, 3 requests, 125 W | 1,142.7 | 1,144.6 tok/s | flat |

Every gate is identity rather than re-baseline: `mixed`, `R`, `inject`, `part`, `scratch` and `ssp` identical to
the previous build at T=1..16, and identical token streams on a 100-item GSM8K slice (`e427b022…`) and a 100-item
MMLU slice (`93932e31…`). The full 500+500 was not re-run — it cannot move if `ssp` is identical, and the plan
allows the slice as the checksum sanity check.

The two per-prompt aggregates differ (mean of the three prompt medians 92.5, pooled median over the 15 requests
95.3), so the quoted figure is the conservative one, **92.5 tok/s and +17 %**, with the protocol and the cap beside
it. Prefill is unchanged, which is the expected shape for a per-token reduction.

Not exercised: `hc_bench` launches only the straight-line form (`grid == H_BLOCKS`), so the walking-grid
specialization's hash equality across both grid forms is untested.

## Risks

- **16 GB a card.** The P100 lane runs the same model on the same per-card VRAM, so the fit is likely;
  on gfx900 it is unmeasured until G3.
- **The ballot question is settled** (Phase 0): 0/64 wrong in the arm the build script produces, 32/64 in the
  control arm. No change is pending; the patch must stay in the build.
- **Never build beside a loaded engine** — a loaded engine pins most of the RAM, and building beside one
  has hung a box before.
- **Load pricing:** about 3–4 min for 111 GB on the SATA SSD (scream-six-card-smx-2026-12-06);
  this file is 36 GB, but an A/B is priced by its arms, so put the discrimination in generation length,
  not in the number of loads.

Links: scream-instinct-split-engine, scream-instinct-port, gfx900-porting-checklist,
scream-p100-lessons-2026-12-05. The scan of this tree and the candidates it ranks for the
remaining decode gap: gfx900-lint, and how to weigh them on this card: [gfx900-profiling](gfx900-profiling.md).
