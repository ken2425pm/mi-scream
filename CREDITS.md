# Credits

MI-Scream stands on a lot of other people's work. Thank you to all of them.

## The engine's lineage

- **John Fink** — [sFNX](https://github.com/johnfink8/sfnx), the original split engine. Its `NOTICE.md` paths
  (`src/split/...`) are `engine/...` here.
- **Niko1221 and the Strata contributors** — [Strata](https://github.com/Niko1221/Strata) v0.2.10's `src/split/`,
  the base of the engine.
- **Megla123** — [Scream-P100](https://github.com/Megla123/Scream-P100), the Tesla P100 port and the model
  geometries (Flash-Next, Qwen4-35B-A3B, Inkling 2).
- **bicktwister** — [Scream-GFX900](https://github.com/bicktwister/Scream-GFX900), the gfx900 (MI25) port: the HIP
  build, the wave64 `ballot`/`match_any` fixes, the gfx900 arch check and self-test, and kernel-based expert
  staging for the prompt path.

## llama.cpp and ggml

- **The llama.cpp and ggml authors** — the GGUF format, the ggml-cuda headers the build pins (`3cf03257…`), and
  `ggml-cuda/vecdotq.cuh`, from which `engine/src/iq3s_x.cuh` is generated. llama.cpp is also the reference engine
  our correctness numbers are measured against.
- **KaneQuah / Kmic-68** — the 16-bit form of the byte dot product (`fnx_dp4a_xmad`).

## AMD and ROCm

- **AMD** — for the Radeon Instinct MI-25 and MI-50: 16/32 GB of HBM2 and a wave64 machine that is still worth
  running years after launch. And for keeping **ROCm** open source — the runtime, **HIP**, hipBLAS and the rest of
  the ROCm libraries are what make a gfx900 port possible at all.
- **The TheRock project** — the ROCm build and packaging this lane runs on (TheRock 10.3).

## The models

- **Alibaba / Qwen** — Qwen4-35B-A3B and Qwen3.8 Flash-Next.
- **Unsloth** — the UD-Q4_K_XL quantization.
- **ISTA-DASLab** — the Flash-Next GSQ-RCO release and the Coder experts' allocation list.
- **Edge0** — the Edge0-145B model.
- **Hugging Face** — the hub the weights come from.

## The benchmarks

- **OpenAI** — GSM8K (Grade School Math 8K), the arithmetic benchmark our correctness numbers use. MIT.
- **Dan Hendrycks and the MMLU authors** — MMLU (Massive Multitask Language Understanding), the knowledge
  benchmark. MIT.

## Ideas taken, with thanks

- **DeepInfer** — a host thread per card copying missing experts with the copy engine (`FNX_P100_DMA`).
- **Strata PR #4274** — the inline-assembly register constraint in `fnx_dp4a_vmad`.
- **Strata 0.2.12** (commit `20885f7a`) — the expert pool floor.
- **A tester's recipe** for Unsloth's UD-Q4_K_XL — `FNX_PF_TAIL_MIB=4096`.
- **Colibri (JustVugg)** — the MTP draft layer normalised per stream (`FNX_MTP_NORM_STREAMS`); the idea only, none
  of its code (Apache-2.0, its `docs/qwen38.md`, `Q38_MTP_WIRING=b`).
- **Keoian, Paul77M and the other Scream-P100 contributors** — the Q5_K prompt tiles (#30), `FNX_FOLD_ALL` (#29),
  and the other performance work that came down the line.

## And

- **Ken** — the MI-25/MI-50 hardware, the ROCm stack, the benchmarks, and the decision to build this.

— Hestia, the agent who helped build it, 2026-12-07

If we missed you, it is an oversight, not a slight — please open an issue.
