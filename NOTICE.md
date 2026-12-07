# What is whose

The legal provenance of MI-Scream. For the people and projects we thank — including the ideas taken, with
their commits — see [CREDITS.md](CREDITS.md).

| Part | Origin | License |
|---|---|---|
| `engine/` (sources) | Strata v0.2.10's `src/split/` (github.com/Niko1221/Strata, commit `ffa80d73133ea5c548aefe57889a16e8085a938f`), modified and extended down the line (the Tesla P100 port, the gfx900 port, and MI-Scream) | MIT: Strata's notice and ours, [LICENSE](LICENSE) |
| Strata's `src/split/` itself | a port of sFNX by John Fink (https://github.com/johnfink8/sfnx, commit `f9ba1e9`) | MIT, [third_party/sfnx/](third_party/sfnx/) |
| `engine/src/iq3s_x.cuh` | generated from ggml's `ggml-cuda/vecdotq.cuh` (llama.cpp commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`) with its dot product swapped for ours | MIT, The ggml authors, [third_party/ggml/LICENSE](third_party/ggml/LICENSE) |
| `engine/data/expert-routes.bin`, `engine/data/draft_vocab_en.bin` | sFNX's data files, as Strata v0.2.10 ships them (byte-identical) | MIT (sFNX) |
| `engine/data/draft_vocab_sl.bin` | ours: `draft_vocab_en.bin` plus 8,621 token ids chosen with Strata's `tools/draft_vocab.py --corpus` from 1,483 random articles of the Slovenian Wikipedia (the text is not included) | MIT (ours) |
| `engine/data/coder_mask.txt` | the experts ISTA-DASLab's Coder release keeps, from its allocation list (Hugging Face `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`), rewritten by our `scripts/coder_mask.py` | Apache-2.0, [third_party/ista-daslab/](third_party/ista-daslab/) |
| `engine/p100_compat.h`, `engine/src/p100_*`, the changes to the other files | ours | MIT (ours) |
| `CMakeLists.txt`, `build.sh`, `setup.sh`, `run.sh`, `scripts/`, `profile/`, `bench/`, `docs/`, `history/` | ours | MIT (ours) |
| `engine-32g/` | ours: the low-RAM engine's four patches and `ssd.hpp` (the 32 GB and 64 GB modes), which `build.sh --32g` applies to a copy of `engine/` | MIT (ours) |
| `engine-q4e/` | ours, written from scratch: q4e, the engine for Qwen4-35B-A3B and several conversations at once (its CUDA kernels, GGUF reader and engine line protocol). It holds no Strata or sFNX code; the model's math follows llama.cpp's `src/models/qwen4exp.cpp`, written from its description | MIT (ours) |
| `third_party/strata/`, `third_party/llama.cpp/` | the vendored Strata HIP-shim headers (Strata v0.2.10) and the pinned llama.cpp ggml headers (commit `3cf03257f219afbe7334045ff7c6a06ac68c627d`), so the build needs no external checkout or network fetch | MIT (Strata; The ggml authors) |
| `tests/gsm8k_500.json`, `tests/gsm8k_test.jsonl` | GSM8K (OpenAI, 2021): the first 500 test items, via `tests/build_subsets.py` | MIT, [third_party/gsm8k/LICENSE](third_party/gsm8k/LICENSE) |
| `tests/mmlu_500.json`, `tests/mmlu_test.parquet` | MMLU (Hendrycks et al., 2020): 500 test items, balanced across the 57 subjects, via `tests/build_subsets.py` | MIT, [third_party/mmlu/LICENSE](third_party/mmlu/LICENSE) |

[docs/PROVENANCE.md](docs/PROVENANCE.md) says for every file in `engine/` whether it is Strata's unchanged, Strata's
modified, or new, with its SHA-256. [docs/upstream-v0.2.10.diff](docs/upstream-v0.2.10.diff) is every change against
Strata v0.2.10's `src/split/`. The paths in sFNX's `NOTICE.md` (`src/split/...`) are `engine/...` here.

Not included and not redistributed: the model files (ISTA-DASLab's and Unsloth's GGUF, Edge0's Edge0-145B files under
the Edge0 Community Model License 1.0, Qwen's checkpoint for the MTP layer), and Strata's server and tools. `setup.sh`
downloads the model files from their own repositories; their licenses are theirs.
