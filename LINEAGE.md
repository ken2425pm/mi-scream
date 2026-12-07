# Lineage

MI-Scream is a fork in an MIT chain. The engine's code came down this line, each link a separate project:

1. **sFNX** — John Fink ([johnfink8/sfnx](https://github.com/johnfink8/sfnx), commit `f9ba1e9`), MIT. The original
   split engine.
2. **Strata v0.2.10** — Niko1221 ([Niko1221/Strata](https://github.com/Niko1221/Strata), commit
   `ffa80d73133ea5c548aefe57889a16e8085a938f`), MIT. Strata's `src/split/` is a port of sFNX.
3. **Scream-P100** — Megla123 ([Megla123/Scream-P100](https://github.com/Megla123/Scream-P100)), MIT. The Tesla
   P100 (sm_60) port of Strata's split engine, plus the model geometries (Flash-Next, Qwen4-35B-A3B, Inkling 2).
4. **Scream-GFX900** — bicktwister ([bicktwister/Scream-GFX900](https://github.com/bicktwister/Scream-GFX900)),
   MIT. The gfx900 (MI25 / Vega 10) port: the HIP build, the wave64 `ballot`/`match_any` fixes, the gfx900 arch
   check and self-test, and kernel-based expert staging for the prompt path. Commit `165129c`.
5. **MI-Scream** — this project, MIT. The Qwen4-35B-A3B geometry on gfx900 (`build-q35`), the `hc.cuh` revert
   (the merged P100 kernel is 10 % slower and moves a token on gfx900), the gfx906 (MI-50) line, and the
   correctness harness in `tests/`.

Per-file provenance for `engine/` — Strata's unchanged, Strata's modified, or new, each with its SHA-256 — is in
[docs/PROVENANCE.md](docs/PROVENANCE.md). Every change against Strata v0.2.10's `src/split/` is in
[docs/upstream-v0.2.10.diff](docs/upstream-v0.2.10.diff). The paths in sFNX's own `NOTICE.md` (`src/split/...`) are
`engine/...` here.
