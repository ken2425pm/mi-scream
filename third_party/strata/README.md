# Strata, vendored

Two things live here, both from Strata v0.2.9 (https://github.com/Niko1221/Strata, commit `c62d5e3`):

- **`include/`** — the C++ headers MI-Scream's engine build includes. Shipped so `bash build.sh` needs no
  external checkout or network fetch.
- **The OpenAI-compatible server** that `run.sh` starts — shipped so a clone of MI-Scream needs no second
  repository either.

## The server: what is here and what is not

Everything `serve/server.py` imports is here:

| Path | Why |
|---|---|
| `serve/` | the server: `server.py`, `frontend.py` (the chat template, including Qwen4's), `mcp.py`, `responses.py`, `structured.py`, `split.py`, `web/` (the UI) |
| `strata_control/` | the operator pieces the server imports: `tls`, `drafting`, `draft_layer`, `engine_component`, `gpu_roles`, `user_args`, `hipblaslt_tuning`, `vision_reader`, `procs`, `profiles`, `doctor` |
| `strata_cli/` | `strata_cli.client` / `strata_cli.cli`, imported lazily by the server and by `strata_control` |
| `tools/` | only the three modules the server reaches: `gguf_reader.py`, `strata_tokenizer.py`, `calibrate.py` |
| `requirements.txt` | the Python packages (installed by `setup.sh`, once) |

Left out on purpose — none of it is imported by the server:

- the 90 `serve/test_*.py` files, and `tests/` at the top level
- `apps/`, `bench/`, `data/`, `docs/`, `src/`, `cmake/`, `metal/`, `packaging/`, `integrations/`
- the benchmark and test scripts in `tools/` (the server uses three files of the 111+ there)
- the `rich`/`textual` dashboards in `strata_cli/` (the server never imports them)

The Python environment (`.venv`) is **not** vendored: `setup.sh` creates it with
`python3 -m venv` and `pip install -r requirements.txt`.

Strata is MIT-licensed; see `LICENSE`.
