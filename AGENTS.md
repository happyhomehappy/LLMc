# AGENTS.md

## Cursor Cloud specific instructions

### Overview

LLMc is a language-model-powered text compressor that uses vLLM for inference. See `README.md` for installation, CLI usage, and server commands.

### GPU Requirement

This project **requires a CUDA-capable GPU** for core functionality (compress/decompress/serve). The custom vLLM fork (`third_party/vllm`) and `batch_invariant_ops` (`third_party/batch_invariant_ops`) use GPU-accelerated kernels.

- Without a GPU, `import vllm._C` triggers a fatal `std::bad_alloc` crash (not a catchable Python exception).
- A `sitecustomize.py` in `.venv/lib/python3.11/site-packages/` blocks this import so that non-GPU-dependent code (CLI parser, FastAPI app definition, linting, server tests) can run.
- If you have a GPU, remove the `sitecustomize.py` file to restore full functionality.

### Development Commands

- **Install/sync dependencies:** `uv sync --extra test` (requires `VLLM_USE_PRECOMPILED=1` and initialized submodules)
- **Lint:** `ruff check llmc/ tests/` (ruff is installed as a dev tool, not in pyproject.toml)
- **Tests:** `python -m pytest tests/test_server.py -v` (server tests soft-skip if no GPU); `test_roundtrip.py` requires GPU for collection
- **Run server:** `llmc serve --model Qwen/Qwen3-8B --max-threshold 256 --max-chunk-size 4096 --gpu-mem 0.5 --host 0.0.0.0 --port 8000` (requires GPU)
- **CLI compress/decompress:** see `llmc --help` (requires GPU)

### Gotchas

- Git submodules must be initialized before `uv sync`: `git submodule update --init --recursive --depth 1`
- The `VLLM_USE_PRECOMPILED=1` env var is needed during install to avoid building vLLM C extensions from source.
- `test_roundtrip.py` cannot even be collected by pytest without a GPU because importing `llmc.executor` transitively imports `vllm.engine.protocol` which loads the GPU-dependent `vllm._C` extension.
- `test_server.py` tests pass without GPU but soft-skip (print "SKIP: server not available" and return) since the server subprocess cannot start the vLLM engine.
- The `pyproject.toml` `[tool.pytest.ini_options].env` setting (for `LLMC_MODEL`) is not recognized by vanilla pytest; tests still parametrize the model directly.
