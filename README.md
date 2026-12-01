# speculative-encoding (exploration)

Notes and experiments exploring [b10-tv/speculative-encoding](https://github.com/b10-tv/speculative-encoding):
translating one LLM's document hidden states into another LLM's KV cache, so the second
model can answer questions about a document without reading it itself.

> Despite the name, this is not speculative *decoding* (no draft model / verifier). It is
> cross-model KV-cache transfer with optional query-aware compression.

## Layout

| Path | What |
|---|---|
| `notes/` | Write-ups of how the upstream code works |
| `experiments/` | My own scripts and results |
| `scripts/setup.sh` | Clones upstream into `upstream/` and builds `.venv/` |
| `upstream/` | Clone of the upstream repo (git-ignored) |

## Setup

```bash
./scripts/setup.sh
.venv/bin/python upstream/examples/quickstart_cpu.py
```

The quickstart uses tiny random models, so its answers are noise; it checks that the
pipeline runs end to end. Real checkpoints need 8–14B models and, for the fast path, an
NVIDIA GPU.

## Status

- [x] Ran the CPU quickstart (macOS, arm64)
- [x] Read through the translator architecture → [notes/01-translator-walkthrough.md](notes/01-translator-walkthrough.md)
- [ ] Print tensor shapes at each pipeline stage
- [ ] Try real checkpoints on a GPU
- [ ] Measure answer quality, not just time to first token
