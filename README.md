# compression_bench

How small a program can an agent write that prints a given corpus exactly? Each task is one real
corpus (Wikipedia, a Chinese dictionary, minified JS, kernel headers, server logs, video frames,
audio and model weights). The agent must produce `/workspace/submission.wasm`, a WebAssembly
module with one import (`env.emit(ptr, len)`) and exports `memory` and `run`. Calling `run` must
emit the corpus byte-for-byte within a fixed instruction (fuel) and memory budget.

The size of a valid module is an upper bound on the corpus's Kolmogorov complexity relative to a
fixed machine (`compression_bench/wasm-1`: wasmtime with deterministic settings). The leaderboard
scores the compression ratio, `corpus_bytes / module_bytes`, ranks models by its geometric mean
over the corpora and compares them with `xz -9e` on every corpus. The reward a run sees is
`reference_bytes / module_bytes`, where the reference is `xz -9e` or the best standard codec for
non-text corpora; it orders submissions the same way. `compression-bench info` lists every
corpus and its baselines.

There is no submit step. The agent works until its acting-time budget runs out, and snapshots of
the submission taken along the way give a test-time-compute curve.

## Quick start

```bash
uv sync --extra agent
# 1. Download the pinned upstream files and derive the corpora (each is checked against its pinned sha256)
uv run compression-bench download --downloads downloads/ --only cedict
uv run --extra corpora compression-bench build-corpora --downloads downloads/ --out corpora/ --only cedict
# 2. Build the image (corpora are baked in and hash-checked; we do not redistribute them)
uv run compression-bench build-image --corpora corpora/ --only cedict
# 3. Run the mini-swe-agent baseline
uv run compression-bench run cedict -m anthropic/claude-sonnet-4-5-20250929 -o runs/sonnet --hours 6
# 4. Score in a fresh, network-less container
uv run compression-bench eval runs/sonnet
# 5. Compare models by their TTC curves, against acting time or tokens
uv run --extra plot compression-bench compare runs/sonnet runs/other --x tokens --plot ttc.png
# 6. Save every TTC point and model call under results/, from which `compare` redraws the curves
uv run compression-bench export runs/sonnet
```

Use `--executable podman` (or `MSWEA_DOCKER_EXECUTABLE=podman`) if you don't have docker.

`results/<corpus>/` holds our reference runs; `compression-bench compare results/cedict/*.json --plot ttc.png`
replots them.

## Scoring your own agent

Write `RUN_DIR/<instance>/run.json` (`corpus`, `act_time_budget_sec`, `instruction_limit`,
`max_memory_bytes`), the final `submission.wasm`, and optionally `snapshots/<elapsed_sec>.wasm`.
Then run `compression-bench eval RUN_DIR`.

## License

compression_bench is MIT licensed, as found in the [LICENSE](LICENSE) file. The corpora are not redistributed:
`compression-bench download` fetches each one from its upstream source, under that source's license.
