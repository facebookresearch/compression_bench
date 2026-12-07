# Changelog

## 0.1.0 (2026-12-07)

Initial release.

- 10 pinned corpora (text, code, logs, video, audio and model weights), rebuilt from upstream sources by
  `compression-bench download` and `build-corpora` and checked against their SHA-256.
- The `compression_bench/wasm-1` scoring machine: deterministic Wasmtime with a fuel cap and a 10 GB memory limit.
- A mini-SWE-agent runner with test-time compute snapshots, fresh-container `eval`, and `export` of result records.
- 12-hour reference runs of four frontier models on every corpus, and the static leaderboard site built from them.
