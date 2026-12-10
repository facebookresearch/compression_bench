# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Score a run directory: each `<instance>/submission.wasm` (and its snapshots) in a fresh container.

The agent was root in its container and could rewrite `/task`, so nothing from it is trusted but the
submission bytes. Each is mounted read-only into a new container of the pristine image with no
network, the corpus hash is re-checked, and the image's `/task/score.py` runs. A result is valid only
if the scorer's `output_sha256` equals the pinned corpus hash.

Layout of an instance directory (as written by `compression-bench run`):

    run.json              corpus, act_time_budget_sec, instruction_limit, max_memory_bytes, image
    submission.wasm       final submission
    snapshots/<s>.wasm    earlier versions, named by acting seconds elapsed when copied
    usage.json            tokens per model call with its elapsed seconds, for the token-cost axis
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from compression_bench.corpora import CORPORA, Corpus

MAX_SUBMISSION_BYTES = 2 * 10**9


@dataclass
class EvalConfig:
    image: str = "compression_bench:latest"
    executable: str = "docker"
    # A guard only: the fuel cap is the time limit. A full-fuel decode takes about an hour and slows under load, so a
    # tighter wall-clock cap would fail valid submissions depending on what else the machine is running.
    timeout_seconds: int = 4 * 3600
    container_memory: str = "16g"
    ttc_interval_sec: float = 1800


def metrics(corpus: Corpus, result: dict[str, Any]) -> dict[str, Any]:
    """Map one full-corpus `score.py` result to reward and metrics; invalid scores 0."""
    valid = (
        result["valid"] is True
        and result["output_sha256"] == corpus.sha256
        and result["output_bytes"] == corpus.size_bytes
    )
    out = {"valid": float(valid), "correct": float(result["correct"] is True), "reward": 0.0, "error": result["error"]}
    keys = ("module_bytes", "instructions", "mismatched_bytes", "seconds")
    out |= {k: float(result[k]) for k in keys if result[k] is not None}
    if valid:
        size = result["module_bytes"]
        out["kolmogorov_upper_bound_bytes"] = size
        out["bits_per_char"] = 8 * size / corpus.size_bytes
        out["compression_ratio"] = corpus.size_bytes / size
        out["reward"] = corpus.reference_bytes / size
        if corpus.cmix_bytes is not None:
            out["vs_cmix"] = corpus.cmix_bytes / size
    return out


def score(submission: Path, corpus: Corpus, *, instruction_limit: int, max_memory_bytes: int, config: EvalConfig):
    """Raw `score.py` JSON for one submission, run in a fresh container."""
    script = (
        f"echo '{corpus.sha256}  {corpus.path}' | sha256sum -c --status - || {{ echo 'image corpus hash mismatch' >&2; exit 3; }}; "
        f"exec python3 -I /task/score.py /scoring/submission.wasm --corpus {corpus.path} "
        f"--instruction-limit {instruction_limit} --max-memory-bytes {max_memory_bytes} "
        f"--timeout-seconds {config.timeout_seconds}"
    )
    cmd = [
        config.executable, "run", "--rm", "--network=none", f"--memory={config.container_memory}",
        "-v", f"{submission.resolve()}:/scoring/submission.wasm:ro",
        config.image, "bash", "-c", script,
    ]  # fmt: skip
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=config.timeout_seconds + 1800)
    if proc.returncode == 3:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout)


def best_so_far(rewards: list[tuple[float, float]], t: float) -> float:
    """Best reward among versions copied by `t`; `rewards` is (elapsed_sec, reward)."""
    return max((r for s, r in rewards if s <= t), default=0.0)


def ttc_curve(rewards: list[tuple[float, float]], budget: float, interval: float) -> dict[str, float]:
    """`best_so_far` at each grid time."""
    curve = {}
    for i in range(1, math.ceil(budget / interval) + 1):
        t = min(i * interval, budget)
        curve[f"{t / 60:05.0f}min"] = best_so_far(rewards, t)
    return curve


def evaluate_instance(instance: Path, config: EvalConfig) -> dict[str, Any]:
    run = json.loads((instance / "run.json").read_text())
    corpus = CORPORA[run["corpus"]]
    kw = {"instruction_limit": run["instruction_limit"], "max_memory_bytes": run["max_memory_bytes"], "config": config}
    submission = instance / "submission.wasm"
    if not submission.is_file() or submission.is_symlink() or submission.stat().st_size > MAX_SUBMISSION_BYTES:
        final = {"valid": 0.0, "reward": 0.0, "error": f"no regular file under {MAX_SUBMISSION_BYTES} bytes"}
    else:
        final = metrics(corpus, score(submission, corpus, **kw))
    out = {"corpus": corpus.name, **final}
    budget = run["act_time_budget_sec"]
    by_sha: dict[str, float] = {}
    rewards = []
    for path in sorted((instance / "snapshots").glob("*.wasm")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha not in by_sha:
            by_sha[sha] = metrics(corpus, score(path, corpus, **kw))["reward"]
        rewards.append((float(path.stem), by_sha[sha]))
    rewards.append((budget, final["reward"]))
    usage = instance / "usage.json"
    calls = json.loads(usage.read_text())["calls"] if usage.is_file() else None

    def tokens_by(t: float) -> int | None:
        return None if calls is None else sum(n for s, n in calls if s <= t)

    # The final submission comes after every call, including one still running at the budget.
    points = [{"elapsed_sec": t, "tokens": tokens_by(math.inf if t >= budget else t), "reward": r} for t, r in rewards]
    ratio = corpus.size_bytes / corpus.reference_bytes
    curve = ttc_curve(rewards, budget, config.ttc_interval_sec)
    out["ttc"] = {
        "budget_sec": budget,
        "total_tokens": tokens_by(math.inf),
        "points": points,
        "best_vs_reference": curve,
        "best_compression_ratio": {t: r * ratio for t, r in curve.items()},
    }
    (instance / "eval.json").write_text(json.dumps(out, indent=2))
    return out


def evaluate(run_dir: Path, config: EvalConfig) -> dict[str, dict[str, Any]]:
    return {p.parent.name: evaluate_instance(p.parent, config) for p in sorted(run_dir.glob("*/run.json"))}
