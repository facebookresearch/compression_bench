# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compare runs by their test-time-compute (TTC) curves: best reward so far against acting time or tokens.

Reads the `eval.json` that `compression-bench eval` writes for each instance, or the records that
`export` writes from them for committing under `results/`. Reward is reference bytes over module
bytes, so 1.0 matches the corpus's reference compressor.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from compression_bench.corpora import CORPORA

AXES = {"time": "acting time (hours)", "tokens": "tokens, input + output incl. reasoning (millions)"}


@dataclass
class Curve:
    label: str
    corpus: str
    budget_sec: float
    total_tokens: int | None
    points: list[dict]  # elapsed_sec, tokens, reward

    def x(self, point: dict, axis: str) -> float | None:
        if axis == "time":
            return point["elapsed_sec"] / 3600
        return None if point["tokens"] is None else point["tokens"] / 1e6

    def x_max(self, axis: str) -> float | None:
        if axis == "time":
            return self.budget_sec / 3600
        return None if self.total_tokens is None else self.total_tokens / 1e6

    def best_at(self, x: float, axis: str) -> float | None:
        """Best reward among versions saved by `x`; None past the end of the run."""
        x_max = self.x_max(axis)
        if x_max is None or x > x_max + 1e-9:
            return None
        return max((p["reward"] for p in self.points if (px := self.x(p, axis)) is not None and px <= x), default=0.0)


def export(run_dirs: list[Path], out: Path) -> list[Path]:
    """Write `out/<corpus>/<model>__<run dir>.json` per evaluated instance: run config, final score,
    every TTC point and every model call, enough to redraw the curves without the run directory."""
    written = []
    for run_dir in run_dirs:
        for path in sorted(run_dir.glob("*/eval.json")):
            final = json.loads(path.read_text())
            ttc = final.pop("ttc")
            run = json.loads((path.parent / "run.json").read_text())
            usage = path.parent / "usage.json"
            record = {
                "run": run,
                "final": final,
                "budget_sec": ttc["budget_sec"],
                "total_tokens": ttc["total_tokens"],
                "points": ttc["points"],
                "calls": json.loads(usage.read_text())["calls"] if usage.is_file() else None,
            }
            dest = out / final["corpus"] / f"{run['model_name'].split('/')[-1]}__{run_dir.name}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(record, indent=1))
            written.append(dest)
    return written


def _records(source: Path):
    """(model, corpus, budget_sec, total_tokens, points) from an exported record or a run directory."""
    if source.is_file():
        r = json.loads(source.read_text())
        yield r["run"]["model_name"], r["final"]["corpus"], r["budget_sec"], r["total_tokens"], r["points"]
        return
    for path in sorted(source.glob("*/eval.json")):
        ev = json.loads(path.read_text())
        run = json.loads((path.parent / "run.json").read_text())
        ttc = ev["ttc"]
        yield run["model_name"], ev["corpus"], ttc["budget_sec"], ttc.get("total_tokens"), ttc["points"]


def load(sources: list[Path]) -> list[Curve]:
    """One curve per evaluated instance, labelled by model; the source disambiguates repeats."""
    found = [(src, model.split("/")[-1], *rest) for src in sources for model, *rest in _records(src)]
    counts = Counter((model, corpus) for _, model, corpus, *_ in found)
    curves = []
    for src, model, corpus, budget, total, points in found:
        label = model if counts[model, corpus] == 1 else f"{model} ({src.stem if src.is_file() else src.name})"
        curves.append(Curve(label, corpus, budget, total, sorted(points, key=lambda p: p["elapsed_sec"])))
    return curves


def plot(curves: list[Curve], path: Path, axis: str = "time") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    corpora = sorted({c.corpus for c in curves})
    fig, axes = plt.subplots(1, len(corpora), figsize=(6 * len(corpora), 4.5), squeeze=False)
    for ax, name in zip(axes[0], corpora):
        corpus = CORPORA[name]
        for curve in (c for c in curves if c.corpus == name):
            if curve.x_max(axis) is None:
                continue
            xs, ys, best = [0.0], [0.0], 0.0
            for p in curve.points:
                best = max(best, p["reward"])
                xs.append(curve.x(p, axis))
                ys.append(best)
            ax.step(xs, ys, where="post", label=curve.label)
        ax.axhline(1.0, ls="--", lw=0.8, color="gray", label=corpus.reference_name)
        if corpus.cmix_bytes:
            ax.axhline(corpus.reference_bytes / corpus.cmix_bytes, ls=":", lw=0.8, color="black", label="cmix")
        ax.set(title=name, xlabel=AXES[axis], ylabel="best reward so far (reference bytes / module bytes)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
