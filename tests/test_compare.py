# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

import pytest

from compression_bench.compare import export, load, plot


def _write_run(root: Path, model: str, points: list[tuple[float, int, float]]) -> Path:
    instance = root / "cedict"
    instance.mkdir(parents=True)
    (instance / "run.json").write_text(json.dumps({"model_name": model}))
    ttc = {
        "budget_sec": 7200,
        "total_tokens": points[-1][1],
        "points": [{"elapsed_sec": s, "tokens": t, "reward": r} for s, t, r in points],
    }
    (instance / "eval.json").write_text(json.dumps({"corpus": "cedict", "ttc": ttc}))
    return root


def test_best_at_is_best_so_far_and_none_past_the_run(tmp_path: Path) -> None:
    run = _write_run(
        tmp_path / "a", "openai/m", [(1800, 2_000_000, 0.5), (3600, 3_000_000, 0.2), (7200, 4_000_000, 0.9)]
    )
    (curve,) = load([run])
    assert curve.label == "m"
    assert [curve.best_at(h, "time") for h in (0.25, 0.5, 1.5, 2, 3)] == [0.0, 0.5, 0.5, 0.9, None]
    assert [curve.best_at(m, "tokens") for m in (1, 3, 4, 5)] == [0.0, 0.5, 0.9, None]


def test_repeated_models_are_labelled_by_run_dir_and_plot_renders(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    runs = [_write_run(tmp_path / name, "model-a", [(3600, 10, 0.7), (7200, 20, 1.0)]) for name in ("r1", "r2")]
    curves = load(runs)
    assert sorted(c.label for c in curves) == ["model-a (r1)", "model-a (r2)"]
    for axis in ("time", "tokens"):
        plot(curves, tmp_path / f"{axis}.png", axis=axis)
        assert (tmp_path / f"{axis}.png").stat().st_size > 0


def test_exported_records_load_like_their_run_dirs(tmp_path: Path) -> None:
    run = _write_run(tmp_path / "8h", "openai/m", [(60, 5, 0.3), (7200, 9, 0.8)])
    (run / "cedict" / "usage.json").write_text(json.dumps({"calls": [[30, 5], [90, 4]]}))
    (record,) = export([run], tmp_path / "results")
    assert record == tmp_path / "results" / "cedict" / "m__8h.json"
    assert json.loads(record.read_text())["calls"] == [[30, 5], [90, 4]]
    assert load([record]) == load([run])
