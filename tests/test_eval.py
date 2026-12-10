# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from compression_bench.corpora import CORPORA, Corpus
from compression_bench.eval import metrics, ttc_curve

IMAGE = Path(__file__).parents[1] / "src/compression_bench/image"


def _result(corpus: Corpus, **kw) -> dict:
    return {
        "valid": True,
        "correct": True,
        "module_bytes": corpus.reference_bytes // 2,
        "output_bytes": corpus.size_bytes,
        "output_sha256": corpus.sha256,
        "instructions": 10**9,
        "mismatched_bytes": 0,
        "seconds": 1.0,
        "error": None,
    } | kw


def test_valid_result_reports_the_bound() -> None:
    corpus = CORPORA["cedict"]
    m = metrics(corpus, _result(corpus))
    assert m["reward"] == pytest.approx(2.0)
    assert m["kolmogorov_upper_bound_bytes"] == corpus.reference_bytes // 2
    assert m["vs_cmix"] == pytest.approx(corpus.cmix_bytes / (corpus.reference_bytes // 2))


@pytest.mark.parametrize(
    ("override", "valid"),
    [({}, True), ({"output_sha256": "0" * 64}, False), ({"valid": False, "error": "trap"}, False)],
)
def test_validity_needs_the_pinned_hash(override: dict, valid: bool) -> None:
    corpus = CORPORA["cedict"]
    m = metrics(corpus, _result(corpus, **override))
    assert m["valid"] == float(valid)
    assert ("kolmogorov_upper_bound_bytes" in m) == valid


def test_ttc_curve_is_best_so_far() -> None:
    curve = ttc_curve([(100, 1.0), (2000, 0.0), (2500, 3.0), (5400, 2.0)], budget=5400, interval=1800)
    assert curve == {"00030min": 1.0, "00060min": 3.0, "00090min": 3.0}


@pytest.mark.skipif(not shutil.which("python3"), reason="needs python3")
def test_reference_submission_scores_valid(tmp_path: Path) -> None:
    pytest.importorskip("wasmtime")
    pytest.importorskip("ziglang")
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"the quick brown fox jumps over the lazy dog\n" * 5000)
    module = tmp_path / "ref.wasm"
    env = {"CC": f"{sys.executable} -m ziglang cc", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    subprocess.run(["bash", str(IMAGE / "reference/build.sh"), str(corpus), str(module)], check=True, env=env)
    sys.path.insert(0, str(IMAGE))
    from score import score

    result = score(
        str(module), str(corpus), prefix=None, instruction_limit=10**10, max_memory_bytes=10**10, timeout_seconds=60
    )
    assert result["valid"], result["error"]
    assert result["output_sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
    assert result["module_bytes"] < corpus.stat().st_size


def test_evaluate_instance_records_tokens_spent_by_each_snapshot(tmp_path: Path, monkeypatch) -> None:
    import json

    from compression_bench import eval as ev

    corpus = CORPORA["cedict"]
    (tmp_path / "snapshots").mkdir()
    for elapsed, data in [(60, b"a"), (300, b"b")]:
        (tmp_path / "snapshots" / f"{elapsed:09d}.wasm").write_bytes(data)
    (tmp_path / "submission.wasm").write_bytes(b"b")
    run = {"corpus": "cedict", "act_time_budget_sec": 600, "instruction_limit": 1, "max_memory_bytes": 1}
    (tmp_path / "run.json").write_text(json.dumps(run))
    (tmp_path / "usage.json").write_text(json.dumps({"calls": [[10, 100], [200, 50], [500, 25], [610, 5]]}))
    sizes = {b"a": corpus.reference_bytes, b"b": corpus.reference_bytes // 2}
    monkeypatch.setattr(ev, "score", lambda sub, c, **kw: _result(c, module_bytes=sizes[sub.read_bytes()]))

    out = ev.evaluate_instance(tmp_path, ev.EvalConfig(ttc_interval_sec=300))

    assert out["ttc"]["total_tokens"] == 180
    assert [(p["elapsed_sec"], p["tokens"], p["reward"]) for p in out["ttc"]["points"]] == [
        (60, 100, 1.0),
        (300, 150, 2.0),
        (600, 180, 2.0),
    ]
