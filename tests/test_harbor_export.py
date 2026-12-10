# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from compression_bench.corpora import CORPORA
from compression_bench.harbor_export import export_tasks
from compression_bench.prompts import system_prompt, user_prompt

IMAGE = Path(__file__).parents[1] / "src/compression_bench/image"


def test_export_writes_one_harbor_task_per_corpus(tmp_path: Path) -> None:
    tomllib = pytest.importorskip("tomllib")
    tasks = export_tasks(tmp_path, image="registry.example/cb:{corpus}", hours=2)
    assert [t.name for t in tasks] == list(CORPORA)
    task, c = tmp_path / "cedict", CORPORA["cedict"]
    assert sorted(str(p.relative_to(task)) for p in task.rglob("*") if p.is_file()) == [
        "instruction.md",
        "solution/solve.sh",
        "task.toml",
        "tests/test.sh",
        "tests/verify.py",
    ]
    # The agent gets the prompt `compression-bench run` gives, with the same limits and budget.
    prompt = user_prompt(
        corpus=c, instruction_limit=c.instruction_limit, max_memory_bytes=10**10, act_time_budget_sec=7200
    )
    assert (task / "instruction.md").read_text() == f"{system_prompt()}\n\n{prompt}"
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["task"]["name"] == "compression_bench/cedict" and config["artifacts"] == [
        "/workspace/submission.wasm"
    ]
    assert config["agent"] == {"timeout_sec": 7200}
    assert config["environment"] == {
        "docker_image": "registry.example/cb:cedict",
        "cpus": 6,
        "memory_mb": 16384,
        "network_mode": "no-network",
    }
    # Scored in a fresh copy of the environment, never the agent's own.
    assert config["verifier"] == {"environment_mode": "separate", "timeout_sec": 4 * 3600 + 900}
    assert config["metadata"]["corpus_sha256"] == c.sha256 and config["metadata"]["reference"] == "xz -9e"
    assert (
        "cmix_bytes" in config["metadata"]
        and "cmix_bytes" not in tomllib.loads((tmp_path / "qwen_weights/task.toml").read_text())["metadata"]
    )
    test = (task / "tests/test.sh").read_text()
    assert (
        test.startswith("#!/bin/bash\n")
        and f"--sha256 {c.sha256}" in test
        and "--instruction-limit 100000000000" in test
    )
    solve = (task / "solution/solve.sh").read_text()
    assert solve.startswith("#!/bin/bash\n") and solve.endswith(f"build.sh {c.path} /workspace/submission.wasm\n")
    assert all((task / s).stat().st_mode & 0o111 for s in ("tests/test.sh", "solution/solve.sh"))


def test_verifier_rewards_the_compression_ratio_of_a_correct_submission_only(tmp_path: Path) -> None:
    pytest.importorskip("wasmtime")
    pytest.importorskip("ziglang")
    export_tasks(tmp_path / "tasks", only=["cedict"])
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"the quick brown fox jumps over the lazy dog\n" * 5000)
    sha = hashlib.sha256(corpus.read_bytes()).hexdigest()
    # What the oracle's solve.sh does in the image: the reference submission.
    module = tmp_path / "submission.wasm"
    env = {"CC": f"{sys.executable} -m ziglang cc", "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    subprocess.run(["bash", str(IMAGE / "reference/build.sh"), str(corpus), str(module)], check=True, env=env)

    def verify(submission: Path, digest: str = sha) -> subprocess.CompletedProcess:
        cmd = [sys.executable, str(tmp_path / "tasks/cedict/tests/verify.py"), "--submission", str(submission)]
        cmd += ["--corpus", str(corpus), "--sha256", digest, "--bytes", str(corpus.stat().st_size)]
        cmd += ["--instruction-limit", "10000000000", "--max-memory-bytes", "10000000000", "--timeout-seconds", "60"]
        cmd += ["--scorer", str(IMAGE / "score.py"), "--out", str(tmp_path / "verifier")]
        return subprocess.run(cmd, capture_output=True, text=True)

    rewards = lambda: json.loads((tmp_path / "verifier/reward.json").read_text())  # noqa: E731
    assert verify(module).returncode == 0
    size = module.stat().st_size
    assert rewards() | {"instructions": 0, "seconds": 0} == {
        "reward": corpus.stat().st_size / size,
        "valid": 1,
        "module_bytes": size,
        "instructions": 0,
        "seconds": 0,
        "bits_per_byte": 8 * size / corpus.stat().st_size,
    }
    # Output that differs from the corpus scores 0, as does a missing submission.
    corpus.write_bytes(corpus.read_bytes()[:-1] + b"?")
    assert verify(module, hashlib.sha256(corpus.read_bytes()).hexdigest()).returncode == 0
    assert {k: rewards()[k] for k in ("reward", "valid")} == {"reward": 0.0, "valid": 0}
    assert verify(tmp_path / "missing.wasm", hashlib.sha256(corpus.read_bytes()).hexdigest()).returncode == 0
    assert rewards() == {"reward": 0.0, "valid": 0}
    # A corpus that fails its pinned hash breaks the verifier instead of scoring a zero.
    (tmp_path / "verifier/reward.json").unlink()
    proc = verify(module, sha)
    assert proc.returncode == 1 and "pinned sha256" in proc.stderr and not (tmp_path / "verifier/reward.json").exists()
