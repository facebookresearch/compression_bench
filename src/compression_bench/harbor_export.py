# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Write each corpus as a Harbor task (https://harborframework.com), for running any Harbor agent on the benchmark.

    OUT/<corpus>/instruction.md       the prompt `compression-bench run` gives its agent (system and user parts)
    OUT/<corpus>/task.toml            budget, resources, no network, the benchmark image, a separate verifier
    OUT/<corpus>/tests/test.sh        scores the submission with the image's scorer; reward = compression ratio
    OUT/<corpus>/tests/verify.py
    OUT/<corpus>/solution/solve.sh    the reference submission, for Harbor's oracle agent

Corpora are not redistributed: tasks name a benchmark image built with `compression-bench build-image`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import jinja2

from compression_bench.corpora import CORPORA
from compression_bench.prompts import SUBMISSION_PATH, system_prompt, user_prompt

TEMPLATES = Path(__file__).parent / "harbor_task"
MAX_MEMORY_BYTES = 10 * 10**9
SCORE_TIMEOUT_SEC = 4 * 3600


def export_tasks(
    out: Path,
    *,
    image: str = "compression_bench:latest",
    hours: float = 12,
    cpus: float = 6,
    memory_mb: int = 16384,
    only: list[str] | None = None,
) -> list[Path]:
    """`image` may name the corpus as `{corpus}`, for one image per corpus."""
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(TEMPLATES),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        keep_trailing_newline=True,
    )
    dirs = []
    for c in (c for c in CORPORA.values() if not only or c.name in only):
        task = out / c.name
        (task / "tests").mkdir(parents=True, exist_ok=True)
        (task / "solution").mkdir(exist_ok=True)
        budget = round(hours * 3600)
        prompt = user_prompt(
            corpus=c,
            instruction_limit=c.instruction_limit,
            max_memory_bytes=MAX_MEMORY_BYTES,
            act_time_budget_sec=budget,
        )
        (task / "instruction.md").write_text(f"{system_prompt()}\n\n{prompt}")
        values = {
            "c": c,
            "image": image.format(corpus=c.name),
            "submission": SUBMISSION_PATH,
            "max_memory_bytes": MAX_MEMORY_BYTES,
            "agent_timeout_sec": budget,
            "cpus": cpus,
            "memory_mb": memory_mb,
            "score_timeout_sec": SCORE_TIMEOUT_SEC,
            # Hashing the corpus and starting up, on top of the scorer's own cap.
            "verifier_timeout_sec": SCORE_TIMEOUT_SEC + 900,
        }
        for template, dest in [
            ("task.toml.j2", "task.toml"),
            ("test.sh.j2", "tests/test.sh"),
            ("solve.sh.j2", "solution/solve.sh"),
        ]:
            (task / dest).write_text(env.get_template(template).render(values))
        shutil.copy(TEMPLATES / "verify.py", task / "tests/verify.py")
        for script in ("tests/test.sh", "solution/solve.sh"):
            (task / script).chmod(0o755)
        dirs.append(task)
    return dirs
