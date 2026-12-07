# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Build the benchmark image: corpora + pinned `SHA256SUMS` + `score.py` + `reference/`."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from compression_bench.corpora import CORPORA

IMAGE_DIR = Path(__file__).parent / "image"


def build_image(
    corpora_dir: Path,
    tag: str,
    *,
    only: list[str] | None = None,
    executable: str = "docker",
    build_args: list[str] = (),
    network: str | None = None,
) -> None:
    """Corpora not in `only` are left out, which keeps a single-corpus image small."""
    corpora = [c for c in CORPORA.values() if not only or c.name in only]
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Path(tmp)
        (ctx / "corpora").mkdir()
        for corpus in corpora:
            src, dst = corpora_dir / corpus.filename, ctx / "corpora" / corpus.filename
            # Hard link when possible: the corpora total ~6 GB.
            if src.stat().st_dev == ctx.stat().st_dev:
                os.link(src, dst)
            else:
                shutil.copy(src, dst)
        (ctx / "SHA256SUMS").write_text("".join(f"{c.sha256}  {c.filename}\n" for c in corpora))
        shutil.copy(IMAGE_DIR / "score.py", ctx)
        shutil.copytree(IMAGE_DIR / "reference", ctx / "reference")
        args = [a for kv in build_args for a in ("--build-arg", kv)]
        if network:
            args.append(f"--network={network}")
        subprocess.run(
            [executable, "build", *args, "-t", tag, "-f", str(IMAGE_DIR / "Dockerfile"), str(ctx)], check=True
        )
