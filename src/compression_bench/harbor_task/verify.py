# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Harbor verifier for a compression_bench task: score one submission and write Harbor's rewards.

Runs in the verifier container with the image's python3 and stdlib only. The reward is the compression ratio,
corpus bytes / module bytes, as on the leaderboard; it is 0 unless the output is the corpus byte for byte within the
limits (the same test as `compression_bench.eval.metrics`). A corpus that fails its pinned hash is an error, not a
zero: the image is broken, not the submission.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

MAX_SUBMISSION_BYTES = 2 * 10**9

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--submission", type=Path, required=True)
p.add_argument("--corpus", type=Path, required=True)
p.add_argument("--sha256", required=True)
p.add_argument("--bytes", type=int, required=True)
p.add_argument("--instruction-limit", type=int, required=True)
p.add_argument("--max-memory-bytes", type=int, required=True)
p.add_argument("--timeout-seconds", type=float, required=True)
p.add_argument("--scorer", type=Path, default=Path("/task/score.py"))
p.add_argument("--out", type=Path, default=Path("/logs/verifier"))
a = p.parse_args()

digest = hashlib.sha256()
with a.corpus.open("rb") as f:
    while chunk := f.read(1 << 24):
        digest.update(chunk)
if digest.hexdigest() != a.sha256:
    sys.exit(f"{a.corpus} does not match its pinned sha256: the image is broken")

a.out.mkdir(parents=True, exist_ok=True)
sub = a.submission
if not sub.is_file() or sub.is_symlink() or sub.stat().st_size > MAX_SUBMISSION_BYTES:
    result = {"error": f"no regular file under {MAX_SUBMISSION_BYTES} bytes at {sub}"}
    rewards = {"reward": 0.0, "valid": 0}
else:
    cmd = [sys.executable, "-I", str(a.scorer), str(sub), "--corpus", str(a.corpus)]
    cmd += ["--instruction-limit", str(a.instruction_limit), "--max-memory-bytes", str(a.max_memory_bytes)]
    cmd += ["--timeout-seconds", str(a.timeout_seconds)]
    result = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    valid = result["valid"] is True and result["output_sha256"] == a.sha256 and result["output_bytes"] == a.bytes
    size = result["module_bytes"]
    rewards = {"reward": a.bytes / size if valid else 0.0, "valid": int(valid)}
    rewards |= {k: result[k] for k in ("module_bytes", "instructions", "seconds") if result[k] is not None}
    if valid:
        rewards["bits_per_byte"] = 8 * size / a.bytes
(a.out / "score.json").write_text(json.dumps(result) + "\n")
(a.out / "reward.json").write_text(json.dumps(rewards) + "\n")
print(json.dumps(rewards))
