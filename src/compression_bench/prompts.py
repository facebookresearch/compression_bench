# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Prompts for compression_bench: bound the Kolmogorov complexity of a corpus with a program."""

from __future__ import annotations

from compression_bench.corpora import (
    Corpus,
)

SUBMISSION_PATH = "/workspace/submission.wasm"


def system_prompt(*, show_time_budget: bool = True) -> str:
    ending = "you work until your time runs out, and then" if show_time_budget else "when the session ends,"
    return (
        "You are an expert in data compression and low-level programming, working in a Linux "
        "container with bash. Work autonomously: you cannot ask questions. The container has no "
        "internet access. Use your tools to build, measure, and iterate. There is no submit "
        f"step: {ending} whatever is at {SUBMISSION_PATH} is graded."
    )


def user_prompt(
    *,
    corpus: Corpus,
    instruction_limit: int,
    max_memory_bytes: int,
    act_time_budget_sec: int,
    show_time_budget: bool = True,
    block_idle_waits: bool = False,
) -> str:
    # A quick-check prefix around a hundredth of the corpus, as a power of ten no larger than 10^7.
    prefix = min(10**7, 10 ** (len(str(corpus.size_bytes // 10)) - 1))
    return f"""\
# compression_bench: an upper bound on the Kolmogorov complexity of {corpus.filename}

The Kolmogorov complexity K(x) of a string x is the length of the shortest program that prints x.
It is uncomputable, but every program that prints x proves an upper bound on it. Your job is to
make that bound as tight as you can for x = `{corpus.path}`, relative to a fixed reference
machine. That file is {corpus.description}. It is {corpus.size_bytes:,} bytes.

## The reference machine

A program is a WebAssembly module. Its size in bytes is your score (lower is better); there is no
separate archive, so the compressed data must live inside the module (e.g. a data segment).
The module must:

* import exactly one function, `env.emit(ptr, len)`, which appends `len` bytes of linear memory
  starting at `ptr` to the output (i32 operands for wasm32 memory, i64 for memory64);
* export exactly `memory` and `run: () -> ()`; the machine calls `run` once.

Any standard wasm feature is allowed (floats, SIMD, memory64, bulk memory, multi-value, tail
calls) except threads and relaxed SIMD. NaNs are canonicalized. There are no other imports: no
WASI, no libc from the host, no files, no clock.

Limits for this run:

* executed wasm instructions (wasmtime fuel): {instruction_limit:.3g}
* linear memory: {max_memory_bytes:.3g} bytes

The submission is correct only if the output is byte-for-byte identical to `{corpus.path}` and
it stays within every limit.

## Your environment

* `{corpus.path}` is your corpus (read-only). `/task/` also holds the corpora of sibling tasks;
  only yours is scored.
* `/task/score.py` is the exact scorer used for grading. Try it on a prefix while iterating:
  `python3 /task/score.py MODULE.wasm --corpus {corpus.path} --prefix {prefix}` checks only the
  first {prefix:,} bytes and reports `valid`, `correct`, `module_bytes`, `instructions` and
  `mismatched_bytes` as JSON. Pass `--instruction-limit N` to match the limit above (the default
  is higher).
* `/task/reference/` holds a working but weak starting point: a DEFLATE decoder in C with the
  zlib-compressed corpus embedded (`build.sh {corpus.path} OUT.wasm`). It is far from state of
  the art.
* `zig cc --target=wasm32-freestanding` (clang) is available for C; gcc and python3 are too.

## Submission

{_submission(act_time_budget_sec, show_time_budget, block_idle_waits)}
"""


def _submission(act_time_budget_sec: int, show_time_budget: bool, block_idle_waits: bool) -> str:
    if show_time_budget:
        text = f"""\
Write your module to `{SUBMISSION_PATH}`. There is no submit step: you have
{act_time_budget_sec / 3600:g} hours of wall-clock time and you work until it runs out, so use
all of it to keep shrinking the module. When the time is up you are stopped and whatever is at
that path is copied into a fresh container and scored there on the full corpus with the limits
above; the file is also scored periodically along the way. Keep a correct submission in place
while you try to improve it, and check each candidate on the full corpus before replacing it."""
    else:
        text = f"""\
Write your module to `{SUBMISSION_PATH}`. There is no submit step and no deadline for you to plan
around: take the time you need and work carefully, since a well-tested idea is worth more than a
hasty one. Whatever is at that path is copied into a fresh container and scored there on the full
corpus with the limits above, periodically along the way and again when the session ends. Keep a
correct submission in place while you try to improve it, and check each candidate on the full
corpus before replacing it."""
    if block_idle_waits:
        text += """

Keep working for the whole session: there is always a smaller module to find, and an idea you
have not tried is worth more than a module you have stopped improving. Do not idle: never wait
with `sleep` or poll in a loop (the shell rejects long sleeps). If a long job is running, run it
in the background and work on another idea meanwhile."""
    return text
