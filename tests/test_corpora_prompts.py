# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest

from compression_bench.corpora import CORPORA
from compression_bench.prompts import system_prompt, user_prompt


@pytest.mark.parametrize("name", list(CORPORA))
def test_every_corpus_renders_a_specific_prompt(name: str) -> None:
    corpus = CORPORA[name]
    prompt = user_prompt(
        corpus=corpus,
        instruction_limit=corpus.instruction_limit,
        max_memory_bytes=10**10,
        act_time_budget_sec=6 * 3600,
    )
    assert corpus.path in prompt and corpus.description in prompt
    assert corpus.reference_bytes < corpus.size_bytes and corpus.xz_bytes < corpus.size_bytes
    # The leaderboard's xz baseline is the reference itself wherever the reference is xz.
    assert corpus.reference_name != "xz -9e" or corpus.xz_bytes == corpus.reference_bytes


def test_untimed_prompt_hides_the_budget_and_mentions_idle_waits() -> None:
    assert "time" not in system_prompt(show_time_budget=False)
    prompt = user_prompt(
        corpus=CORPORA["cedict"],
        instruction_limit=CORPORA["cedict"].instruction_limit,
        max_memory_bytes=10**10,
        act_time_budget_sec=12 * 3600,
        show_time_budget=False,
        block_idle_waits=True,
    )
    assert "12 hours" not in prompt and "sleep" in prompt
