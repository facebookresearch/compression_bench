# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("minisweagent")

from compression_bench.agent import SubmissionSnapshotter, idle_wait


@pytest.mark.parametrize(
    ("command", "blocked"),
    [
        ("sleep 600", True),
        ("sleep 2m", True),
        ("while ! test -f out; do sleep 5; done", True),
        ("python -c 'import time; time.sleep(120)'", True),
        ("sleep 5 && cat log", False),
        ("for f in a b; do ./run $f; done", False),
        ("time ./compress", False),
    ],
)
def test_idle_wait(command: str, blocked: bool) -> None:
    assert (idle_wait(command) is not None) == blocked


def test_agent_runs_until_the_time_budget_and_ignores_submit() -> None:
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel, make_output

    from compression_bench.agent import IDLE_WAIT_MESSAGE, CompressionBenchAgent

    commands = ["echo hi", "sleep 600", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "/sleep 1.5", "echo late"]
    agent = CompressionBenchAgent(
        DeterministicModel(outputs=[make_output("", [{"command": c}]) for c in commands]),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        act_time_budget_sec=1.0,
        block_idle_waits=True,
        command_timeout_sec=60,
        context_window_tokens=200_000,
    )
    assert agent.run()["exit_status"] == "TimeBudget"
    observations = [m["content"] for m in agent.messages if m["role"] == "user"][1:]
    assert len(observations) == 4
    assert IDLE_WAIT_MESSAGE in observations[1]
    assert "late" in observations[3]


@pytest.mark.parametrize(("model_name",), [("openai/gemini-test",), ("openai/other",)])
def test_reply_without_a_tool_call_keeps_the_run_going(model_name: str) -> None:
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.exceptions import FormatError
    from minisweagent.models.test_models import DeterministicModel, make_output

    from compression_bench.agent import CompressionBenchAgent

    class FirstReplyHasNoToolCall(DeterministicModel):
        def query(self, messages, **kwargs):
            if len(messages) == 2:
                raise FormatError({"role": "user", "content": "nudge", "extra": {"cost": 0.25}})
            return super().query(messages, **kwargs)

    commands = ["echo hi", "/sleep 1.5", "echo late"]
    agent = CompressionBenchAgent(
        FirstReplyHasNoToolCall(outputs=[make_output("", [{"command": c}]) for c in commands], model_name=model_name),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        act_time_budget_sec=1.0,
        block_idle_waits=False,
        command_timeout_sec=60,
        context_window_tokens=200_000,
    )
    assert agent.run()["exit_status"] == "TimeBudget"
    turns = [(m["role"], m["content"]) for m in agent.messages[2:4]]
    if "gemini" in model_name:
        # The Gemini gateway needs a model turn between the last tool result and the nudge.
        assert turns == [("assistant", "(no tool call)"), ("user", "nudge")]
    else:
        assert turns[0] == ("user", "nudge")
    assert agent.cost == pytest.approx(0.25 + 2.0)


def test_resumed_agent_continues_the_saved_transcript_and_clock() -> None:
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel, make_output

    from compression_bench.agent import CompressionBenchAgent

    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "task"},
        make_output("", [{"command": "echo before"}]),
        {"role": "user", "content": "<output>before</output>"},
    ]
    agent = CompressionBenchAgent(
        DeterministicModel(
            outputs=[make_output("", [{"command": c}]) for c in ["echo after", "/sleep 1.5", "echo late"]]
        ),
        LocalEnvironment(),
        system_template="new system",
        instance_template="new task",
        act_time_budget_sec=3600.0,
        block_idle_waits=False,
        command_timeout_sec=60,
        context_window_tokens=200_000,
    )
    agent.history, agent.calls = list(history), [(3598.0, 10)]
    agent.start = time.monotonic() - 3599.0
    assert agent.run()["exit_status"] == "TimeBudget"
    assert agent.messages[:4] == history
    assert "after" in agent.messages[5]["content"]
    assert agent.calls[0] == (3598.0, 10) and all(t > 3599.0 for t, _ in agent.calls[1:])
    assert agent.history == []


def test_snapshotter_copies_each_new_submission_once(tmp_path) -> None:
    src = tmp_path / "submission.wasm"
    env = SimpleNamespace(config=SimpleNamespace(executable=str(tmp_path / "fake")), container_id="c")
    # Stands in for `docker cp container:path dest`.
    (tmp_path / "fake").write_text(f'#!/bin/sh\ncp {src} "$3"\n')
    (tmp_path / "fake").chmod(0o755)
    snapshotter = SubmissionSnapshotter(env, tmp_path / "snapshots", interval=0.05, start=time.monotonic())
    snapshotter.start()
    src.write_bytes(b"a")
    time.sleep(1.2)  # snapshots are named by whole seconds elapsed
    src.write_bytes(b"b")
    time.sleep(0.3)
    snapshotter.stopped.set()
    snapshotter.join()
    assert sorted(p.read_bytes() for p in (tmp_path / "snapshots").glob("*.wasm")) == [b"a", b"b"]


def _chat_turn(i: int, prompt_tokens: int) -> list[dict]:
    call = {
        "role": "assistant",
        "content": f"step {i}" + "y" * 2000,
        "extra": {"response": {"usage": {"prompt_tokens": prompt_tokens}}},
    }
    return [call, {"role": "tool", "content": "x" * 1000}]


def _responses_turn(i: int, prompt_tokens: int) -> list[dict]:
    call = {
        "object": "response",
        "output": [{"type": "function_call", "call_id": str(i), "arguments": "y" * 2000}],
        "usage": {"input_tokens": prompt_tokens},
    }
    return [call, {"type": "function_call_output", "call_id": str(i), "output": "x" * 1000}]


@pytest.mark.parametrize("turn", [_chat_turn, _responses_turn])
def test_truncate_context_keeps_recent_turns_and_tool_pairs(turn) -> None:
    # Tool calls are large too, so clearing outputs is not enough and old turns get dropped.
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from compression_bench.agent import CLEARED_OUTPUT, CompressionBenchAgent, _starts_turn

    agent = CompressionBenchAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        act_time_budget_sec=1.0,
        block_idle_waits=False,
        command_timeout_sec=60,
        context_window_tokens=1000,
    )
    head = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    turns = [m for i in range(50) for m in turn(i, prompt_tokens=100)]
    agent.messages = head + turns[:-2] + turn(49, prompt_tokens=900)
    recent = [dict(m) for m in agent.messages[-10:]]

    agent._truncate_context()

    assert agent.messages[:2] == head
    assert agent.messages[-10:] == recent
    assert len(agent.messages) < 2 + len(turns)
    assert _starts_turn(agent.messages[2])
    outputs = [m.get("output", m.get("content")) for m in agent.messages[2:-10] if not _starts_turn(m)]
    assert all(o == CLEARED_OUTPUT for o in outputs)


def test_truncate_context_waits_until_the_window_is_nearly_full() -> None:
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.test_models import DeterministicModel

    from compression_bench.agent import CompressionBenchAgent

    agent = CompressionBenchAgent(
        DeterministicModel(outputs=[]),
        LocalEnvironment(),
        system_template="system",
        instance_template="task",
        act_time_budget_sec=1.0,
        block_idle_waits=False,
        command_timeout_sec=60,
        context_window_tokens=1000,
    )
    agent.messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    agent.messages += [m for i in range(20) for m in _responses_turn(i, prompt_tokens=700)]
    before = [dict(m) for m in agent.messages]
    agent._truncate_context()
    assert agent.messages == before


def test_call_tokens_counts_input_and_output_for_both_apis() -> None:
    from compression_bench.agent import _call_tokens

    chat = {"role": "assistant", "extra": {"response": {"usage": {"prompt_tokens": 100, "completion_tokens": 40}}}}
    responses = {"object": "response", "usage": {"input_tokens": 100, "output_tokens": 40}, "extra": {}}
    format_error = {"role": "user", "extra": {"response": {"usage": {"input_tokens": 7, "output_tokens": 3}}}}
    assert [_call_tokens(m) for m in (chat, responses, format_error)] == [140, 140, 10]
    assert _call_tokens({"role": "user", "extra": {"response": "unserializable repr"}}) == 0


def test_response_model_drops_reasoning_items_the_deployment_cannot_decrypt(monkeypatch):
    import litellm
    from minisweagent.models.litellm_response_model import LitellmResponseModel

    from compression_bench.agent import ResponseModel

    sent = []

    def fake_query(self, messages, **kwargs):
        sent.append(messages)
        if any(m.get("type") == "reasoning" for m in messages):
            raise litellm.exceptions.BadRequestError(
                "The encrypted content for item rs_1 could not be verified.", model="m", llm_provider="openai"
            )
        return "ok"

    monkeypatch.setattr(LitellmResponseModel, "_query", fake_query)
    model = ResponseModel(model_name="m")
    messages = [
        {"role": "user", "content": "hi"},
        {"type": "reasoning", "encrypted_content": "x"},
        {"type": "function_call"},
    ]
    assert model._query(messages) == "ok"
    assert sent[-1] == [messages[0], messages[2]]
