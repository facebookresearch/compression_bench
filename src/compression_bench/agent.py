# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""mini-swe-agent baseline for compression_bench.

The agent works in a container of the benchmark image until its acting-time budget runs out; there
is no submit step. A background thread copies `/workspace/submission.wasm` out of the container
whenever it changes, so `compression-bench eval` can draw the test-time-compute curve.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import httpx
import litellm
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.exceptions import FormatError, LimitsExceeded, Submitted
from minisweagent.models import GLOBAL_MODEL_STATS, get_model
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.litellm_response_model import LitellmResponseModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions
from minisweagent.models.utils.retry import retry

from compression_bench.corpora import Corpus
from compression_bench.prompts import SUBMISSION_PATH, system_prompt, user_prompt

CONTINUE_MESSAGE = "You are not done: work continues until the time budget runs out. Keep improving your solution."
UNTIMED_CONTINUE_MESSAGE = "You are not done: keep improving your solution."
IDLE_WAIT_PATTERNS = {
    "sleep": r"\bsleep\s+(?:(?:[3-9]\d|\d{3,})(?:\.\d+)?s?|\d+(?:\.\d+)?[mhd])\b",
    "sleep loop": r"\b(?:while|until)\b.*\bdo\b.*\bsleep\b",
    "time.sleep": r"\btime\.sleep\(\s*(?:[3-9]\d|\d{3,})",
}
IDLE_WAIT_MESSAGE = (
    "Command rejected: waiting does not improve your submission. Try another idea, test a candidate, or profile "
    "your compressor instead; run long jobs in the background and check on them between other work."
)
CLEARED_OUTPUT = "[output cleared to save context]"
OBSERVATION_TEMPLATE = """\
{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length <= max_observation_length -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<output_head>
{{ output.output[:max_observation_length // 2] }}
</output_head>
<elided_chars>{{ output.output | length - max_observation_length }}</elided_chars>
<output_tail>
{{ output.output[-max_observation_length // 2:] }}
</output_tail>
{%- endif -%}"""


def idle_wait(command: str) -> str | None:
    """Name of the first idle-wait pattern `command` matches, if any."""
    return next(
        (name for name, p in IDLE_WAIT_PATTERNS.items() if re.search(p, command, re.IGNORECASE | re.DOTALL)), None
    )


class ResponseModel(LitellmResponseModel):
    """Responses-API model that survives load balancing across deployments.

    Earlier output items are tied to the deployment that wrote them: reasoning items by their
    `encrypted_content`, every item by its `id`. If another deployment rejects them, the call is
    retried with reasoning items dropped and ids stripped (tool results pair by `call_id`).
    """

    def _query(self, messages: list[dict], **kwargs):
        try:
            return super()._query(messages, **kwargs)
        except litellm.exceptions.BadRequestError as e:
            if not any(s in str(e).lower() for s in ("encrypted content", "different azure openai resource")):
                raise
            stateless = [{k: v for k, v in m.items() if k != "id"} for m in messages if m.get("type") != "reasoning"]
            return super()._query(stateless, **kwargs)

    def summarize(self, messages: list[dict]) -> dict:
        """Plain-text reply for context compaction, which mini-swe-agent does not offer for the Responses API."""
        for attempt in retry(logger=logging.getLogger("response_model"), abort_exceptions=self.abort_exceptions):
            with attempt:
                response = self._query(self._prepare_messages_for_api(messages), tool_choice="none").model_dump()
        GLOBAL_MODEL_STATS.add(0.0)
        text = "".join(
            c["text"]
            for i in response["output"]
            if i["type"] == "message"
            for c in i["content"]
            if c["type"] == "output_text"
        )
        return {"role": "assistant", "content": text, "extra": {"response": response, "cost": 0.0}}


class RejectedRequest(Exception):
    """A 4xx other than 408 or 429: the request itself is wrong, so retrying it cannot help."""


class MessagesModel(LitellmModel):
    """Anthropic Messages API, streamed, for Claude behind a gateway that drops a request silent for ~600 s.

    That gateway's Responses API sends nothing until the reply is done, so a long thinking turn never returns; a
    streamed Messages call starts at once and pings while the model thinks. Takes the Responses API `model_kwargs` of
    the other Claude runs (`reasoning.effort`, `max_output_tokens`), so its runs compete as the same entry. Replies are
    kept as content blocks, but earlier thinking is not sent back: the Responses API path keeps none in the prompt
    either, and a thinking block is bound to the exact prefix it followed, which context truncation changes.
    ANTHROPIC_BASE_URL (default https://api.anthropic.com) and ANTHROPIC_API_KEY name the endpoint.
    """

    abort_exceptions = (RejectedRequest, KeyboardInterrupt)

    def query(self, messages: list[dict], **kwargs) -> dict:
        for attempt in retry(logger=logging.getLogger("messages_model"), abort_exceptions=self.abort_exceptions):
            with attempt:
                content, response = self._stream(messages)
        GLOBAL_MODEL_STATS.add(0.0)
        extra = {"response": response, "cost": 0.0}
        tool_calls = [
            SimpleNamespace(id=b["id"], function=SimpleNamespace(name=b["name"], arguments=json.dumps(b["input"])))
            for b in content
            if b["type"] == "tool_use"
        ]
        try:
            actions = parse_toolcall_actions(
                tool_calls,
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": response["stop_reason"]},
            )
        except FormatError as e:
            e.messages[0]["extra"].update(extra)
            raise
        return {
            "role": "assistant",
            "content": content,
            "extra": {"actions": actions, **extra, "timestamp": time.time()},
        }

    def _stream(self, messages: list[dict]) -> tuple[list[dict], dict]:
        """One streamed call: (reply content blocks, response metadata with chat-style token counts)."""
        system, turns = "", []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "assistant":
                turns.append({"role": "assistant", "content": [b for b in m["content"] if "thinking" not in b["type"]]})
            else:
                # Tool results and any user text after them form one user turn.
                block = (
                    {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                    if m["role"] == "tool"
                    else {"type": "text", "text": m["content"]}
                )
                if turns[-1:] and turns[-1]["role"] == "user":
                    turns[-1]["content"].append(block)
                else:
                    turns.append({"role": "user", "content": [block]})
        turns[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        kw, tool = self.config.model_kwargs, BASH_TOOL["function"]
        body = {
            "model": self.config.model_name.split("/")[-1],
            "max_tokens": kw.get("max_output_tokens", 32000),
            "system": system,
            "messages": turns,
            "tools": [{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}],
            "thinking": {"type": "adaptive"},
            "stream": True,
        } | ({"output_config": {"effort": kw["reasoning"]["effort"]}} if "reasoning" in kw else {})
        blocks, response, usage, done = {}, {"created_at": time.time()}, {}, False
        with httpx.stream(
            "POST",
            os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com") + "/v1/messages",
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
            json=body,
            timeout=httpx.Timeout(600, connect=60),
        ) as r:
            if r.status_code >= 400:
                r.read()
                rejected = r.status_code < 500 and r.status_code not in (408, 429)
                raise (RejectedRequest if rejected else RuntimeError)(f"HTTP {r.status_code}: {r.text}")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:])
                match ev["type"]:
                    case "message_start":
                        response |= {"id": ev["message"]["id"], "model": ev["message"]["model"]}
                        usage |= ev["message"]["usage"]
                    case "content_block_start":
                        blocks[ev["index"]] = ev["content_block"]
                    case "content_block_delta":
                        k = {"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}.get(
                            ev["delta"]["type"], "partial_json"
                        )
                        blocks[ev["index"]][k] = blocks[ev["index"]].get(k, "") + ev["delta"][k]
                    case "content_block_stop":
                        if (b := blocks[ev["index"]])["type"] == "tool_use":
                            b["input"] = json.loads(b.pop("partial_json", "") or "{}")
                    case "message_delta":
                        response["stop_reason"] = ev["delta"]["stop_reason"]
                        usage |= ev["usage"]
                    case "message_stop":
                        done = True
                    case "error":
                        raise RuntimeError(f"stream error: {ev['error']}")
        if not done:
            raise RuntimeError("stream ended before message_stop")
        prompt = sum(
            usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        )
        response["usage"] = usage | {"prompt_tokens": prompt, "completion_tokens": usage["output_tokens"]}
        return [b for _, b in sorted(blocks.items()) if b["type"] != "text" or b["text"]], response


MODEL_CLASSES = {"litellm_response": f"{__name__}.ResponseModel", "anthropic_messages": f"{__name__}.MessagesModel"}


@dataclass
class RunConfig:
    corpus: Corpus
    model_name: str
    model_class: str = ""
    image: str = "compression_bench:latest"
    act_time_budget_sec: float = 6 * 3600
    show_time_budget: bool = True
    block_idle_waits: bool = False
    instruction_limit: int | None = None
    max_memory_bytes: int = 10 * 10**9
    command_timeout_sec: int = 3600
    container_memory: str = "16g"
    # CPUs per agent container (`--cpus`); 0 leaves it unlimited.
    container_cpus: float = 0
    snapshot_interval_sec: float = 60
    context_window_tokens: int = 200_000
    # "" keeps the harness's own truncation; "truncate" or "compact" hands the context to mini-swe-agent's context
    # management (its context-management branch), triggered at this fraction of the window.
    context_strategy: str = ""
    context_threshold: float = 0.8
    max_observation_length: int = 12_000
    executable: str = "docker"
    model_kwargs: dict | None = None
    # A crashed run's directory to continue from (transcript, model calls, snapshots, acting time used), and files to
    # copy into /workspace first, such as that run's workspace.
    resume: Path | None = None
    workspace: Path | None = None


class CompressionBenchAgentConfig(AgentConfig):
    act_time_budget_sec: float
    block_idle_waits: bool
    command_timeout_sec: int
    context_window_tokens: int
    step_limit: int = 0
    cost_limit: float = 0.0


class CompressionBenchAgent(DefaultAgent):
    def __init__(self, model, env, **kwargs):
        super().__init__(model, env, config_class=CompressionBenchAgentConfig, **kwargs)
        self.start = time.monotonic()
        # (acting seconds elapsed, tokens) per model call, for the token-cost axis of the TTC curve.
        self.calls: list[tuple[float, int]] = []
        self.history: list[dict] = []
        if self.config.context_strategy == "compact":
            summarize = model.summarize

            def counted(messages: list[dict]) -> dict:
                reply = summarize(messages)
                self.calls.append((time.monotonic() - self.start, _call_tokens(reply)))
                return reply

            model.summarize = counted

    def add_messages(self, *messages: dict) -> list[dict]:
        # A resumed run starts from its saved transcript instead of the system and task messages, and sends what the
        # crashed run sent: everything from its last compaction summary on.
        if not self.history:
            return super().add_messages(*messages)
        messages, self.history = tuple(self.history), []
        added = super().add_messages(*messages)
        self._context_start = max(
            (i for i, m in enumerate(self.messages) if "compaction" in m.get("extra", {})), default=self._context_start
        )
        return added

    def remaining(self) -> float:
        return self.config.act_time_budget_sec - (time.monotonic() - self.start)

    def query(self) -> dict:
        if self.remaining() <= 0:
            raise LimitsExceeded({"role": "exit", "content": "TimeBudget", "extra": {"exit_status": "TimeBudget"}})
        if self.config.context_strategy == "none":
            self._truncate_context()
        try:
            message = super().query()
        except FormatError as e:
            self.calls.append((time.monotonic() - self.start, _call_tokens(e.messages[0])))
            # The Gemini gateway rejects a request whose user message directly follows a tool result, so record the
            # failed turn first. It carries the cost, which DefaultAgent reads from the first message.
            if "gemini" in self.model.config.model_name:
                cost = e.messages[0]["extra"]["cost"]
                e.messages = ({"role": "assistant", "content": "(no tool call)", "extra": {"cost": cost}}, *e.messages)
            raise
        self.calls.append((time.monotonic() - self.start, _call_tokens(message)))
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        outputs = [self._execute(action["command"]) for action in message["extra"]["actions"]]
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def _execute(self, command: str) -> dict:
        if self.config.block_idle_waits and idle_wait(command):
            return {"output": IDLE_WAIT_MESSAGE, "returncode": -1, "exception_info": ""}
        timeout = max(1, int(min(self.config.command_timeout_sec, self.remaining())))
        try:
            return self.env.execute({"command": command}, timeout=timeout)
        except Submitted as e:
            return {"output": e.messages[0]["content"], "returncode": 0, "exception_info": ""}

    def _truncate_context(self) -> None:
        """Clear old tool outputs, then drop old turns, once the prompt nears the context window."""
        tokens = next((t for m in reversed(self.messages) if (t := _prompt_tokens(m)) is not None), None)
        if tokens is None or tokens < 0.8 * self.config.context_window_tokens:
            return

        def size() -> int:
            return sum(
                len(json.dumps({k: v for k, v in m.items() if k != "extra"}, default=str)) for m in self.messages
            )

        target = 0.5 * self.config.context_window_tokens * size() / tokens

        for m in self.messages[2:-10]:
            if size() <= target:
                return
            if m.get("type") == "function_call_output":
                m["output"] = CLEARED_OUTPUT
            elif m.get("role") == "tool":
                m["content"] = CLEARED_OUTPUT
        while size() > target and len(self.messages) > 12:
            # Drop whole turns so every tool result keeps its tool call.
            end = 3
            while not _starts_turn(self.messages[end]) and end < len(self.messages) - 10:
                end += 1
            del self.messages[2:end]


def _prompt_tokens(message: dict) -> int | None:
    """Prompt size reported with a model reply, for chat-completions and Responses API messages."""
    if message.get("object") == "response":
        return (message.get("usage") or {}).get("input_tokens")
    if message.get("role") == "assistant" and "response" in message.get("extra", {}):
        return message["extra"]["response"]["usage"]["prompt_tokens"]
    return None


def _call_tokens(message: dict) -> int:
    """Input plus output tokens (output includes hidden reasoning) billed for one model call."""
    response = message.get("extra", {}).get("response")
    usage = (response.get("usage") if isinstance(response, dict) else None) or message.get("usage") or {}
    return (usage.get("prompt_tokens") or usage.get("input_tokens") or 0) + (
        usage.get("completion_tokens") or usage.get("output_tokens") or 0
    )


def _starts_turn(message: dict) -> bool:
    return message.get("role") == "assistant" or message.get("object") == "response"


class SubmissionSnapshotter(threading.Thread):
    """Copy the submission out of the container each time it changes, named by elapsed seconds."""

    def __init__(self, env: DockerEnvironment, out: Path, interval: float, start: float) -> None:
        super().__init__(daemon=True)
        self.env, self.out, self.interval, self.t0 = env, out, interval, start
        self.stopped = threading.Event()
        self.last_sha = ""

    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        while not self.stopped.wait(self.interval):
            self.snapshot()

    def snapshot(self) -> None:
        elapsed = time.monotonic() - self.t0
        tmp = self.out / "latest.tmp"
        cp = [self.env.config.executable, "cp", f"{self.env.container_id}:{SUBMISSION_PATH}", str(tmp)]
        if subprocess.run(cp, check=False, capture_output=True).returncode != 0 or not tmp.is_file():
            return
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if sha == self.last_sha:
            tmp.unlink()
            return
        self.last_sha = sha
        tmp.rename(self.out / f"{elapsed:09.0f}.wasm")


def run(config: RunConfig, out: Path) -> dict:
    """Run one rollout; writes the trajectory, snapshots and final submission under `out`."""
    corpus = config.corpus
    instruction_limit = config.instruction_limit or corpus.instruction_limit
    out.mkdir(parents=True, exist_ok=True)

    def raw(s: str) -> str:
        return "{% raw %}" + s + "{% endraw %}"

    env = DockerEnvironment(
        image=config.image,
        cwd="/workspace",
        executable=config.executable,
        timeout=config.command_timeout_sec,
        run_args=["--rm", "--network=none", f"--memory={config.container_memory}"]
        + ([f"--cpus={config.container_cpus}"] if config.container_cpus else []),
        container_timeout=f"{int(config.act_time_budget_sec) + 3600}s",
        interpreter=["bash", "-c"],
    )
    model = get_model(
        config.model_name,
        {
            "model_class": MODEL_CLASSES.get(config.model_class, config.model_class),
            "model_kwargs": config.model_kwargs or {},
            "observation_template": OBSERVATION_TEMPLATE,
            "format_error_template": "{{ error }}\n\n"
            + (CONTINUE_MESSAGE if config.show_time_budget else UNTIMED_CONTINUE_MESSAGE),
            "cost_tracking": "ignore_errors",
        },
    )
    agent = CompressionBenchAgent(
        model,
        env,
        system_template=raw(system_prompt(show_time_budget=config.show_time_budget)),
        instance_template=raw(
            user_prompt(
                corpus=corpus,
                instruction_limit=instruction_limit,
                max_memory_bytes=config.max_memory_bytes,
                act_time_budget_sec=int(config.act_time_budget_sec),
                show_time_budget=config.show_time_budget,
                block_idle_waits=config.block_idle_waits,
            )
        ),
        output_path=out / f"{corpus.name}.traj.json",
        act_time_budget_sec=config.act_time_budget_sec,
        block_idle_waits=config.block_idle_waits,
        command_timeout_sec=config.command_timeout_sec,
        context_window_tokens=config.context_window_tokens,
        **(
            {
                "context_strategy": config.context_strategy,
                "context_window": config.context_window_tokens,
                "context_threshold": config.context_threshold,
            }
            if config.context_strategy
            else {}
        ),
    )
    agent.extra_template_vars["max_observation_length"] = config.max_observation_length
    if config.workspace:
        cp = [config.executable, "cp", f"{config.workspace}/.", f"{env.container_id}:/workspace"]
        subprocess.run(cp, check=True, capture_output=True)
    if config.resume:
        # Continue where the crashed run stopped: re-send its last request, with the clock at its last model call.
        agent.history = json.loads((config.resume / f"{corpus.name}.traj.json").read_text())["messages"]
        while agent.history[-1].get("role") == "exit":
            agent.history.pop()
        agent.calls = [tuple(c) for c in json.loads((config.resume / "usage.json").read_text())["calls"]]
        agent.start = time.monotonic() - agent.calls[-1][0]
        shutil.copytree(config.resume / "snapshots", out / "snapshots", dirs_exist_ok=True)
    (out / "run.json").write_text(
        json.dumps(
            {
                "corpus": corpus.name,
                "model_name": config.model_name,
                "model_class": config.model_class,
                "image": config.image,
                "act_time_budget_sec": config.act_time_budget_sec,
                "instruction_limit": instruction_limit,
                "max_memory_bytes": config.max_memory_bytes,
                "show_time_budget": config.show_time_budget,
                "block_idle_waits": config.block_idle_waits,
                "model_kwargs": config.model_kwargs or {},
                "container_cpus": config.container_cpus,
                "context_strategy": config.context_strategy,
                "context_window_tokens": config.context_window_tokens,
            }
            | ({"resumed_at_sec": round(agent.calls[-1][0])} if config.resume else {}),
            indent=2,
        )
    )
    snapshotter = SubmissionSnapshotter(env, out / "snapshots", config.snapshot_interval_sec, agent.start)
    try:
        snapshotter.start()
        result = agent.run()
    finally:
        snapshotter.stopped.set()
        if snapshotter.is_alive():
            snapshotter.join()
        cp = [env.config.executable, "cp", f"{env.container_id}:{SUBMISSION_PATH}", str(out / "submission.wasm")]
        # Many runs ending at once contend for rootless podman's database lock; a failed copy would lose the submission.
        for _ in range(10):
            if b"database is locked" not in subprocess.run(cp, check=False, capture_output=True).stderr:
                break
            time.sleep(30)
        (out / "usage.json").write_text(json.dumps({"calls": agent.calls}))
        env.cleanup()
    return result
