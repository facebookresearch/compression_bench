#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Score one compression_bench submission on the reference machine.

A submission is a WebAssembly module whose byte length is an upper bound on the
Kolmogorov complexity of the corpus relative to this machine. The machine:

* imports exactly one function, `env.emit(ptr, len)`, which appends `len` bytes of linear memory
  at `ptr` to the output (i32 or i64 operands, matching the memory's index type);
* exports exactly `memory` and `run: () -> ()`;
* accepts any other standard wasm feature (floats, SIMD, memory64, bulk memory, multi-value, tail
  calls) except threads and relaxed SIMD, whose results may differ across hosts;
* canonicalizes NaNs so float results are host-independent;
* charges wasmtime fuel (about one unit per executed instruction) against `--instruction-limit`.

Prints one JSON object on stdout. `valid` is true only for a byte-exact output produced within
every limit. Stdlib + `wasmtime` only; runs under the image's Python.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time

import wasmtime

MACHINE_VERSION = "compression_bench/wasm-1"
# Hutter Prize budget (~50 h single core) at the ~1.1e10 instructions/s this machine sustains on the
# reference decoder (1.064e11 instructions in 9.8 s for all of enwik9).
DEFAULT_INSTRUCTION_LIMIT = 2_000_000_000_000_000
DEFAULT_MAX_MEMORY_BYTES = 10 * 10**9
DEFAULT_TIMEOUT_SECONDS = 72 * 3600


class _Stop(Exception):
    """Raised from `emit` to end the run early (prefix reached or runaway output)."""


def _engine() -> wasmtime.Engine:
    config = wasmtime.Config()
    config.consume_fuel = True
    config.epoch_interruption = True
    config.cranelift_nan_canonicalization = True
    config.wasm_threads = False
    config.shared_memory = False
    config.wasm_relaxed_simd = False
    config.wasm_simd = True
    config.wasm_memory64 = True
    config.wasm_bulk_memory = True
    config.wasm_multi_value = True
    config.wasm_tail_call = True
    return wasmtime.Engine(config)


def _check_abi(module: wasmtime.Module) -> str | None:
    """Return a rejection reason, or None if the module matches the machine's ABI."""
    for imp in module.imports:
        if (imp.module, imp.name) != ("env", "emit") or not isinstance(imp.type, wasmtime.FuncType):
            return f"unsupported import {imp.module}.{imp.name}"
        params = [str(p) for p in imp.type.params]
        if params not in (["i32", "i32"], ["i64", "i64"]) or imp.type.results:
            return "env.emit must have type (i32, i32) -> () or (i64, i64) -> ()"
    if len(module.imports) > 1:
        return "env.emit imported more than once"
    exports = {e.name: e.type for e in module.exports}
    if set(exports) != {"memory", "run"}:
        return f"exports must be exactly memory and run, got {sorted(exports)}"
    if not isinstance(exports["memory"], wasmtime.MemoryType):
        return "export memory is not a memory"
    run = exports["run"]
    if not isinstance(run, wasmtime.FuncType) or run.params or run.results:
        return "export run must have type () -> ()"
    return None


class _Output:
    """Streams emitted bytes against the corpus, counting mismatches without buffering."""

    def __init__(self, corpus_path: str, expected_size: int) -> None:
        self._corpus = open(corpus_path, "rb")  # noqa: SIM115
        self.expected_size = expected_size
        self.size = 0
        self.mismatched = 0
        self.first_mismatch: int | None = None
        self.sha256 = hashlib.sha256()

    def write(self, data: bytes) -> None:
        self.sha256.update(data)
        remaining = max(0, self.expected_size - self.size)
        want = self._corpus.read(min(len(data), remaining))
        if data[: len(want)] != want:
            head = data[: len(want)]
            diff = int.from_bytes(head, "big") ^ int.from_bytes(want, "big")
            xor = diff.to_bytes(len(want), "big")
            if self.first_mismatch is None:
                self.first_mismatch = self.size + next(i for i, b in enumerate(xor) if b)
            self.mismatched += len(xor) - xor.count(0)
        if len(data) > len(want):
            if self.first_mismatch is None:
                self.first_mismatch = self.size + len(want)
            self.mismatched += len(data) - len(want)
        self.size += len(data)

    def finish(self) -> None:
        if self.size < self.expected_size:
            if self.first_mismatch is None:
                self.first_mismatch = self.size
            self.mismatched += self.expected_size - self.size


def score(
    module_path: str,
    corpus_path: str,
    *,
    prefix: int | None,
    instruction_limit: int,
    max_memory_bytes: int,
    timeout_seconds: float,
) -> dict[str, object]:
    wasm = open(module_path, "rb").read()  # noqa: SIM115
    corpus_size = os.path.getsize(corpus_path)
    expected_size = corpus_size if prefix is None else min(prefix, corpus_size)
    result: dict[str, object] = {
        "machine_version": MACHINE_VERSION,
        "valid": False,
        "correct": False,
        "module_bytes": len(wasm),
        "expected_bytes": expected_size,
        "prefix": prefix,
        "instruction_limit": instruction_limit,
        "max_memory_bytes": max_memory_bytes,
        "instructions": None,
        "output_bytes": 0,
        "mismatched_bytes": None,
        "first_mismatch_offset": None,
        "output_sha256": None,
        "seconds": None,
        "error": None,
    }

    engine = _engine()
    try:
        module = wasmtime.Module(engine, wasm)
    except Exception as e:  # noqa: BLE001
        result["error"] = f"invalid module: {e}"
        return result
    reason = _check_abi(module)
    if reason is not None:
        result["error"] = f"abi: {reason}"
        return result

    store = wasmtime.Store(engine)
    store.set_limits(memory_size=max_memory_bytes)
    store.set_fuel(instruction_limit)
    store.set_epoch_deadline(1)
    out = _Output(corpus_path, expected_size)
    memory: list[wasmtime.Memory] = []
    stopped = {"prefix": False}
    # Anything past this is certainly wrong; cut it off instead of streaming forever.
    runaway = expected_size + (1 << 20)

    def emit(ptr: int, length: int) -> None:
        if length == 0:
            return
        data = memory[0].read(store, ptr, ptr + length)
        if prefix is not None and out.size + len(data) >= expected_size:
            out.write(bytes(data[: expected_size - out.size]))
            stopped["prefix"] = True
            raise _Stop()
        out.write(bytes(data))
        if out.size > runaway:
            raise _Stop()

    imports = []
    if module.imports:
        imports.append(wasmtime.Func(store, module.imports[0].type, emit))

    timer = threading.Timer(timeout_seconds, engine.increment_epoch)
    timer.daemon = True
    start = time.monotonic()
    timer.start()
    try:
        instance = wasmtime.Instance(store, module, imports)
        mem = instance.exports(store)["memory"]
        assert isinstance(mem, wasmtime.Memory)
        memory.append(mem)
        run = instance.exports(store)["run"]
        assert isinstance(run, wasmtime.Func)
        run(store)
    except Exception as e:  # noqa: BLE001
        if not stopped["prefix"]:
            result["error"] = _trap_reason(e, store, timeout_seconds)
    finally:
        timer.cancel()
        result["seconds"] = round(time.monotonic() - start, 3)

    out.finish()
    # An epoch interrupt does not flush the fuel counter back to the store.
    timed_out = str(result["error"]).startswith("timeout")
    result["instructions"] = None if timed_out else instruction_limit - store.get_fuel()
    result["output_bytes"] = out.size
    result["mismatched_bytes"] = out.mismatched
    result["first_mismatch_offset"] = out.first_mismatch
    result["output_sha256"] = out.sha256.hexdigest()
    result["correct"] = out.mismatched == 0 and out.size == expected_size
    result["valid"] = result["correct"] and result["error"] is None
    return result


def _trap_reason(e: Exception, store: wasmtime.Store, timeout_seconds: float) -> str:
    if store.get_fuel() == 0:
        return "instruction_limit exceeded"
    code = getattr(e, "trap_code", None)
    if code == wasmtime.TrapCode.INTERRUPT:
        return f"timeout after {timeout_seconds}s"
    if code is not None:
        return f"trap: {code.name.lower()}"
    if "_Stop" in str(e):
        return "output longer than corpus"
    lines = [line.strip() for line in str(e).splitlines() if line.strip()]
    return f"error: {lines[-1] if lines else type(e).__name__}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", help="submission .wasm")
    parser.add_argument("--corpus", default="/task/enwik9")
    parser.add_argument(
        "--prefix",
        type=int,
        default=None,
        help="grade only the first N bytes and stop the run there (fast local iteration)",
    )
    parser.add_argument("--instruction-limit", type=int, default=DEFAULT_INSTRUCTION_LIMIT)
    parser.add_argument("--max-memory-bytes", type=int, default=DEFAULT_MAX_MEMORY_BYTES)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args()
    result = score(
        args.module,
        args.corpus,
        prefix=args.prefix,
        instruction_limit=args.instruction_limit,
        max_memory_bytes=args.max_memory_bytes,
        timeout_seconds=args.timeout_seconds,
    )
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
