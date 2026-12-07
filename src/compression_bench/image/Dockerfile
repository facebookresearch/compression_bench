# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Image for compression_bench: the agent's workspace and the grader's reference machine.
#
# Holds every corpus (/task/<file>, sha256-checked at build time against SHA256SUMS, which
# `compression-bench build-image` writes from corpora.CORPORA), the scorer (/task/score.py) and a
# reference submission, plus a general toolchain (gcc, python3) and clang-for-wasm via `zig cc`.
# Build with `compression-bench build-image`, which stages the context.


ARG BASE=docker.io/library/ubuntu:24.04
FROM ${BASE}
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git python3 python3-pip python3-venv ca-certificates xxd \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages wasmtime==49.0.0 ziglang==0.16.0 \
    && printf '#!/bin/sh\nexec python3 -m ziglang "$@"\n' > /usr/local/bin/zig \
    && chmod +x /usr/local/bin/zig

COPY corpora/ score.py SHA256SUMS /task/
COPY reference /task/reference
RUN cd /task && sha256sum -c SHA256SUMS && rm SHA256SUMS && chmod -R a-w /task && mkdir /workspace

ENV CC="zig cc"
WORKDIR /workspace
