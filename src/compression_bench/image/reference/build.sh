#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Build the compression_bench reference submission: raw-DEFLATE (zlib level 9) of the corpus embedded
# in a freestanding inflate decoder, compiled to wasm32 with clang (`CC`, default `zig cc`).
#
#   build.sh CORPUS OUT.wasm
set -euo pipefail

corpus=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python3 - "$corpus" "$work/payload.deflate" <<'EOF'
import sys, zlib
c = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
with open(sys.argv[1], "rb") as src, open(sys.argv[2], "wb") as dst:
    while chunk := src.read(1 << 24):
        dst.write(c.compress(chunk))
    dst.write(c.flush())
EOF

${CC:-zig cc} --target=wasm32-freestanding -mcpu=mvp+bulk_memory+sign_ext -O2 -nostdlib -std=c23 \
  -DPAYLOAD="\"$work/payload.deflate\"" \
  -Wl,--no-entry -Wl,--export=run -Wl,--export-memory -Wl,--strip-all \
  -Wl,-z,stack-size=65536 \
  -o "$out" "$here/inflate.c"
