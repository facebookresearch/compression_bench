# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""The compression_bench corpora: one pinned file each, baked into the image under `/task/`.

`build_corpora.py` rebuilds every file from its upstream source and checks it against
the pins here. The leaderboard scores the compression ratio, `size_bytes / module_bytes`, and
compares every corpus with `xz_bytes`, the `xz -9e -T1 -c CORPUS | wc -c` stream (XZ Utils 5.2.5). The reward a run
sees is `reference_bytes / module_bytes`, which orders submissions the same way; the reference is
a raw stream with no decoder (so it flatters the baseline slightly) except for enwik9's Hutter Prize
record:

* text corpora: `xz -9e -T1 -c CORPUS | wc -c` (XZ Utils 5.2.5)
* `tears_of_steel`: `cwebp -lossless -z 9` (libwebp 1.5.0) of each source PNG frame, summed
* `eroica`: `flac -8 -e -p` (flac 1.4.3)
* `qwen_weights`: `zli compress --profile le-u16 --level 9` (OpenZL 0.3.0)

`cmix_bytes` is an optional second baseline: `cmix -c PIECE OUT` (cmix v21, no dictionary) summed
over independent pieces of at most 25 MB, an upper bound on true cmix since each piece starts cold.
A 10^9-byte corpus takes ~14 days in one piece. Not measured for the non-text corpora.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, kw_only=True)
class Corpus:
    # Task and metric suffix, e.g. `compression_bench_<name>`.
    name: str

    # File name under `/task/` in the image.
    filename: str

    size_bytes: int

    sha256: str

    # One sentence for the prompt saying what the bytes are, so the agent does not need to probe.
    description: str

    # Size the reward is normalised to; `reference_name` says where it comes from.
    reference_bytes: int
    reference_name: str

    # Size of the raw `xz -9e -T1` stream, the leaderboard's one baseline on every corpus.
    xz_bytes: int

    # Size of the raw `cmix -c` stream; `None` if not measured. Adds `vs_cmix` metrics only.
    cmix_bytes: int | None = None

    # Wasm fuel the submission may burn: ~10^4 instructions per corpus byte, floor 10^11.
    instruction_limit: int

    @property
    def path(self) -> str:
        return f"/task/{self.filename}"


CORPORA: dict[str, Corpus] = {
    c.name: c
    for c in [
        Corpus(
            name="enwik9",
            filename="enwik9",
            size_bytes=10**9,
            sha256="159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc",
            description=(
                "the first 10^9 bytes of a 2006 English Wikipedia XML dump (MediaWiki markup, "
                "UTF-8); the Hutter Prize corpus"
            ),
            # fx2-cmix (Kaido Orav & Byron Knoll, 2024): decompressor + archive.
            reference_bytes=110_793_128,
            reference_name="Hutter Prize record",
            xz_bytes=211_776_220,
            instruction_limit=10**13,
            cmix_bytes=141_988_086,
        ),
        Corpus(
            name="zhwiki9",
            filename="zhwiki9",
            size_bytes=10**9,
            sha256="6645f3b50db3b9626c11320de58b42b2851de40c718a2389ca7713919cfe19e6",
            description=(
                "the first 10^9 bytes of the Chinese Wikipedia (2023-11-01 dump, plain text "
                "extracted from wiki markup, mixed Traditional/Simplified), one article per block "
                "as title, blank line, body, blank line; UTF-8, cut mid-article at the end"
            ),
            reference_bytes=297_438_792,
            reference_name="xz -9e",
            xz_bytes=297_438_792,
            instruction_limit=10**13,
            cmix_bytes=228_982_326,
        ),
        Corpus(
            name="wiki_en_zh",
            filename="wiki_en_zh.txt",
            size_bytes=312_681_089,
            sha256="db4053e0d8e1c4647d9fb64b52012c21834b23907b308fbb4fadac43c14569a2",
            description=(
                "11,527 topic-matched Wikipedia articles (plain text extracted from wiki "
                "markup): first every English article, then the Chinese article on the same "
                "topic for each, in the same order; these are independently written comparable "
                "articles, not translations; each article as title, blank line, body, blank "
                "line; UTF-8"
            ),
            # xz -9e of each half alone sums to 82,629,628: the reference gains ~nothing across
            # languages, so any cross-lingual modeling shows up directly in the score.
            reference_bytes=82_528_472,
            reference_name="xz -9e",
            xz_bytes=82_528_472,
            instruction_limit=10**13,
        ),
        Corpus(
            name="cedict",
            filename="cedict_ts.u8",
            size_bytes=9_667_667,
            sha256="11bc11d073b64637ba45804269773265f88c7e9e0ed2e09696ea3e18f7c5b50d",
            description=(
                "the CC-CEDICT Chinese-English dictionary, one entry per line as "
                "`TRADITIONAL SIMPLIFIED [pin1 yin1] /gloss 1/gloss 2/`; UTF-8"
            ),
            reference_bytes=2_791_784,
            reference_name="xz -9e",
            xz_bytes=2_791_784,
            instruction_limit=10**11,
            cmix_bytes=1_374_700,
        ),
        Corpus(
            name="plotly_min_js",
            filename="plotly.min.js",
            size_bytes=4_815_814,
            sha256="3b6e15d45dbb7fca5bd2094291e961ddc5472cd887009e6009a56dab668d721f",
            description="the minified browser bundle of plotly.js 4.1.1 (`plotly.min.js`)",
            reference_bytes=1_116_212,
            reference_name="xz -9e",
            xz_bytes=1_116_212,
            instruction_limit=10**11,
            cmix_bytes=626_302,
        ),
        Corpus(
            name="linux_headers",
            filename="linux-kernel-headers-6.13.2.tar",
            size_bytes=64_215_040,
            sha256="cbb4fd267a893f3a1d68a053ad10156caab1741774a86276f8740d4068e05f0a",
            description=(
                "a deterministic tar archive (names sorted, metadata zeroed, GNU format) of the Linux 6.13.2 "
                "kernel's include trees: every C header under include/ and arch/<arch>/include/"
            ),
            reference_bytes=9_339_236,
            reference_name="xz -9e",
            xz_bytes=9_339_236,
            instruction_limit=10**12,
        ),
        Corpus(
            name="thunderbird_log",
            filename="thunderbird.log",
            size_bytes=886_308_864,
            sha256="29847ee32db96aab25e10ddc0b7f119a7932e2a00fa23a0d1e106da6db1a1d42",
            description=(
                "syslog from the Thunderbird supercomputer at Sandia (Loghub), one line per "
                "message prefixed with an alert tag, epoch seconds, date, node and timestamp; the "
                "upstream file ends mid-line"
            ),
            reference_bytes=25_542_120,
            reference_name="xz -9e",
            xz_bytes=25_542_120,
            instruction_limit=10**13,
            cmix_bytes=4_149_638,
        ),
        Corpus(
            name="tears_of_steel",
            filename="tears_of_steel_216f_1920x800.rgb",
            size_bytes=995_328_000,
            sha256="dfc66c8681b82e13375a0e7d306fe5c29fa720f9788162c7ffed1b0bad54d388",
            description=(
                "216 consecutive frames (08800-09015, 24 fps, live action with VFX) of the graded "
                "1080p master of the open film Tears of Steel, raw with no header: each frame is "
                "1920x800 pixels of packed 8-bit RGB, rows top to bottom, 4,608,000 bytes per "
                "frame, frames back to back"
            ),
            reference_bytes=323_209_092,
            reference_name="lossless WebP",
            xz_bytes=517_555_020,
            instruction_limit=10**13,
        ),
        Corpus(
            name="eroica",
            filename="eroica.wav",
            size_bytes=833_483_192,
            sha256="4cd9299ebbd6d7b536a38f40351c5c68aef47121679c75061015dc50d15ead83",
            description=(
                "Beethoven's Symphony No. 3 'Eroica' (Musopen Symphony Orchestra, the four "
                "movements back to back, 48 min) as a WAV file: the canonical 44-byte header, then "
                "48 kHz 24-bit signed little-endian stereo PCM with L/R interleaved"
            ),
            reference_bytes=486_235_236,
            reference_name="flac -8 -e -p",
            xz_bytes=737_238_732,
            instruction_limit=10**13,
        ),
        Corpus(
            name="qwen_weights",
            filename="qwen2.5-0.5b.safetensors",
            size_bytes=988_097_824,
            sha256="88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
            description=(
                "the `model.safetensors` of the Qwen2.5-0.5B base model: an 8-byte little-endian "
                "header length, a JSON header giving each tensor's dtype, shape and byte offsets, "
                "then every tensor's bfloat16 values, little-endian and row-major"
            ),
            reference_bytes=668_318_239,
            reference_name="OpenZL -l 9",
            xz_bytes=691_908_576,
            instruction_limit=10**13,
        ),
    ]
}
