# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Fetch the pinned upstream downloads and derive the compression_bench corpora from them.

`download` fetches every file in `DOWNLOADS` that is not already under `--downloads`; `build` rebuilds each corpus
byte-for-byte from them and checks it against the sha256 pinned in `compression_bench.corpora.CORPORA`, so a wrong
or changed download shows up as a mismatch. Corpus bytes never go into source control.

Needs pyarrow (zhwiki, wiki_en_zh), Pillow (tears_of_steel) and soundfile (eroica): install the `corpora` extra and
run `compression-bench download --downloads DIR`, then `compression-bench build-corpora --downloads DIR --out DIR`.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import shutil
import struct
import tarfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

from compression_bench.corpora import (
    CORPORA,
)

ZHWIKI_BYTES = 10**9
TOS_FRAMES = range(8800, 9016)
HF = "https://huggingface.co"
EROICA = "https://archive.org/{}/musopen-dvd-in-lossless-flac-format"

# Path under --downloads -> pinned upstream URL, per corpus. Hugging Face files are pinned to a revision.
DOWNLOADS: dict[str, dict[str, str]] = {
    # The Hutter Prize distribution.
    "enwik9": {"enwik9.zip": "http://mattmahoney.net/dc/enwik9.zip"},
    "zhwiki9": {
        f"zhwiki/train-0000{i}-of-00006.parquet": f"{HF}/datasets/wikimedia/wikipedia/resolve/"
        f"b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh/train-0000{i}-of-00006.parquet"
        for i in range(6)
    },
    "wiki_en_zh": {
        f"wiki_comparable/{lang}-00000-of-00001.parquet": f"{HF}/datasets/impresso-project/"
        "wiki_comparable_corpus_en_de_hi_it_ko_zh/resolve/9231139bbe8816d37dc4b5460ab128ef6a747385/"
        f"data/{lang}-00000-of-00001.parquet"
        for lang in ("en", "zh")
    },
    "cedict": {
        "npm/cedict-json-1.3.20251213.tgz": "https://registry.npmjs.org/cedict-json/-/cedict-json-1.3.20251213.tgz"
    },
    "linux_headers": {"linux-6.13.2.tar.xz": "https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.13.2.tar.xz"},
    "plotly_min_js": {
        "npm/plotly.js-dist-min-4.1.1.tgz": "https://registry.npmjs.org/plotly.js-dist-min/-/plotly.js-dist-min-4.1.1.tgz"
    },
    "thunderbird_log": {
        "loghub/thunderbird.txt": f"{HF}/datasets/bolu61/loghub_2/resolve/"
        "4a98d3eb30522891b340609d17fa34709a1d44d2/data/thunderbird.txt"
    },
    # CC-BY 3.0.
    "tears_of_steel": {
        f"tos/graded_edit_final_{i:05d}.png": "https://media.xiph.org/tearsofsteel/tearsofsteel-1080-png/"
        f"graded_edit_final_{i:05d}.png"
        for i in TOS_FRAMES
    },
    "qwen_weights": {
        "qwen2.5-0.5b/model.safetensors": f"{HF}/Qwen/Qwen2.5-0.5B/resolve/"
        "060db6499f32faf8b98477b0a26969ef7d8b9987/model.safetensors"
    },
}


def _eroica_downloads() -> dict[str, str]:
    """The four movements in `Beethoven - Symphony No 3 Eroica/` (public domain), in name order, as 1..4.flac."""
    files = json.load(urllib.request.urlopen(EROICA.format("metadata")))["files"]
    names = sorted(f["name"] for f in files if f["name"].startswith("Beethoven - Symphony No 3 Eroica/"))
    return {
        f"eroica/{i}.flac": f"{EROICA.format('download')}/{urllib.parse.quote(n)}"
        for i, n in enumerate((n for n in names if n.endswith(".flac")), 1)
    }


def _enwik9(downloads: str) -> Iterator[bytes]:
    with (
        zipfile.ZipFile(os.path.join(downloads, "enwik9.zip")) as z,
        z.open("enwik9") as f,
    ):
        yield from iter(lambda: f.read(1 << 24), b"")


def _file(name: str) -> Callable[[str], Iterator[bytes]]:
    def read(downloads: str) -> Iterator[bytes]:
        with open(os.path.join(downloads, name), "rb") as f:
            yield from iter(lambda: f.read(1 << 24), b"")

    return read


def _npm_member(tgz: str, member: str) -> Callable[[str], Iterator[bytes]]:
    def read(downloads: str) -> Iterator[bytes]:
        with tarfile.open(os.path.join(downloads, "npm", tgz)) as t:
            f = t.extractfile(member)
            assert f is not None
            yield f.read()

    return read


def _zhwiki9(downloads: str) -> Iterator[bytes]:
    """Articles in shard/row order as `title\\n\\ntext\\n\\n`, cut at exactly 10^9 bytes."""
    import pyarrow.parquet as pq

    left = ZHWIKI_BYTES
    for shard in sorted(glob.glob(os.path.join(downloads, "zhwiki", "*.parquet"))):
        for batch in pq.ParquetFile(shard).iter_batches(columns=["title", "text"]):
            for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
                chunk = f"{title}\n\n{text}\n\n".encode()[:left]
                left -= len(chunk)
                yield chunk
                if left == 0:
                    return
    raise ValueError(f"zhwiki shards ran out {left} bytes short of {ZHWIKI_BYTES}")


def _wiki_en_zh(downloads: str) -> Iterator[bytes]:
    """Every English article as `title\\n\\ntext\\n\\n` in row order, then the aligned Chinese ones.

    The Chinese article at each position is a topic-matched (comparable) article, not a translation.
    """
    import pyarrow.parquet as pq

    for lang in ("en", "zh"):
        path = os.path.join(downloads, "wiki_comparable", f"{lang}-00000-of-00001.parquet")
        table = pq.read_table(path, columns=["title", "text"])
        for title, text in zip(table["title"].to_pylist(), table["text"].to_pylist()):
            yield f"{title}\n\n{text}\n\n".encode()


def _cedict(downloads: str) -> Iterator[bytes]:
    """CC-CEDICT entries in the upstream `cedict_ts.u8` line format, in the package's order."""
    with tarfile.open(os.path.join(downloads, "npm", "cedict-json-1.3.20251213.tgz")) as t:
        f = t.extractfile("package/cedict.json")
        assert f is not None
        entries = json.load(f)
    yield "".join(
        f"{e['traditional']} {e['simplified']} [{e['pinyin']}] /{'/'.join(e['english'])}/\n" for e in entries
    ).encode()


def _linux_headers(downloads: str) -> Iterator[bytes]:
    """The kernel's include trees, every regular `*.h` under `include/` and `arch/<arch>/include/` of the 6.13.2
    release, as a tar: names sorted, metadata zeroed, GNU format. (All headers would be 650 MB, three quarters of it
    generated AMD GPU register tables.)"""

    def include_tree(name: str) -> bool:
        p = name.split("/")
        return p[1] == "include" or (p[1] == "arch" and len(p) > 4 and p[3] == "include")

    with tarfile.open(os.path.join(downloads, "linux-6.13.2.tar.xz")) as src:
        headers = {
            m.name: src.extractfile(m).read()
            for m in src
            if m.isreg() and m.name.endswith(".h") and include_tree(m.name)
        }
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name in sorted(headers):
            info = tarfile.TarInfo(name)
            info.size = len(headers[name])
            t.addfile(info, io.BytesIO(headers[name]))
    yield out.getvalue()


def _tears_of_steel(downloads: str) -> Iterator[bytes]:
    """216 consecutive 1920x800 frames as packed 8-bit RGB, row-major, frame after frame."""
    from PIL import Image

    for i in TOS_FRAMES:
        path = os.path.join(downloads, "tos", f"graded_edit_final_{i:05d}.png")
        with Image.open(path) as im:
            assert im.mode == "RGB" and im.size == (1920, 800), path
            yield im.tobytes()


def _eroica(downloads: str) -> Iterator[bytes]:
    """The four movements as one 48 kHz 24-bit stereo PCM WAV with the canonical 44-byte header."""
    import soundfile

    pcm = []
    for i in range(1, 5):
        # libsndfile returns 24-bit samples in the high bytes of an int32.
        samples, rate = soundfile.read(os.path.join(downloads, "eroica", f"{i}.flac"), dtype="int32")
        assert rate == 48000 and samples.shape[1] == 2
        pcm.append(samples.view("u1").reshape(-1, 4)[:, 1:].tobytes())
    size = sum(map(len, pcm))
    yield (
        b"RIFF"
        + struct.pack("<I", 36 + size)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 2, 48000, 48000 * 6, 6, 24)
        + b"data"
        + struct.pack("<I", size)
    )
    yield from pcm


_BUILDERS: dict[str, Callable[[str], Iterator[bytes]]] = {
    "enwik9": _enwik9,
    "zhwiki9": _zhwiki9,
    "wiki_en_zh": _wiki_en_zh,
    "cedict": _cedict,
    "plotly_min_js": _npm_member("plotly.js-dist-min-4.1.1.tgz", "package/plotly.min.js"),
    "linux_headers": _linux_headers,
    "thunderbird_log": _file(os.path.join("loghub", "thunderbird.txt")),
    "tears_of_steel": _tears_of_steel,
    "eroica": _eroica,
    "qwen_weights": _file(os.path.join("qwen2.5-0.5b", "model.safetensors")),
}


def build(downloads: str, out: str, only: list[str] | None = None) -> bool:
    os.makedirs(out, exist_ok=True)
    ok = True
    for corpus in CORPORA.values():
        if only and corpus.name not in only:
            continue
        path = os.path.join(out, corpus.filename)
        digest, size = hashlib.sha256(), 0
        with open(path + ".tmp", "wb") as f:
            for chunk in _BUILDERS[corpus.name](downloads):
                digest.update(chunk)
                size += len(chunk)
                f.write(chunk)
        match = digest.hexdigest() == corpus.sha256 and size == corpus.size_bytes
        print(f"{corpus.name}: {size} bytes sha256={digest.hexdigest()} {'OK' if match else 'MISMATCH'}")
        if match:
            shutil.move(path + ".tmp", path)
        ok &= match
    return ok


def download(downloads: str, only: list[str] | None = None) -> None:
    """Fetch every pinned upstream file of the selected corpora that is not already under `downloads`."""
    for name in only or CORPORA:
        for rel, url in (_eroica_downloads() if name == "eroica" else DOWNLOADS[name]).items():
            path = Path(downloads, rel)
            if path.exists():
                continue
            print(f"{name}: {url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 24)
            tmp.rename(path)
