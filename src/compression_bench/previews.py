# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One preview per corpus for the leaderboard site: an image for video, audio and weights, an excerpt for text.

`compression-bench previews --corpora corpora/` reads the built corpora and rewrites `leaderboard/previews/`: a
WebP per media corpus, a clip of the video and of the audio, and `previews.json`, which holds each corpus's excerpt or
file names with its caption and attribution. The site build copies these files as they are, so it needs neither the
corpora nor Pillow. Generating them needs the corpora extra (Pillow, soundfile and numpy) and ffmpeg.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import tarfile
from pathlib import Path

from compression_bench.corpora import CORPORA

OUT = Path(__file__).parent / "leaderboard" / "previews"
W, H = 960, 400
# Colormaps run from the site's dark surface through its accent (positive) or bronze (negative).
BLUE = [(0, (11, 13, 18)), (0.4, (30, 58, 138)), (0.7, (37, 99, 235)), (0.9, (110, 168, 254)), (1, (240, 246, 255))]
ORANGE = [(0, (11, 13, 18)), (0.5, (194, 65, 12)), (1, (253, 186, 116))]
FRAME = 108  # of tears_of_steel's 216 frames: source frame 08908, the robot-hand VFX shot
SECONDS = 12  # of eroica's opening: the two E-flat chords, then the cellos' theme
TENSOR, ROWS, COLS = "model.layers.0.self_attn.k_proj.weight", 128, 320


def _ramp(t, stops):
    import numpy as np

    t = np.nan_to_num(np.clip(t, 0, 1))
    pos = np.array([p for p, _ in stops])
    cols = np.array([c for _, c in stops], dtype=float)
    return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], -1).astype(np.uint8)


def _frame(path: Path):
    import numpy as np
    from PIL import Image

    frames = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 800, 1920, 3)
    return Image.fromarray(np.asarray(frames[FRAME])).resize((W, H), Image.LANCZOS)


def _spectrogram(path: Path):
    """Log-frequency spectrogram (55 Hz to 7 kHz) of the first SECONDS of the recording."""
    import numpy as np
    import soundfile as sf
    from PIL import Image

    n = 8192
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        audio = f.read(SECONDS * sr + n, dtype="float32", always_2d=True).mean(1)
    window = np.hanning(n)
    bins = np.searchsorted(np.fft.rfftfreq(n, 1 / sr), np.geomspace(55, 7000, H + 1))
    lo, hi = bins[:-1], np.maximum(bins[1:], bins[:-1] + 1)
    hop = (len(audio) - n) / W
    spec = np.empty((H, W))
    for x in range(W):
        s = int(x * hop)
        power = np.concatenate([[0], np.cumsum(np.abs(np.fft.rfft(audio[s : s + n] * window)) ** 2)])
        spec[:, x] = (power[hi] - power[lo]) / (hi - lo)
    db = 10 * np.log10(spec + 1e-12)
    t = np.clip((db - np.percentile(db, 35)) / (np.percentile(db, 99.8) - np.percentile(db, 35)), 0, 1)
    return Image.fromarray(_ramp(t[::-1] ** 1.2, BLUE))


def _weights(path: Path):
    """The top-left ROWS x COLS of one bfloat16 matrix, one pixel per weight: blue positive, orange negative."""
    import numpy as np
    from PIL import Image

    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(length))[TENSOR]
    a, b = meta["data_offsets"]
    raw = np.memmap(path, dtype="<u2", mode="r", offset=8 + length + a, shape=((b - a) // 2,))
    w = (np.asarray(raw).astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])[:ROWS, :COLS]
    t = np.clip(w / np.percentile(np.abs(w), 99), -1, 1)
    img = np.where((t < 0)[..., None], _ramp(-t, ORANGE), _ramp(t, BLUE))
    return Image.fromarray(img)


def _clean(data: bytes, lines: int) -> str:
    text = data.decode("utf-8", errors="ignore")
    text = re.sub(r"[^\S\n ]", " ", re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text))
    return "\n".join(text.split("\n")[:lines]).rstrip()


def _excerpt(name: str, path: Path) -> str:
    if name == "linux_headers":
        with tarfile.open(path) as tar:
            return _clean(tar.extractfile("linux-6.13.2/include/linux/list.h").read(), 16)
    if name in ("wiki_en_zh", "plotly_min_js"):
        data = path.read_bytes()
        if name == "plotly_min_js":
            mid = data.index(b";", len(data) * 2 // 5) + 1
            return _clean(data[mid : mid + 1100], 1)
        # The Chinese half starts at the first title made only of CJK ideographs, the first English article's twin.
        zh = re.search(rb"\n\n(?:[\xe4-\xe9][\x80-\xbf]{2}){2,20}\n\n", data).start() + 2
        return _clean(data[:260], 3) + "\n…\n" + _clean(data[zh : zh + 400], 4)
    with path.open("rb") as f:
        head = f.read(1 << 16)
    if name == "enwik9":
        start = head.rindex(b"<page>", 0, head.index(b"<title>Anarchism</title>"))
        return _clean(head[start : start + 1400], 14)
    return _clean(head[:1600], 12)


CAPTIONS = {
    "enwik9": "The start of the first article, Anarchism, as XML and wiki markup. English Wikipedia, CC BY-SA.",
    "zhwiki9": "The start of the first article, 数学 (mathematics). Chinese Wikipedia, CC BY-SA.",
    "wiki_en_zh": "The first English article and, from the second half of the file, the Chinese article on the same "
    "topic. Wikipedia, CC BY-SA.",
    "cedict": "The first entries. CC-CEDICT, CC BY-SA 4.0.",
    "plotly_min_js": "A slice from the middle of the bundle. plotly.js, MIT license.",
    "linux_headers": "The top of include/linux/list.h inside the archive. Linux kernel, GPL-2.0.",
    "thunderbird_log": "The first lines of the log, cut at the edge. Thunderbird logs via Loghub.",
    "tears_of_steel": "All 216 frames, 9 seconds at 24 fps; the still is frame 108 (source frame 08908). Tears of "
    "Steel, © Blender Foundation | mango.blender.org, CC BY 3.0.",
    "eroica": f"Spectrogram of the first {SECONDS} seconds, 55 Hz to 7 kHz on a log scale: the two E-flat chords, "
    "then the cellos' theme. Musopen, public domain.",
    "qwen_weights": f"Layer 0's key projection, the first {ROWS} rows by {COLS} columns; blue is positive, orange "
    "negative. Qwen2.5-0.5B, Apache 2.0.",
}
ALTS = {
    "tears_of_steel": "A film shot: a man holds a robotic hand to his face in front of a street with a pink "
    "holographic sign.",
    "eroica": "A spectrogram: two bright vertical chord strikes, then horizontal harmonic lines of a melody.",
    "qwen_weights": "A heatmap of a weight matrix with horizontal bands of strong positive and negative values.",
}
IMAGES = {"tears_of_steel": _frame, "eroica": _spectrogram, "qwen_weights": _weights}
WRAP = {"enwik9", "zhwiki9", "wiki_en_zh", "plotly_min_js"}
# Clips the site plays, as ffmpeg input and output options: all 9 s of the video, and the spectrogram's span of audio.
CLIPS = {
    "tears_of_steel": ("video", "mp4", ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x800", "-r", "24"], [
        "-vf", f"scale={W}:{H}:flags=lanczos", "-c:v", "libx264", "-crf", "28", "-preset", "veryslow",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]),
    "eroica": ("audio", "mp3", [], ["-t", str(SECONDS), "-c:a", "libmp3lame", "-b:a", "96k"]),
}  # fmt: skip


def build(corpora: Path, out: Path = OUT) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    previews, written = {}, []
    for name, corpus in CORPORA.items():
        path = corpora / corpus.filename
        entry = {"caption": CAPTIONS[name]}
        if name in IMAGES:
            img = out / f"{name}.webp"
            IMAGES[name](path).save(img, quality=82, method=6, lossless=name == "qwen_weights")
            written.append(img)
            entry |= {"image": img.name, "alt": ALTS[name], "pixelated": name == "qwen_weights"}
            if name in CLIPS:
                kind, ext, before, after = CLIPS[name]
                clip = out / f"{name}.{ext}"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *before, "-i", path, *after, clip], check=True)
                written.append(clip)
                entry[kind] = clip.name
        else:
            entry |= {"text": _excerpt(name, path), "wrap": name in WRAP}
        previews[name] = entry
    (out / "previews.json").write_text(json.dumps(previews, ensure_ascii=False, indent=1) + "\n")
    return [*written, out / "previews.json"]
