# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Static leaderboard site built from the exported records under `results/`.

Each model and corpus counts one run: the longest budget, then the best final score. Overall ranks models by the
geometric mean of their scores over every corpus with results; baselines sit among them unranked. `build` renders plain
pages from the Jinja templates in `leaderboard/` (the leaderboard, the corpora, one page per corpus and one per
model); only the pages with charts load `charts.js`, which draws them from JSON embedded in the page.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import jinja2

from compression_bench.corpora import CORPORA

REPO = "https://github.com/facebookresearch/compression_bench"
# Where the site is served; link previews need the social card's absolute URL.
URL = "https://facebookresearch.github.io/compression_bench/"
SITE = Path(__file__).parent / "leaderboard"
# Read, not imported: score.py imports wasmtime, which only the scorer extra installs.
MACHINE_VERSION = re.search(r'MACHINE_VERSION = "(.+)"', (Path(__file__).parent / "image/score.py").read_text())[1]
# Written by `compression-bench previews` from the built corpora; the site copies them as they are.
PREVIEWS = json.loads((SITE / "previews/previews.json").read_text())
CHECKPOINT_HOURS = (1, 4, 8, 12)
# Models take the CSS series slots --c1..--c8 in name order; the rest share --c-other.
SLOTS = 8
PROVIDERS = {"claude": "Anthropic", "gpt": "OpenAI", "gemini": "Google"}
# Display names of the model IDs in the records; other models show their ID.
NAMES = {
    "claude-5-1-fable": "Claude Fable 5.1",
    "claude-5-5-opus": "Claude Opus 5.5",
    "claude-5-5-sonnet": "Claude Sonnet 5.5",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-4-neon": "Gemini 4 Neon",
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-6-1-terra": "GPT-6.1 Terra",
    "gpt-6-2-astra": "GPT-6.2 Astra",
    "gpt-6-2-sol": "GPT-6.2 Sol",
}
# Records written by `compression-bench run` do not name their agent.
AGENT = "mini-SWE-agent"
# Modality and upstream source of each corpus, as pinned in build_corpora.py.
SOURCES = {
    "enwik9": ("Text", "http://mattmahoney.net/dc/textdata.html"),
    "zhwiki9": ("Text", "https://huggingface.co/datasets/wikimedia/wikipedia"),
    "wiki_en_zh": ("Text", "https://huggingface.co/datasets/impresso-project/wiki_comparable_corpus_en_de_hi_it_ko_zh"),
    "cedict": ("Text", "https://www.npmjs.com/package/cedict-json"),
    "plotly_min_js": ("Code", "https://www.npmjs.com/package/plotly.js-dist-min"),
    "linux_headers": ("Code", "https://www.kernel.org/"),
    "thunderbird_log": ("Logs", "https://huggingface.co/datasets/bolu61/loghub_2"),
    "tears_of_steel": ("Video", "https://media.xiph.org/tearsofsteel/tearsofsteel-1080-png/"),
    "eroica": ("Audio", "https://archive.org/details/musopen-dvd-in-lossless-flac-format"),
    "qwen_weights": ("Weights", "https://huggingface.co/Qwen/Qwen2.5-0.5B"),
}


def select(records: list[dict]) -> list[dict]:
    """One record per (corpus, model): the longest budget, then the best final score."""
    best: dict[tuple[str, str], dict] = {}
    for r in records:
        key = (r["final"]["corpus"], r["run"]["model_name"])
        if key not in best or (r["budget_sec"], r["final"]["reward"]) > (
            best[key]["budget_sec"],
            best[key]["final"]["reward"],
        ):
            best[key] = r
    return list(best.values())


def best_so_far(points: list[dict]) -> list[list[float | None]]:
    """[hours, million tokens, best reward so far] per point, in time order."""
    out, best = [], 0.0
    for p in sorted(points, key=lambda p: p["elapsed_sec"]):
        best = max(best, p["reward"])
        out.append([p["elapsed_sec"] / 3600, None if p["tokens"] is None else p["tokens"] / 1e6, best])
    return out


def ranked(rows: list[dict]) -> list[dict]:
    """Sort by score (unscored last); baselines sit among the models but only scored models take a rank."""
    rows.sort(key=lambda r: (r["reward"] is None, -(r["reward"] or 0), r["model"]))
    for rank, r in enumerate((r for r in rows if not r["base"] and r["reward"] is not None), 1):
        r["rank"] = rank
    return rows


def site_data(results: Path) -> dict:
    paths = sorted(results.glob("*/*.json"))
    records = select([json.loads(p.read_text()) for p in paths])
    models = sorted({r["run"]["model_name"].split("/")[-1] for r in records})
    model = {
        m: {"name": NAMES.get(m, m), "color": i if i < SLOTS else None, "provider": PROVIDERS.get(m.split("-")[0])}
        for i, m in enumerate(models)
    }
    corpora = []
    for name, corpus in CORPORA.items():
        runs = [r for r in records if r["final"]["corpus"] == name]
        rows = []
        for r in runs:
            curve, final, m = best_so_far(r["points"]), r["final"], r["run"]["model_name"].split("/")[-1]
            # Size, ratio and the timing fields are missing when the final submission is invalid.
            rows.append(
                {
                    "base": False,
                    "rank": None,
                    "model": m,
                    **model[m],
                    "agent": r["run"].get("agent", AGENT),
                    "reward": final["reward"],
                    "valid": final["valid"] == 1.0,
                    "module_bytes": final.get("module_bytes"),
                    "ratio": final.get("compression_ratio"),
                    "bpc": final.get("bits_per_char"),
                    "instructions": final.get("instructions"),
                    "instruction_limit": r["run"]["instruction_limit"],
                    "seconds": final.get("seconds"),
                    "tokens": r["total_tokens"],
                    "calls": None if r["calls"] is None else len(r["calls"]),
                    "budget_h": r["budget_sec"] / 3600,
                    "at": [
                        max((b for t, _, b in curve if t <= h), default=0.0) if h * 3600 <= r["budget_sec"] else None
                        for h in CHECKPOINT_HOURS
                    ],
                    "curve": curve,
                }
            )
        # Baselines are raw streams with no decoder.
        baselines = [(corpus.reference_name, corpus.reference_bytes)]
        baselines += [("cmix v21", corpus.cmix_bytes)] if corpus.cmix_bytes else []
        rows += [
            {
                "base": True,
                "rank": None,
                "model": n,
                "name": n,
                "reward": corpus.reference_bytes / b,
                "module_bytes": b,
                "ratio": corpus.size_bytes / b,
                "bpc": 8 * b / corpus.size_bytes,
            }
            for n, b in baselines
        ]
        modality, source = SOURCES[name]
        corpora.append(
            dataclasses.asdict(corpus)
            | {
                "modality": modality,
                "source": source,
                "cmix": corpus.reference_bytes / corpus.cmix_bytes if corpus.cmix_bytes else None,
                "models": len(runs),
                "rows": ranked(rows),
                "preview": PREVIEWS[name],
            }
        )

    active = [c for c in corpora if c["models"]]
    by_model: dict[str, dict[str, dict]] = {}
    for c in active:
        for r in c["rows"]:
            if not r["base"]:
                by_model.setdefault(r["model"], {})[c["name"]] = r
    overall = [
        {
            "base": False,
            "rank": None,
            "model": m,
            **model[m],
            "agent": next(iter(runs.values()))["agent"],
            "runs": [(c, runs[c["name"]]) for c in active if c["name"] in runs],
            "scores": [runs[c["name"]]["reward"] if c["name"] in runs else None for c in active],
            "tokens": sum(r["tokens"] or 0 for r in runs.values()),
            "calls": sum(r["calls"] or 0 for r in runs.values()),
            "budget": "/".join(f"{h:g}h" for h in sorted({r["budget_h"] for r in runs.values()})),
        }
        for m, runs in by_model.items()
    ]
    references = {c["reference_name"] for c in active}
    reference = references.pop() if len(references) == 1 else "Reference codecs"
    overall.append({"base": True, "rank": None, "model": reference, "name": reference, "scores": [1.0] * len(active)})
    # cmix joins the overall ranking only once it is measured on every corpus there.
    if all(c["cmix"] for c in active):
        cmix = [c["cmix"] for c in active]
        overall.append({"base": True, "rank": None, "model": "cmix v21", "name": "cmix v21", "scores": cmix})
    for r in overall:
        r["reward"] = math.prod(r["scores"]) ** (1 / len(active)) if None not in r["scores"] else None
    return {
        "machine": MACHINE_VERSION,
        "repo": REPO,
        "url": URL,
        "generated": f"{datetime.date.today():%B %-d, %Y}",
        "year": datetime.date.today().year,
        "files": len(paths),
        "hours": CHECKPOINT_HOURS,
        "active": [c["name"] for c in active],
        "corpora": corpora,
        "overall": ranked(overall),
    }


def build(results: Path, out: Path) -> list[Path]:
    data = site_data(results)

    def series(rows: list[dict]) -> list[dict]:
        keys = ("model", "name", "color", "reward", "curve")
        return [{k: r[k] for k in keys} for r in rows if not r["base"]]

    def chart(c: dict) -> dict:
        return {"name": c["name"], "reference": c["reference_name"], "cmix": c["cmix"], "series": series(c["rows"])}

    models = [r for r in data["overall"] if not r["base"]]
    pages = {
        "index.html": ("index.html", {}),
        "corpora.html": ("corpora.html", {}),
        **{f"corpora/{c['name']}.html": ("corpus.html", {"c": c, "chart": chart(c)}) for c in data["corpora"]},
        **{
            f"models/{r['model']}.html": (
                "model.html",
                {
                    "m": r,
                    "chart": {
                        "panels": [
                            {
                                **series([run])[0],
                                "corpus": c["name"],
                                "reference": c["reference_name"],
                                "cmix": c["cmix"],
                            }
                            for c, run in r["runs"]
                        ],
                    },
                },
            )
            for r in models
        },
    }
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(SITE), autoescape=True, undefined=jinja2.StrictUndefined)
    env.filters["size"] = lambda b: (
        f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.1f} kB"
    )
    env.filters["si"] = lambda v: next(
        f"{v / d:.3g}{u}" for d, u in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k"), (1, "")) if v >= d or d == 1
    )
    env.filters["x"] = lambda v: f"{v:.3f}×"
    env.filters["prose"] = lambda s: (s[:1].upper() + s[1:]).replace("`", "").replace("10^9", "10⁹")
    assets = {f: hashlib.sha256((SITE / f).read_bytes()).hexdigest()[:10] for f in ("style.css", "charts.js")}
    (out / "previews").mkdir(parents=True, exist_ok=True)
    for f in [*assets, "og.png", "favicon.svg"]:
        shutil.copy(SITE / f, out / f)
    media = [
        shutil.copy(SITE / "previews" / p[k], out / "previews")
        for p in PREVIEWS.values()
        for k in ("image", "video", "audio")
        if k in p
    ]
    for path, (template, context) in pages.items():
        (out / path).parent.mkdir(exist_ok=True)
        root = "../" * path.count("/")
        (out / path).write_text(env.get_template(template).render(data=data, assets=assets, root=root, **context))
    return [*(out / p for p in pages), *(out / f for f in [*assets, "og.png", "favicon.svg"]), *map(Path, media)]
