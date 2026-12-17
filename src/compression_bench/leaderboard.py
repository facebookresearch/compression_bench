# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Static leaderboard site built from the exported records under `results/`.

Each entry (a model, or a model at a reasoning effort it asked for) and corpus counts one run: the longest budget,
then the best final score. A score is the compression ratio,
corpus bytes / compressed bytes. Overall ranks models by the harmonic mean of their scores over every corpus with results;
baselines sit among them unranked. `build` renders plain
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

from compression_bench.corpora import CORPORA, Corpus

REPO = "https://github.com/facebookresearch/compression_bench"
# Where the site is served; link previews need the social card's absolute URL.
URL = "https://facebookresearch.github.io/compression_bench/"
# The team page, in author order; its citation lists the same people.
TEAM = [
    ("Bram Wasti", "Meta FAIR"),
    ("Sida Wang", "Meta FAIR"),
    ("Ofir Press", "Meta FAIR"),
    ("Jacob Kahn", "Meta FAIR"),
    ("Xian Li", "Meta FAIR"),
    ("Taco Cohen", "Meta FAIR"),
    ("Kilian Lieret", "Meta FAIR"),
]
CONTACT = "bwasti@meta.com"
SITE = Path(__file__).parent / "leaderboard"
# Read, not imported: score.py imports wasmtime, which only the scorer extra installs.
MACHINE_VERSION = re.search(r'MACHINE_VERSION = "(.+)"', (Path(__file__).parent / "image/score.py").read_text())[1]
# Written by `compression-bench previews` from the built corpora; the site copies them as they are.
PREVIEWS = json.loads((SITE / "previews/previews.json").read_text())
# Original badges drawn over the text excerpts, hinting at each file's source; inlined without their license comment.
BADGES = {p.stem: re.sub(r"<!--.*?-->\s*", "", p.read_text(), flags=re.S) for p in (SITE / "badges").glob("*.svg")}
CHECKPOINT_HOURS = (1, 4, 8, 12)
# CSS series slot (--c1..--c8) of each current model, fixed so a new model repaints no other; superseded models and
# models not listed share --c-other.
COLORS = {
    "claude-5-2-fable": 0,
    "claude-5-5-opus": 1,
    "claude-5-5-sonnet": 2,
    "gemini-4-neon": 3,
    "gemini-4-carbon": 4,
    "gpt-6-2-astra": 5,
    "gpt-6-2-sol": 6,
    "Kimi-K3.1-Pro": 7,
}
# Earlier generations of a current model line. The short list leaves them out, along with every thinking level of a
# current model but its best.
SUPERSEDED = {"claude-5-1-fable", "gpt-6-astra", "gpt-6-luna", "gpt-6-1-terra"}
PROVIDERS = {"claude": "Anthropic", "gpt": "OpenAI", "gemini": "Google", "Kimi": "Moonshot AI", "DeepSeek": "DeepSeek"}
# Display names of the model IDs in the records; other models show their ID.
NAMES = {
    "claude-5-1-fable": "Claude Fable 5.1",
    "claude-5-2-fable": "Claude Fable 5.2",
    "claude-5-5-opus": "Claude Opus 5.5",
    "claude-5-5-sonnet": "Claude Sonnet 5.5",
    "DeepSeek-V4.1-Flash-1214": "DeepSeek V4.1 Flash",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-4-neon": "Gemini 4 Neon",
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-6-1-terra": "GPT-6.1 Terra",
    "gpt-6-2-astra": "GPT-6.2 Astra",
    "gpt-6-2-sol": "GPT-6.2 Sol",
    "Kimi-K3.1-Pro": "Kimi K3.1 Pro",
}
# Each modality's bucket in the breakdown of the benchmark; every file has equal weight, so a bucket's share is its count.
BUCKETS = {
    "Text": "Text",
    "Code": "Code and logs",
    "Logs": "Code and logs",
    "Video": "Audio and video",
    "Audio": "Audio and video",
    "Weights": "Model weights",
}
# Records written by `compression-bench run` do not name their agent.
AGENT = "mini-SWE-agent"
# Reasoning effort of a run that asks for none: its API's default, as the API reports it; Claude and Gemini report none.
DEFAULT_THINKING = {"gpt": "medium"}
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


def entry(run: dict) -> tuple[str, str, str | None, str]:
    """(entry, model ID, reasoning effort the run asked for, context handling). A run that asks for an effort competes
    as its own entry, `<model>-<effort>`, like another version of the model, and so does a run that compacts its
    context, `<model>[-<effort>]-compaction`. Responses and Messages API runs pass `reasoning`, chat completions runs
    `reasoning_effort`; runs from before compaction name no `context_strategy` and truncate."""
    kw = run.get("model_kwargs") or {}
    m, e = run["model_name"].split("/")[-1], kw.get("reasoning", {}).get("effort") or kw.get("reasoning_effort")
    c = "compaction" if run.get("context_strategy") == "compact" else "truncation"
    k = f"{m}-{e}" if e else m
    return (f"{k}-compaction" if c == "compaction" else k), m, e, c


def select(records: list[dict]) -> list[dict]:
    """One record per (corpus, entry): the longest budget, then the best final score."""
    best: dict[tuple[str, str], dict] = {}
    for r in records:
        key = (r["final"]["corpus"], entry(r["run"])[0])
        if key not in best or (r["budget_sec"], r["final"]["reward"]) > (
            best[key]["budget_sec"],
            best[key]["final"]["reward"],
        ):
            best[key] = r
    return list(best.values())


def best_so_far(points: list[dict], scale: float) -> list[list[float | None]]:
    """[hours, million tokens, best score so far] per point, in time order; `scale` turns a reward into a score."""
    out, best = [], 0.0
    for p in sorted(points, key=lambda p: p["elapsed_sec"]):
        best = max(best, p["reward"] * scale)
        out.append([p["elapsed_sec"] / 3600, None if p["tokens"] is None else p["tokens"] / 1e6, best])
    return out


def harmonic(scores: list[float]) -> float:
    """One over the mean fraction of each file kept; an invalid run scores 0 and zeroes it."""
    return 0.0 if 0 in scores else len(scores) / sum(1 / s for s in scores)


def aggregate(curves: list[list[list]]) -> list[list[float | None]]:
    """The overall curve from per-corpus best-so-far curves, all run at once: [hours, million tokens summed over the
    corpora, harmonic mean of the best scores so far], 0 until every corpus has a point. Only the points where the
    score changes, and the last, are kept."""
    latest: list[list | None] = [None] * len(curves)
    full = []
    for i, p in sorted(((i, p) for i, c in enumerate(curves) for p in c), key=lambda e: e[1][0]):
        latest[i] = p
        tokens = None if any(q and q[1] is None for q in latest) else sum(q[1] for q in latest if q)
        score = 0.0 if None in latest else harmonic([q[2] for q in latest])
        point = [round(p[0], 4), tokens if tokens is None else round(tokens, 3), float(f"{score:.5g}")]
        if full and full[-1][0] == point[0]:
            full[-1] = point
        else:
            full.append(point)
    return [p for k, p in enumerate(full) if k in (0, len(full) - 1) or p[2] != full[k - 1][2]]


# The site names a baseline run as a command line by its tool, and shows the command beside it.
TOOLS = {"xz -9e": "XZ Utils", "flac -8 -e -p": "FLAC", "OpenZL -l 9": "OpenZL"}


def baselines(corpus: Corpus, results: Path) -> list[dict]:
    """Unranked comparisons, separate from the reference used to compute agent rewards."""
    sizes = [("xz -9e", corpus.xz_bytes)]
    sizes += [(corpus.reference_name, corpus.reference_bytes)] if corpus.reference_name != "xz -9e" else []
    sizes += [("cmix v21", corpus.cmix_bytes)] if corpus.cmix_bytes else []
    for path in sorted((results / corpus.name / "baselines").glob("*.json")):
        record = json.loads(path.read_text())
        score = record["score"]
        if (
            score["machine_version"] != MACHINE_VERSION
            or not score["valid"]
            or not score["correct"]
            or score["prefix"] is not None
            or score["output_sha256"] != corpus.sha256
            or score["mismatched_bytes"] != 0
            or score["output_bytes"] != corpus.size_bytes
            or score["instruction_limit"] != corpus.instruction_limit
            or score["instructions"] > corpus.instruction_limit
            or score["max_memory_bytes"] > 10**10
        ):
            raise ValueError(f"Invalid baseline score in {path}")
        sizes.append((record["name"], score["module_bytes"]))
    return [
        {"name": TOOLS.get(n, n), "command": n if n in TOOLS else None, "bytes": b, "score": corpus.size_bytes / b}
        for n, b in sizes
    ]


def ranked(rows: list[dict]) -> list[dict]:
    """Sort by score (unscored last); baselines sit among the models but only scored models take a rank."""
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), r["model"]))
    for rank, r in enumerate((r for r in rows if not r["base"] and r["score"] is not None), 1):
        r["rank"] = rank
    return rows


def short_list(rows: list[dict]) -> list[dict]:
    """Mark the rows of the short list, `latest`: each current model at its best thinking level and context handling,
    where a score over every corpus beats a partial one. Baselines stay on it."""
    best: dict[str, dict] = {}
    for r in rows:
        if not r["base"] and r["model_id"] not in SUPERSEDED:
            b = best.setdefault(r["model_id"], r)
            if (r["score"] is not None, r["score"] or 0) > (b["score"] is not None, b["score"] or 0):
                best[r["model_id"]] = r
    for r in rows:
        r["latest"] = r["base"] or best.get(r["model_id"]) is r
    return rows


def site_data(results: Path) -> dict:
    paths = sorted(results.glob("*/*.json"))
    records = select([json.loads(p.read_text()) for p in paths])
    model = {}
    for k, m, e, c in sorted({entry(r["run"]) for r in records}):
        tags = [t for t in (e, c) if t not in (None, "truncation")]
        model[k] = {
            "model_id": m,
            "name": NAMES.get(m, m) + (f" ({', '.join(tags)})" if tags else ""),
            # A thinking level or compaction keeps its model's color and draws dashed.
            "color": COLORS.get(m),
            "dash": bool(tags),
            "provider": PROVIDERS.get(m.split("-")[0]),
            "thinking": e or DEFAULT_THINKING.get(m.split("-")[0], "default"),
            "context": c,
        }
    corpora = []
    for name, corpus in CORPORA.items():
        runs = [r for r in records if r["final"]["corpus"] == name]
        # Records keep the reward a run saw, reference bytes / module bytes; this turns it into the compression ratio.
        scale = corpus.size_bytes / corpus.reference_bytes
        rows = []
        for r in runs:
            curve, final, m = best_so_far(r["points"], scale), r["final"], entry(r["run"])[0]
            # Size, bpb and the timing fields are missing when the final submission is invalid; it scores 0.
            rows.append(
                {
                    "base": False,
                    "rank": None,
                    "model": m,
                    **model[m],
                    "agent": r["run"].get("agent", f"{AGENT} ({model[m]['context']})"),
                    "score": final["reward"] * scale,
                    "valid": final["valid"] == 1.0,
                    "module_bytes": final.get("module_bytes"),
                    "bpb": final.get("bits_per_char"),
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
        bases = baselines(corpus, results)
        rows += [
            {
                "base": True,
                "rank": None,
                "model": b["name"],
                "name": b["name"],
                "note": b["command"],
                "score": b["score"],
                "module_bytes": b["bytes"],
                "bpb": 8 * b["bytes"] / corpus.size_bytes,
            }
            for b in bases
        ]
        modality, source = SOURCES[name]
        corpora.append(
            dataclasses.asdict(corpus)
            | {
                "modality": modality,
                "bucket": re.sub(r"\W+", "-", BUCKETS[modality].lower()),
                "source": source,
                "baselines": bases,
                "models": len(runs),
                "rows": short_list(ranked(rows)),
                "preview": PREVIEWS[name] | ({"badge": BADGES[name]} if name in BADGES else {}),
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
            "scores": [runs[c["name"]]["score"] if c["name"] in runs else None for c in active],
            "tokens": sum(r["tokens"] or 0 for r in runs.values()),
            "calls": sum(r["calls"] or 0 for r in runs.values()),
            "budget": "/".join(f"{h:g}h" for h in sorted({r["budget_h"] for r in runs.values()})),
            "curve": aggregate([runs[c["name"]]["curve"] for c in active]) if len(runs) == len(active) else None,
        }
        for m, runs in by_model.items()
    ]
    # xz is the one baseline measured on every corpus; cmix joins it once it is measured on every corpus here too.
    notes = {
        "XZ Utils": "General-purpose compressor, run on every file",
        "cmix v21": "State-of-the-art research compressor",
    }
    for name, note in notes.items():
        scores = [next((b["score"] for b in c["baselines"] if b["name"] == name), None) for c in active]
        if None not in scores:
            overall.append({"base": True, "rank": None, "model": name, "name": name, "note": note, "scores": scores})
    for r in overall:
        r["score"] = None if None in r["scores"] else harmonic(r["scores"])
    buckets: dict[str, list[dict]] = {}
    for c in corpora:
        buckets.setdefault(BUCKETS[c["modality"]], []).append(c)
    return {
        "machine": MACHINE_VERSION,
        "agent": AGENT,
        "repo": REPO,
        "url": URL,
        "team": TEAM,
        "contact": CONTACT,
        "generated": f"{datetime.date.today():%B %-d, %Y}",
        "year": datetime.date.today().year,
        "files": len(paths),
        "hours": CHECKPOINT_HOURS,
        "active": [c["name"] for c in active],
        "corpora": corpora,
        "buckets": [
            {"name": b, "key": cs[0]["bucket"], "files": [c["name"] for c in cs], "share": len(cs) / len(corpora)}
            for b, cs in buckets.items()
        ],
        "overall": short_list(ranked(overall)),
    }


def build(results: Path, out: Path) -> list[Path]:
    data = site_data(results)

    def series(rows: list[dict]) -> list[dict]:
        keys = ("model", "name", "color", "dash", "score", "curve", "latest")
        return [{k: r[k] for k in keys} for r in rows if not r["base"]]

    def baseline_lines(c: dict) -> list[list]:
        return [[b["name"], b["score"]] for b in c["baselines"]]

    def chart(c: dict) -> dict:
        return {"name": c["name"], "baselines": baseline_lines(c), "series": series(c["rows"])}

    models = [r for r in data["overall"] if not r["base"]]
    # The overall curve of every model with a run on each corpus, against the baselines' overall scores.
    overall = {
        "name": "all corpora",
        "baselines": [[r["name"], r["score"]] for r in data["overall"] if r["base"] and r["score"]],
        "series": [s for s in series(data["overall"]) if s["curve"]],
    }
    pages = {
        "index.html": ("index.html", {"chart": overall}),
        "corpora.html": ("corpora.html", {}),
        "team.html": ("team.html", {}),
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
                                # Alone in its panel, a thinking level needs no dashes to tell it from its model.
                                "dash": False,
                                "corpus": c["name"],
                                "baselines": baseline_lines(c),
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
    # Four significant figures: scores run from about 1.5 (model weights) to the hundreds (logs).
    env.filters["sig"] = lambda v: f"{v:.{max(0, 3 - math.floor(math.log10(v)))}f}" if v > 0 else "0"
    env.filters["x"] = lambda v: env.filters["sig"](v) + "×"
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
