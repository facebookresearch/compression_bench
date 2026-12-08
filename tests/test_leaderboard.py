# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
from pathlib import Path

from compression_bench.corpora import CORPORA
from compression_bench.leaderboard import build, site_data


def _record(model: str, budget_h: float, rewards: list[tuple[float, float]], module_bytes: int, corpus: str) -> dict:
    c = CORPORA[corpus]
    return {
        "run": {"model_name": f"openai/{model}", "instruction_limit": c.instruction_limit},
        "final": {
            "corpus": corpus,
            "valid": 1.0,
            "reward": rewards[-1][1],
            "module_bytes": module_bytes,
            "compression_ratio": c.size_bytes / module_bytes,
            "bits_per_char": 8 * module_bytes / c.size_bytes,
            "instructions": 6e10,
            "seconds": 12.5,
        },
        "budget_sec": budget_h * 3600,
        "total_tokens": 7_000_000,
        "points": [{"elapsed_sec": h * 3600, "tokens": int(h * 1e6), "reward": r} for h, r in rewards],
        "calls": [[h * 3600, 1000] for h, _ in rewards],
    }


def _write(results: Path, records: dict[str, dict]) -> None:
    for name, r in records.items():
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        (results / f"{name}.json").write_text(json.dumps(r))


def _chart(page: str) -> dict:
    return json.loads(re.search(r'<script id="chart-data" type="application/json">(.*?)</script>', page, re.DOTALL)[1])


def test_site_ranks_one_run_per_model_overall_and_per_corpus(tmp_path: Path) -> None:
    _write(
        tmp_path / "results",
        {
            "cedict/gpt-a__8h": _record("gpt-a", 8, [(0.5, 1.5), (3, 1.2), (8, 1.4)], 2_000_000, "cedict"),
            "cedict/gpt-a__12h": _record("gpt-a", 12, [(0.5, 0.9), (12, 1.1)], 2_500_000, "cedict"),
            "cedict/claude-b__12h_crashed": _record("claude-b", 12, [(1, 1.0), (12, 1.0)], 2_800_000, "cedict"),
            "cedict/claude-b__12h": _record("claude-b", 12, [(2, 1.8), (12, 2.0)], 1_400_000, "cedict"),
            "plotly_min_js/claude-b__12h": _record("claude-b", 12, [(1, 1.2), (12, 1.5)], 744_141, "plotly_min_js"),
        },
    )
    data = site_data(tmp_path / "results")
    assert (data["machine"], data["files"], data["active"]) == (
        "compression_bench/wasm-1",
        5,
        ["cedict", "plotly_min_js"],
    )
    # Geometric mean over both corpora with results. cmix is measured on both, so it sits among the models by score
    # with the shared reference, unranked; gpt-a has no plotly_min_js run, so it is listed last without a score.
    assert [(r["model"], r["rank"], r["reward"] and round(r["reward"], 3)) for r in data["overall"]] == [
        ("cmix v21", None, 1.902),
        ("claude-b", 1, 1.732),
        ("xz -9e", None, 1.0),
        ("gpt-a", None, None),
    ]
    b, a = data["overall"][1], data["overall"][3]
    assert (b["scores"], b["tokens"], b["calls"], b["budget"], b["provider"], b["color"], b["agent"]) == (
        [2.0, 1.5], 14_000_000, 4, "12h", "Anthropic", 0, "mini-SWE-agent"
    )  # fmt: skip
    assert (a["scores"], a["provider"], a["color"], [c["name"] for c, _ in a["runs"]]) == (
        [1.1, None], "OpenAI", 1, ["cedict"]
    )  # fmt: skip

    corpora = {c["name"]: c for c in data["corpora"]}
    assert list(corpora) == list(CORPORA)
    assert {n: c["models"] for n, c in corpora.items() if c["models"]} == {"cedict": 2, "plotly_min_js": 1}
    cedict = corpora["cedict"]
    # claude-b's better 12h run wins; gpt-a's 12h run replaces its 8h run despite the lower score.
    assert [(r["model"], r["rank"], round(r["reward"], 3), r.get("at")) for r in cedict["rows"]] == [
        ("cmix v21", None, 2.031, None),
        ("claude-b", 1, 2.0, [0.0, 1.8, 1.8, 2.0]),
        ("gpt-a", 2, 1.1, [0.9, 0.9, 0.9, 1.1]),
        ("xz -9e", None, 1.0, None),
    ]
    run = cedict["rows"][1]
    assert {k: run[k] for k in ("module_bytes", "instructions", "instruction_limit", "seconds", "tokens", "calls")} == {
        "module_bytes": 1_400_000,
        "instructions": 6e10,
        "instruction_limit": 10**11,
        "seconds": 12.5,
        "tokens": 7_000_000,
        "calls": 2,
    }
    assert (run["ratio"], run["bpc"]) == (9_667_667 / 1_400_000, 8 * 1_400_000 / 9_667_667)
    assert cedict["rows"][2]["curve"] == [[0.5, 0.5, 0.9], [12.0, 12.0, 1.1]]
    assert cedict["rows"][3]["bpc"] == 8 * 2_791_784 / 9_667_667

    out = tmp_path / "site"
    assert sorted(p.relative_to(out).as_posix() for p in build(tmp_path / "results", out)) == sorted(
        ["index.html", "corpora.html", "style.css", "charts.js", "og.png", "favicon.svg"]
        + ["models/claude-b.html", "models/gpt-a.html"]
        + [f"corpora/{n}.html" for n in CORPORA]
        + [f"previews/{f}" for f in ("eroica.webp", "eroica.mp3", "qwen_weights.webp", "tears_of_steel.webp")]
        + ["previews/tears_of_steel.mp4"]
    )
    # The landing page is one plain table plus About and FAQ, with no chart script; each model row links to its page.
    index = (out / "index.html").read_text()
    assert [h.strip() for h in re.findall(r"<th(?: [^>]*)?>(?:<span[^>]*>)?([^<]+)", index)] == [
        "Model",
        "Agent",
        "Score",
        "Tokens",
    ]
    assert 'href="models/claude-b.html"' in index and 'href="models/gpt-a.html"' in index and "1/2 corpora" in index
    assert index.count("<details>") == 7 and "<h2>About</h2>" in index and "charts.js" not in index
    assert '<meta property="og:image" content="https://facebookresearch.github.io/compression_bench/og.png">' in index
    assert (
        re.search(r'href="style\.css\?v=\w+"', index) and 'href="corpora.html"' in index and "curves.html" not in index
    )

    # Sub-pages link up a level; only the pages with charts load charts.js, with their data embedded.
    page = (out / "corpora/cedict.html").read_text()
    assert re.search(r'href="\.\./style\.css\?v=\w+"', page) and re.search(r'src="\.\./charts\.js\?v=\w+"', page)
    assert 'href="../models/claude-b.html"' in page and 'href="../corpora.html"' in page
    chart = _chart(page)
    assert (chart["reference"], chart["cmix"], [s["model"] for s in chart["series"]]) == (
        "xz -9e", 2_791_784 / 1_374_700, ["claude-b", "gpt-a"]
    )  # fmt: skip
    empty = (out / "corpora/enwik9.html").read_text()
    assert "No runs on this corpus yet." in empty and "charts.js" not in empty
    model = (out / "models/claude-b.html").read_text()
    assert 'href="../corpora/cedict.html"' in model and 'href="../corpora/plotly_min_js.html"' in model
    assert [(p["corpus"], p["reward"]) for p in _chart(model)["panels"]] == [("cedict", 2.0), ("plotly_min_js", 1.5)]
    assert (out / "corpora.html").read_text().count('class="corpus-card"') == len(CORPORA)
    # Every corpus shows its preview in the gallery under the table, on its card and on its page: an excerpt, an image,
    # the looping video, or the spectrogram with its audio (whose button stays off the cards, which are links).
    cards = (out / "corpora.html").read_text()
    assert index.count('<div class="tile"><div class="preview') == cards.count('<div class="preview">') == 10
    assert index.index('<table class="lb">') < index.index('<div class="gallery">') < index.index("<h2>About</h2>")
    assert '<div class="preview audio"><img src="previews/eroica.webp"' in index and 'class="play"' not in cards
    assert '<audio src="previews/eroica.mp3" preload="none"></audio>' in index
    assert '<video src="previews/tears_of_steel.mp4" poster="previews/tears_of_steel.webp" muted loop' in cards
    assert '<pre aria-hidden="true">% % [pa1] /percent (Tw)/' in page and "CC-CEDICT, CC BY-SA 4.0." in page
    tos = (out / "corpora/tears_of_steel.html").read_text()
    assert (
        '<video src="../previews/tears_of_steel.mp4" poster="../previews/tears_of_steel.webp"' in tos
        and "CC BY 3.0" in tos
    )


def test_overall_reference_is_generic_and_cmix_hidden_when_corpora_differ(tmp_path: Path) -> None:
    _write(
        tmp_path / "results",
        {
            "cedict/claude-5-5-opus__12h": _record("claude-5-5-opus", 12, [(12, 2.0)], 1_000_000, "cedict"),
            "eroica/claude-5-5-opus__12h": _record("claude-5-5-opus", 12, [(12, 0.72)], 1_000_000, "eroica"),
        },
    )
    # eroica (reference flac) has no cmix measurement, so cmix stays off the overall ranking but remains on cedict's page.
    # Known model IDs show their display name; the ID stays in the page URL and on the model page.
    assert [
        (r["model"], r["name"], r["rank"], round(r["reward"], 4)) for r in site_data(tmp_path / "results")["overall"]
    ] == [
        ("claude-5-5-opus", "Claude Opus 5.5", 1, 1.2),
        ("Reference codecs", "Reference codecs", None, 1.0),
    ]
    build(tmp_path / "results", tmp_path / "site")
    index = (tmp_path / "site/index.html").read_text()
    assert "Reference codecs" in index and "cmix" not in re.search(r"<tbody>.*</tbody>", index, re.DOTALL)[0]
    assert '<a class="model" href="models/claude-5-5-opus.html">Claude Opus 5.5</a>' in index
    model = (tmp_path / "site/models/claude-5-5-opus.html").read_text()
    assert "<h1>Claude Opus 5.5</h1>" in model and "<code>claude-5-5-opus</code>" in model
    assert [s["name"] for s in _chart((tmp_path / "site/corpora/cedict.html").read_text())["series"]] == [
        "Claude Opus 5.5"
    ]
    assert "cmix v21" in (tmp_path / "site/corpora/cedict.html").read_text()
