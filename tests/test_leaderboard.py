# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
from pathlib import Path

from compression_bench.corpora import CORPORA
from compression_bench.leaderboard import TEAM, build, site_data


def _record(
    model: str, budget_h: float, rewards: list[tuple[float, float]], module_bytes: int, corpus: str, **model_kwargs
) -> dict:
    c = CORPORA[corpus]
    return {
        "run": {
            "model_name": f"openai/{model}",
            "instruction_limit": c.instruction_limit,
            "model_kwargs": model_kwargs,
        },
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


def _r3(values: list[float | None]) -> list[float | None]:
    return [v if v is None else round(v, 3) for v in values]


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
            "cedict/claude-b__12hmax": _record(
                "claude-b", 12, [(4, 0.5)], 5_000_000, "cedict", reasoning={"effort": "max"}
            ),
            "plotly_min_js/claude-b__12h": _record("claude-b", 12, [(1, 1.2), (12, 1.5)], 744_141, "plotly_min_js"),
        },
    )
    data = site_data(tmp_path / "results")
    assert (data["machine"], data["files"], data["active"]) == (
        "compression_bench/wasm-1",
        6,
        ["cedict", "plotly_min_js"],
    )
    # A score is the compression ratio: records keep the reward the run saw (xz bytes / module bytes on these corpora),
    # scaled by corpus bytes / xz bytes, 3.463 on cedict and 4.314 on plotly_min_js. Overall is the harmonic mean over
    # both corpora with results. xz and cmix are measured on both, so they sit among the models by score, unranked;
    # gpt-a has no plotly_min_js run, so it is listed last without a score. claude-b's run at max reasoning effort is
    # an entry of its own, like another model version, not a third run of claude-b to pick from.
    assert [(r["model"], r["rank"], r["score"] and round(r["score"], 3)) for r in data["overall"]] == [
        ("cmix v21", None, 7.346),
        ("claude-b", 1, 6.691),
        ("XZ Utils", None, 3.842),
        ("claude-b-max", None, None),
        ("gpt-a", None, None),
    ]
    b, bmax, a = data["overall"][1], data["overall"][3], data["overall"][4]
    assert (_r3(b["scores"]), b["tokens"], b["calls"], b["budget"], b["provider"], b["color"], b["agent"]) == (
        [6.926, 6.472], 14_000_000, 4, "12h", "Anthropic", 0, "mini-SWE-agent"
    )  # fmt: skip
    # Thinking is the effort a run asked for, else the API default: medium for GPT models, unreported for the rest. A
    # thinking level keeps its model's color and draws dashed.
    assert [(r["name"], r["thinking"], r["color"], r["dash"]) for r in (b, bmax, a)] == [
        ("claude-b", "default", 0, False),
        ("claude-b (max)", "max", 0, True),
        ("gpt-a", "medium", 1, False),
    ]
    assert (_r3(a["scores"]), a["provider"], a["color"], [c["name"] for c, _ in a["runs"]]) == (
        [3.809, None], "OpenAI", 1, ["cedict"]
    )  # fmt: skip

    corpora = {c["name"]: c for c in data["corpora"]}
    assert list(corpora) == list(CORPORA)
    assert {n: c["models"] for n, c in corpora.items() if c["models"]} == {"cedict": 3, "plotly_min_js": 1}
    cedict = corpora["cedict"]
    # claude-b's better 12h run wins; gpt-a's 12h run replaces its 8h run despite the lower score.
    assert [(r["model"], r["rank"], round(r["score"], 3), r.get("at") and _r3(r["at"])) for r in cedict["rows"]] == [
        ("cmix v21", None, 7.033, None),
        ("claude-b", 1, 6.926, [0.0, 6.233, 6.233, 6.926]),
        ("gpt-a", 2, 3.809, [3.117, 3.117, 3.117, 3.809]),
        ("XZ Utils", None, 3.463, None),
        ("claude-b-max", 3, 1.731, [0.0, 1.731, 1.731, 1.731]),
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
    assert run["bpb"] == 8 * 1_400_000 / 9_667_667
    cs = 9_667_667 / 2_791_784
    assert cedict["rows"][2]["curve"] == [[0.5, 0.5, 0.9 * cs], [12.0, 12.0, 1.1 * cs]]
    assert cedict["rows"][3]["bpb"] == 8 * 2_791_784 / 9_667_667

    out = tmp_path / "site"
    assert sorted(p.relative_to(out).as_posix() for p in build(tmp_path / "results", out)) == sorted(
        ["index.html", "corpora.html", "team.html", "style.css", "charts.js", "og.png", "favicon.svg"]
        + ["models/claude-b.html", "models/claude-b-max.html", "models/gpt-a.html"]
        + [f"corpora/{n}.html" for n in CORPORA]
        + [f"previews/{f}" for f in ("eroica.webp", "eroica.mp3", "qwen_weights.webp", "tears_of_steel.webp")]
        + ["previews/tears_of_steel.mp4"]
    )
    # The landing page is the table, the files, the overall curve, About and FAQ; each model row links to its page.
    index = (out / "index.html").read_text()
    # A header's text is everything before its note or popover; a phone hides part of it with a span.
    heads = re.findall(r"<th(?: [^>]*)?>(.*?)</th>", index, re.DOTALL)
    assert [re.sub(r"<[^>]+>", "", re.split(r"<(?:small|div)\b", h)[0]).strip() for h in heads] == [
        "Model",
        "Compression ratio",
        "Tokens",
    ]
    assert index.index('<div class="files">') < index.index('<div class="ttc-overall">') < index.index("<h2>About</h2>")
    # Thinking stays with the model name, while the shared agent, acting limit and update sit below the compact table.
    assert 'id="detailed"' not in index and "<th>Agent</th>" not in index
    assert '<p class="board-caption">mini-SWE-agent with 12h acting limit · Last updated ' in index
    assert '<div class="table-card main-table">' in index
    assert all(
        f'>{m} <span class="effort">({e})</span></a>' in index
        for m, e in (("claude-b", "default"), ("claude-b", "max"), ("gpt-a", "medium"))
    )
    style = (out / "style.css").read_text()
    assert ".main-table {\n  width: fit-content;\n  max-width: 100%;\n  margin: 0 auto;" in style
    assert ".main-table table {\n  width: max-content;" in style
    assert '<div class="board-notes">' not in index
    assert (
        '<button type="button" class="info-trigger" popovertarget="ratio-help" aria-label="Compression ratio">' in index
    )
    assert '<div class="info-popover" id="ratio-help" popover>' in index
    assert '<button type="button" class="info-trigger" popovertarget="xz-help">XZ Utils</button>' in index
    assert '<div class="info-popover" id="xz-help" popover>' in index
    assert 'href="models/claude-b.html"' in index and 'href="models/gpt-a.html"' in index and "1/2 corpora" in index
    # Rows carry their provider as a stripe; the provider key stays out of the compact table header.
    assert '<tr class="prov-anthropic" data-href="models/claude-b.html">' in index
    assert '<span class="providers">' not in index
    assert index.count("<details>") == 7 and "<h2>About</h2>" in index and re.search(r'src="charts\.js\?v=\w+"', index)
    # Every page links the team page: a card per member, a contact, and a citation listing the same people in order.
    team = (out / "team.html").read_text()
    assert '<a href="team.html">Team</a>' in index and 'href="team.html" aria-current="page">Team</a>' in team
    assert team.count("<li><b>") == len(TEAM) and 'href="mailto:bwasti@meta.com"' in team
    assert "author={" + " and ".join(name for name, _ in TEAM) + "}" in team and "year={2026}" in team
    # The overall curve: only claude-b has a run on every corpus. Its score is the harmonic mean of the best scores so
    # far, 0 until both corpora have one (plotly_min_js at 1 h, cedict at 2 h), with tokens summed over the corpora.
    overall = _chart(index)
    assert [[n, round(v, 3)] for n, v in overall["baselines"]] == [["cmix v21", 7.346], ["XZ Utils", 3.842]]
    assert [(s["model"], s["curve"]) for s in overall["series"]] == [
        ("claude-b", [[1.0, 1.0, 0.0], [2.0, 3.0, 5.6564], [12.0, 24.0, 6.691]])
    ]
    assert '<meta property="og:image" content="https://facebookresearch.github.io/compression_bench/og.png">' in index
    assert (
        re.search(r'href="style\.css\?v=\w+"', index) and 'href="corpora.html"' in index and "curves.html" not in index
    )

    # Sub-pages link up a level; only the pages with charts load charts.js, with their data embedded.
    page = (out / "corpora/cedict.html").read_text()
    assert re.search(r'href="\.\./style\.css\?v=\w+"', page) and re.search(r'src="\.\./charts\.js\?v=\w+"', page)
    assert 'href="../models/claude-b.html"' in page and 'href="../corpora.html"' in page
    assert '<tr class="prov-anthropic" data-href="../models/claude-b.html">' in page
    chart = _chart(page)
    assert (chart["baselines"], [(s["model"], s["dash"]) for s in chart["series"]]) == (
        [["XZ Utils", cs], ["cmix v21", 9_667_667 / 1_374_700]],
        [("claude-b", False), ("gpt-a", False), ("claude-b-max", True)],
    )
    # Scores show four significant figures, the baselines too.
    assert "<dt>XZ Utils</dt><dd>3.463× " in page and "<dt>cmix v21</dt><dd>7.033× " in page and ">6.926×<" in page
    # Standard terms (compressed size, bits per byte), and hints that show at once on hover, focus or tap: data-tip,
    # never a title tooltip, which waits and ignores clicks.
    assert '<th class="num">Compressed size</th>' in page and "Module" not in page
    assert (
        '<span class="tip" data-tip="Bits per byte: compressed bits per byte of the corpus" tabindex="0">bpb</span>'
        in page
    )
    assert not re.search(r'class="tip"[^>]* title=', page + index) and 'data-tip="' in index
    assert 'className: "hint"' in page and '<td class="num" data-tip="' in page
    empty = (out / "corpora/enwik9.html").read_text()
    assert "No runs on this corpus yet." in empty and "charts.js" not in empty
    model = (out / "models/claude-b.html").read_text()
    assert 'href="../corpora/cedict.html"' in model and 'href="../corpora/plotly_min_js.html"' in model
    assert [(p["corpus"], round(p["score"], 3)) for p in _chart(model)["panels"]] == [
        ("cedict", 6.926),
        ("plotly_min_js", 6.472),
    ]
    assert (out / "corpora.html").read_text().count('class="corpus-card"') == len(CORPORA)
    # Every corpus shows its preview in the gallery under the table, on its card and on its page: an excerpt, an image,
    # the looping video, or the spectrogram with its audio (whose button stays off the cards, which are links).
    cards = (out / "corpora.html").read_text()
    assert index.count('<div class="tile" data-bucket=') == cards.count('<div class="preview">') == 10
    # Above the gallery, the files by kind: equal weight per file, so a bucket's share is its count, in gallery order.
    assert [(b["name"], b["key"], len(b["files"]), b["share"]) for b in data["buckets"]] == [
        ("Text", "text", 4, 0.4),
        ("Code and logs", "code-and-logs", 3, 0.3),
        ("Audio and video", "audio-and-video", 2, 0.2),
        ("Model weights", "model-weights", 1, 0.1),
    ]
    assert "Every file has equal weight" not in index and 'class="mix-legend"' not in index
    assert [
        re.sub("<[^>]+>", " ", label).split()
        for label in re.findall(r'<span class="part[^"]*"[^>]*><b>(.*?)</b></span>', index)
    ] == [
        ["Text", "40%"],
        ["Code/logs", "30%"],
        ["Audio/Video", "20%"],
        ["Weights", "10%"],
    ]
    assert index.count('class="part') == 4 and '<div class="tile" data-bucket="model-weights">' in index
    assert '.tile:not([data-bucket="text"])' in index
    assert index.index('<table class="lb">') < index.index('<div class="gallery">') < index.index("<h2>About</h2>")
    assert '<div class="preview audio"><img src="previews/eroica.webp"' in index and 'class="play"' not in cards
    assert '<audio src="previews/eroica.mp3" preload="none"></audio>' in index
    # The seven text excerpts carry an original badge, inlined without its license comment; media previews have none.
    assert index.count('<span class="badge" aria-hidden="true"><svg') == cards.count('<span class="badge"') == 7
    assert "<!--" not in index and '<span class="badge"' in page
    assert '<video src="previews/tears_of_steel.mp4" poster="previews/tears_of_steel.webp" muted loop' in cards
    assert '<pre aria-hidden="true">% % [pa1] /percent (Tw)/' in page and "CC-CEDICT, CC BY-SA 4.0." in page
    tos = (out / "corpora/tears_of_steel.html").read_text()
    assert (
        '<video src="../previews/tears_of_steel.mp4" poster="../previews/tears_of_steel.webp"' in tos
        and "CC BY 3.0" in tos
        and 'class="badge"' not in tos
    )


def test_overall_compares_with_xz_and_hides_cmix_where_unmeasured(tmp_path: Path) -> None:
    _write(
        tmp_path / "results",
        {
            "cedict/claude-5-5-opus__12h": _record("claude-5-5-opus", 12, [(12, 2.0)], 1_000_000, "cedict"),
            "eroica/claude-5-5-opus__12h": _record("claude-5-5-opus", 12, [(12, 0.72)], 1_000_000, "eroica"),
        },
    )
    # eroica has no cmix measurement, so cmix stays off the overall ranking but remains on cedict's page; xz is measured
    # everywhere. eroica's reward is relative to flac, so its score is 0.72 x corpus bytes / flac bytes.
    # Known model IDs show their display name; the ID stays in the page URL and on the model page.
    assert [
        (r["model"], r["name"], r["rank"], round(r["score"], 4)) for r in site_data(tmp_path / "results")["overall"]
    ] == [
        ("claude-5-5-opus", "Claude Opus 5.5", 1, 2.095),
        ("XZ Utils", "XZ Utils", None, 1.7046),
    ]
    build(tmp_path / "results", tmp_path / "site")
    index = (tmp_path / "site/index.html").read_text()
    tbody = re.search(r"<tbody>.*</tbody>", index, re.DOTALL)[0]
    assert 'popovertarget="xz-help">XZ Utils</button>' in tbody and "<td>cmix v21" not in tbody
    assert (
        '<a class="model" href="models/claude-5-5-opus.html">Claude Opus 5.5 <span class="effort">(default)</span></a>'
        in index
    )
    model = (tmp_path / "site/models/claude-5-5-opus.html").read_text()
    assert "<h1>Claude Opus 5.5</h1>" in model and "<code>claude-5-5-opus</code>" in model
    assert [s["name"] for s in _chart((tmp_path / "site/corpora/cedict.html").read_text())["series"]] == [
        "Claude Opus 5.5"
    ]
    assert "cmix v21" in (tmp_path / "site/corpora/cedict.html").read_text()
    eroica = (tmp_path / "site/corpora/eroica.html").read_text()
    assert [b[0] for b in _chart(eroica)["baselines"]] == [
        "XZ Utils",
        "FLAC",
    ] and "<dt>FLAC</dt>" in eroica
    # A baseline goes by its tool's name; the command it ran shows under the name.
    assert '<td>FLAC<small class="sub mono">flac -8 -e -p</small></td>' in eroica
