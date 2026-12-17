# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from compression_bench.corpora import CORPORA

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()

ExecutableOpt = typer.Option(os.getenv("MSWEA_DOCKER_EXECUTABLE", "docker"), help="docker or podman")
ImageOpt = typer.Option("compression_bench:latest", help="Benchmark image tag")


@app.command()
def info() -> None:
    """List the corpora and their baselines."""
    table = Table("name", "bytes", "xz ratio", "reference", "ref ratio", "cmix ratio", "instruction limit")
    for c in CORPORA.values():
        xz = f"{c.size_bytes / c.xz_bytes:.2f}"
        cmix = f"{c.size_bytes / c.cmix_bytes:.2f}" if c.cmix_bytes else "-"
        ratio = f"{c.size_bytes / c.reference_bytes:.2f}"
        table.add_row(c.name, f"{c.size_bytes:,}", xz, c.reference_name, ratio, cmix, f"{c.instruction_limit:.0e}")
    console.print(table)


@app.command()
def download(
    downloads: Path = typer.Option(..., help="Directory for the pinned upstream downloads"),
    only: list[str] = typer.Option(None, help="Corpus names (default: all)"),
) -> None:
    """Fetch the pinned upstream files that build-corpora derives the corpora from; skips files already present."""
    from compression_bench.build_corpora import download as fetch

    fetch(str(downloads), only)


@app.command("build-corpora")
def build_corpora(
    downloads: Path = typer.Option(..., help="Directory of pinned upstream downloads"),
    out: Path = typer.Option(..., help="Output directory for corpus files"),
    only: list[str] = typer.Option(None, help="Corpus names (default: all)"),
) -> None:
    """Rebuild corpora byte-for-byte from upstream downloads and check their hashes."""
    from compression_bench.build_corpora import build

    if not build(str(downloads), str(out), only):
        raise typer.Exit(1)


@app.command("build-image")
def build_image(
    corpora: Path = typer.Option(..., help="Output directory of build-corpora"),
    tag: str = ImageOpt,
    only: list[str] = typer.Option(None, help="Corpora to include (default: all)"),
    executable: str = ExecutableOpt,
    build_arg: list[str] = typer.Option(None, help="KEY=VALUE passed to the build, e.g. BASE=<mirror>/ubuntu:24.04"),
    network: str = typer.Option(None, help="Network for build steps, e.g. host to reach a host-side proxy"),
) -> None:
    """Build the benchmark image."""
    from compression_bench.build_image import build_image

    build_image(corpora, tag, only=only, executable=executable, build_args=build_arg or [], network=network)


@app.command()
def run(
    corpus: str = typer.Argument(..., help=f"One of: {', '.join(CORPORA)}"),
    model: str = typer.Option(..., "-m", "--model", help="litellm model name"),
    model_class: str = typer.Option(
        "",
        help="mini-swe-agent model class: litellm_response (Responses API), anthropic_messages (streamed Messages API)",
    ),
    output: Path = typer.Option(..., "-o", "--output", help="Run directory; writes OUTPUT/<corpus>/"),
    hours: float = typer.Option(6.0, help="Acting-time budget"),
    untimed: bool = typer.Option(False, help="Hide the time budget from the agent"),
    block_idle_waits: bool = typer.Option(False, help="Reject long sleeps and wait loops"),
    model_kwargs: str = typer.Option("{}", help='JSON passed to litellm, e.g. \'{"reasoning_effort": "high"}\''),
    container_cpus: float = typer.Option(0, help="CPUs per agent container; 0 for no limit"),
    resume: Path | None = typer.Option(
        None, help="Crashed run's OUTPUT/<corpus> directory to continue: its transcript, snapshots and time used"
    ),
    workspace: Path | None = typer.Option(None, help="Directory to copy into /workspace first, e.g. the crashed run's"),
    context_strategy: str = typer.Option(
        "", help="truncate or compact: mini-swe-agent's context management instead of the harness's truncation"
    ),
    context_window: int = typer.Option(200_000, help="Context window in tokens"),
    image: str = ImageOpt,
    executable: str = ExecutableOpt,
) -> None:
    """Run the mini-swe-agent baseline on one corpus."""
    from compression_bench.agent import RunConfig
    from compression_bench.agent import run as run_agent

    config = RunConfig(
        corpus=CORPORA[corpus],
        model_name=model,
        model_class=model_class,
        image=image,
        act_time_budget_sec=hours * 3600,
        show_time_budget=not untimed,
        block_idle_waits=block_idle_waits,
        executable=executable,
        model_kwargs=json.loads(model_kwargs),
        container_cpus=container_cpus,
        resume=resume,
        workspace=workspace,
        context_strategy=context_strategy,
        context_window_tokens=context_window,
    )
    console.print(run_agent(config, output / corpus))


@app.command("eval")
def eval_(
    run_dir: Path = typer.Argument(..., help="Directory of <instance>/run.json + submission.wasm"),
    image: str = ImageOpt,
    executable: str = ExecutableOpt,
    timeout_seconds: int = typer.Option(
        4 * 3600, help="Wall-clock guard per scoring run; the fuel cap is the real limit"
    ),
    ttc_interval_min: float = typer.Option(30, help="Test-time-compute curve grid"),
) -> None:
    """Score every instance in a fresh container and write <instance>/eval.json."""
    from compression_bench.eval import EvalConfig, evaluate

    config = EvalConfig(
        image=image, executable=executable, timeout_seconds=timeout_seconds, ttc_interval_sec=ttc_interval_min * 60
    )
    from compression_bench.eval import best_so_far

    table = Table("instance", "valid", "ratio", "best @25%", "best @50%", "best @100%", "final", "tokens", "error")
    for name, r in evaluate(run_dir, config).items():
        ttc = r["ttc"]
        rewards = [(p["elapsed_sec"], p["reward"]) for p in ttc["points"]]
        best = [f"{best_so_far(rewards, f * ttc['budget_sec']):.3f}" for f in (0.25, 0.5, 1.0)]
        tokens = ttc["total_tokens"]
        table.add_row(
            name,
            str(bool(r["valid"])),
            f"{r['compression_ratio']:.3f}" if r["valid"] else "-",
            *best,
            f"{r['reward']:.3f}",
            "-" if tokens is None else f"{tokens:,}",
            r["error"] or "",
        )
    console.print(table)


@app.command()
def compare(
    sources: list[Path] = typer.Argument(..., help="Evaluated run directories or exported result files"),
    x: str = typer.Option("time", help="TTC axis: time (acting hours) or tokens (input + output incl. reasoning)"),
    at: str = typer.Option("0.5,1,2,4,6", help="Comma-separated checkpoints on the x axis (hours or millions)"),
    plot: Path = typer.Option(None, help="Write the TTC curves to this image"),
) -> None:
    """Compare runs by best reward so far at each checkpoint of acting time or tokens."""
    from compression_bench import compare as cmp

    if x not in cmp.AXES:
        raise typer.BadParameter(f"--x must be one of {', '.join(cmp.AXES)}")
    curves = cmp.load(sources)
    checkpoints = [float(v) for v in at.split(",")]
    unit = "h" if x == "time" else "M"
    table = Table("corpus", "run", *(f"@{c:g}{unit}" for c in checkpoints), "end", "tokens")
    for c in sorted(curves, key=lambda c: (c.corpus, c.label)):
        best = [c.best_at(v, x) for v in checkpoints]
        end = c.best_at(c.x_max(x), x) if c.x_max(x) is not None else None
        table.add_row(
            c.corpus,
            c.label,
            *("-" if b is None else f"{b:.3f}" for b in best),
            "-" if end is None else f"{end:.3f}",
            "-" if c.total_tokens is None else f"{c.total_tokens:,}",
        )
    console.print(table)
    if plot:
        cmp.plot(curves, plot, axis=x)
        console.print(f"wrote {plot}")


@app.command()
def export(
    run_dirs: list[Path] = typer.Argument(..., help="Evaluated run directories"),
    out: Path = typer.Option(Path("results"), help="Results directory; writes OUT/<corpus>/<model>__<run dir>.json"),
) -> None:
    """Save every TTC point and model call of evaluated runs as self-contained records for `compare`."""
    from compression_bench.compare import export as export_runs

    for path in export_runs(run_dirs, out):
        console.print(f"wrote {path}")


@app.command("export-harbor")
def export_harbor(
    out: Path = typer.Option(Path("harbor"), help="Writes OUT/<corpus>/, one Harbor task per corpus"),
    image: str = typer.Option(
        "compression_bench:latest", help="Benchmark image; {corpus} stands for the corpus, for one image per corpus"
    ),
    hours: float = typer.Option(12.0, help="Acting-time budget (the agent timeout)"),
    cpus: float = typer.Option(6, help="CPUs per task container"),
    memory_mb: int = typer.Option(16384, help="Memory per task container"),
    only: list[str] = typer.Option(None, help="Corpus names (default: all)"),
) -> None:
    """Write the corpora as Harbor tasks, scored in a fresh verifier container."""
    from compression_bench.harbor_export import export_tasks

    for task in export_tasks(out, image=image, hours=hours, cpus=cpus, memory_mb=memory_mb, only=only):
        console.print(f"wrote {task}")


@app.command()
def previews(corpora: Path = typer.Option(..., help="Directory of built corpus files")) -> None:
    """Regenerate the site's corpus previews (images and excerpts) from the built corpora."""
    from compression_bench.previews import build

    for path in build(corpora):
        console.print(f"wrote {path}")


@app.command()
def leaderboard(
    results: Path = typer.Option(Path("results"), help="Exported records, RESULTS/<corpus>/*.json"),
    out: Path = typer.Option(Path("_site"), help="Output directory for the static site"),
) -> None:
    """Build the static leaderboard site (ranked tables and TTC curves) from exported records."""
    from compression_bench.leaderboard import build

    for path in build(results, out):
        console.print(f"wrote {path}")
