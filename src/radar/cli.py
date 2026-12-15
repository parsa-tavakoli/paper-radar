"""Command-line entry point: `radar <command>`."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import typer
from pydantic import ValidationError

from radar.config import DEFAULT_CONFIG_PATH, Config, load_config

app = typer.Typer(help="Paper Radar pipeline commands.", no_args_is_help=True)

ConfigOption = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help="Path to config.yaml.")
DataDirOption = typer.Option(
    Path("data"), "--data-dir", "-d", help="Checkout of the `data` branch."
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _load(config: Path) -> Config:
    try:
        return load_config(config)
    except (OSError, ValidationError) as e:
        typer.secho(f"Invalid config: {e}", fg="red", err=True)
        raise typer.Exit(code=1) from e


def _utc(dt: datetime | None) -> datetime | None:
    return dt.replace(tzinfo=UTC) if dt is not None and dt.tzinfo is None else dt


def _client(cfg: Config, page_size: int | None = None):
    from radar.arxiv_client import ArxivClient

    ic = cfg.ingest
    return ArxivClient(
        delay_seconds=ic.request_delay_seconds,
        page_size=page_size or ic.page_size,
        max_retries=ic.max_retries,
        backoff_seconds=ic.retry_backoff_seconds,
        rate_limit_backoff_seconds=ic.rate_limit_backoff_seconds,
        max_backoff_seconds=ic.max_backoff_seconds,
    )


def _not_implemented(name: str, phase: int) -> None:
    typer.secho(f"`radar {name}` is not implemented yet (Phase {phase}).", fg="yellow", err=True)
    raise typer.Exit(code=1)


@app.command("check-config")
def check_config(config: Path = ConfigOption) -> None:
    """Validate config.yaml and print a summary."""
    cfg = _load(config)
    typer.echo(
        f"OK: {len(cfg.categories)} categories, {len(cfg.seed_papers)} seed papers, "
        f"{len(cfg.keywords)} keywords"
    )


@app.command()
def ingest(
    config: Path = ConfigOption,
    data_dir: Path = DataDirOption,
    since: datetime | None = typer.Option(
        None, formats=["%Y-%m-%d"], help="Fetch from this UTC date instead of the watermark."
    ),
    until: datetime | None = typer.Option(
        None, formats=["%Y-%m-%d"], help="Fetch up to this UTC date instead of now."
    ),
    summary_file: Path | None = typer.Option(
        None, help="Write a one-line summary here (used as the data commit message)."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fetch new and updated papers from arXiv since the last successful run."""
    from radar.arxiv_client import ArxivAPIError
    from radar.ingest import run_ingest
    from radar.store import Store

    _setup_logging(verbose)
    cfg = _load(config)
    client = _client(cfg)
    try:
        report = run_ingest(cfg, Store(data_dir), client, since=_utc(since), until=_utc(until))
    except (ArxivAPIError, ValueError) as e:
        typer.secho(f"Ingest failed: {e}", fg="red", err=True)
        raise typer.Exit(code=1) from e

    summary = report.summary()
    if summary_file is not None:
        summary_file.write_text(summary + "\n", encoding="utf-8")
    typer.echo(summary)


@app.command()
def stats(data_dir: Path = DataDirOption, weeks: int = typer.Option(8, min=1)) -> None:
    """Show what is stored: totals, papers per publication week, last run."""
    from radar.store import Store

    store = Store(data_dir)
    con = store.connect()
    total, latest = con.execute("SELECT count(*), max(first_seen) FROM papers").fetchone()
    watermark = store.read_watermark()
    typer.echo(f"Papers stored: {total}")
    typer.echo(f"Watermark:     {watermark.isoformat() if watermark else 'none'}")
    typer.echo(f"Last stored:   {latest or 'never'}")
    rows = con.execute(
        """
        SELECT strftime(published, '%G-W%V') AS week, count(*) AS n
        FROM papers GROUP BY week ORDER BY week DESC LIMIT ?
        """,
        [weeks],
    ).fetchall()
    if rows:
        typer.echo("\nPapers by publication week:")
        for week, n in rows:
            typer.echo(f"  {week}  {n:>6}")
    runs = store.read_runs()
    if runs:
        last = runs[-1]
        typer.echo(
            f"\nLast run: {last['run_at']}  {last['new']} new, {last['updated']} updated, "
            f"{last['pages']} pages, {last['duration_seconds']}s"
        )


@app.command()
def score(
    config: Path = ConfigOption,
    data_dir: Path = DataDirOption,
    summary_file: Path | None = typer.Option(
        None, help="Append a one-line summary here (used in the data commit message)."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Embed new papers and score every stored paper against the interest profile."""
    from radar.arxiv_client import ArxivAPIError
    from radar.score import run_score
    from radar.store import Store

    _setup_logging(verbose)
    cfg = _load(config)
    try:
        from radar.embed import SentenceTransformerEmbedder
    except ImportError as e:  # pragma: no cover - depends on installed extras
        typer.secho("Embedding libraries missing: run `uv sync --extra embed`.", fg="red", err=True)
        raise typer.Exit(code=1) from e

    client = _client(cfg)
    embedder = SentenceTransformerEmbedder(cfg.embedding.model, batch_size=cfg.embedding.batch_size)
    try:
        report = run_score(cfg, Store(data_dir), embedder, client)
    except (ArxivAPIError, ValueError) as e:
        typer.secho(f"Scoring failed: {e}", fg="red", err=True)
        raise typer.Exit(code=1) from e

    summary = report.summary()
    if summary_file is not None:
        with summary_file.open("a", encoding="utf-8") as f:
            f.write(summary + "\n")
    typer.echo(summary)


@app.command()
def retrain(config: Path = ConfigOption) -> None:
    """Retrain the re-ranker if labels changed; promote only if it passes the gate."""
    _not_implemented("retrain", 4)


@app.command()
def monitor(config: Path = ConfigOption) -> None:
    """Check ingestion counts and score drift."""
    _not_implemented("monitor", 5)


# ---- offline evaluation (Phase 3) -----------------------------------------------------------

eval_app = typer.Typer(
    help="Offline benchmark: backfill past weeks, build the labeling pool, score rankers.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")

EvalStoreOption = typer.Option(
    Path("data/eval"), "--eval-store", help="Store with the backfilled benchmark weeks."
)
EvalDirOption = typer.Option(
    Path("eval"), "--eval-dir", help="Pool, labels and results (tracked in the repo)."
)


def _eval_rankings(cfg: Config, eval_store: Path) -> dict[str, dict[str, list[str]]]:
    """Every ranker's ranking of every benchmark week (embeds papers on first use)."""
    from radar.evaluation.rankers import EMBEDDING_MODELS, EvalScorer, load_corpus, models_needed
    from radar.evaluation.weeks import eval_weeks
    from radar.profile import ensure_seed_papers
    from radar.store import Store

    try:
        from radar.embed import SentenceTransformerEmbedder
    except ImportError as e:  # pragma: no cover - depends on installed extras
        typer.secho("Embedding libraries missing: run `uv sync --extra embed`.", fg="red", err=True)
        raise typer.Exit(code=1) from e

    store = Store(eval_store)
    weeks = eval_weeks(cfg.eval)
    corpus = load_corpus(store, weeks)
    seeds, _ = ensure_seed_papers(store, cfg, _client(cfg), datetime.now(UTC))
    embedders = {
        key: SentenceTransformerEmbedder(EMBEDDING_MODELS[key], batch_size=cfg.embedding.batch_size)
        for key in models_needed()
    }
    scorer = EvalScorer(corpus, seeds, cfg.keywords, embedders, cache_root=store.root)
    return {week: scorer.rankings(week) for week in weeks}


@eval_app.command("backfill")
def eval_backfill(
    config: Path = ConfigOption,
    eval_store: Path = EvalStoreOption,
    force: bool = typer.Option(False, help="Fetch weeks again even if already backfilled."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Fetch the benchmark weeks from arXiv into the separate evaluation store."""
    from radar.arxiv_client import ArxivAPIError
    from radar.evaluation.backfill import run_backfill
    from radar.store import Store

    _setup_logging(verbose)
    cfg = _load(config)
    try:
        report = run_backfill(cfg, Store(eval_store), _client(cfg), force=force)
    except ArxivAPIError as e:
        typer.secho(f"Backfill failed (finished weeks are kept): {e}", fg="red", err=True)
        raise typer.Exit(code=1) from e
    for week, n in report.papers.items():
        typer.echo(f"  {week}  {n:>6} papers")
    typer.echo(report.summary())


@eval_app.command("pool")
def eval_pool(
    config: Path = ConfigOption,
    eval_store: Path = EvalStoreOption,
    eval_dir: Path = EvalDirOption,
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Build or extend the labeling pool: every ranker's top papers plus a random sample."""
    from radar.evaluation.pool import build_pool, read_pool, write_pool
    from radar.evaluation.rankers import load_corpus
    from radar.evaluation.weeks import eval_weeks
    from radar.store import Store

    _setup_logging(verbose)
    cfg = _load(config)
    try:
        rankings = _eval_rankings(cfg, eval_store)
    except ValueError as e:
        typer.secho(f"{e} (run `radar eval backfill` first)", fg="red", err=True)
        raise typer.Exit(code=1) from e
    corpus = load_corpus(Store(eval_store), eval_weeks(cfg.eval))
    existing = read_pool(eval_dir)
    rows = build_pool(
        corpus,
        rankings,
        depth=cfg.eval.pool_depth,
        random_per_week=cfg.eval.random_per_week,
        seed=cfg.eval.seed,
        existing=existing,
    )
    write_pool(eval_dir, rows)
    for week in eval_weeks(cfg.eval):
        typer.echo(f"  {week}  {sum(r['week'] == week for r in rows):>4} papers to label")
    typer.echo(f"Pool: {len(rows)} papers ({len(rows) - len(existing)} new)")


@eval_app.command("status")
def eval_status(config: Path = ConfigOption, eval_dir: Path = EvalDirOption) -> None:
    """Labeling progress per week."""
    from radar.evaluation.pool import progress, read_labels, read_pool
    from radar.evaluation.weeks import split_weeks

    cfg = _load(config)
    pool = read_pool(eval_dir)
    if not pool:
        typer.echo("No pool yet: run `radar eval pool`.")
        raise typer.Exit(code=1)
    labels = read_labels(eval_dir)
    _, test = split_weeks(cfg.eval)
    for week, (done, total) in progress(pool, labels).items():
        tag = "test" if week in test else "tune"
        typer.echo(f"  {week} ({tag})  {done:>4}/{total:<4}")
    done = sum(r["id"] in labels for r in pool)
    typer.echo(f"Labeled {done} of {len(pool)} pool papers")


@eval_app.command("benchmark")
def eval_benchmark(
    config: Path = ConfigOption,
    eval_store: Path = EvalStoreOption,
    eval_dir: Path = EvalDirOption,
    final: bool = typer.Option(
        False, "--final", help="Also score the held-out test weeks. Run once, at the end."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Score every ranker on the labeled weeks and write eval/results.json."""
    import json

    from radar.evaluation.benchmark import run_benchmark
    from radar.evaluation.pool import RESULTS_FILE, read_labels, read_pool

    _setup_logging(verbose)
    cfg = _load(config)
    pool = read_pool(eval_dir)
    labels = read_labels(eval_dir)
    if not labels:
        typer.secho("No labels yet: rate papers on the dashboard's Label page.", fg="red", err=True)
        raise typer.Exit(code=1)
    results = run_benchmark(cfg.eval, _eval_rankings(cfg, eval_store), pool, labels, final=final)
    (eval_dir / RESULTS_FILE).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    split = "test" if final else "tune"
    summary = results["summary"].get(split)
    weeks = results["labeled_weeks"][split]
    if not summary:
        typer.echo(f"No fully labeled {split} weeks yet.")
        return
    typer.echo(f"{split} weeks: {', '.join(weeks)}")
    typer.echo(f"{'ranker':<20} {'nDCG@10':>16} {'P@10':>6} {'R@20':>6} {'vs production':>16}")
    for name, m in sorted(summary.items(), key=lambda kv: -(kv[1]["ndcg@10"]["mean"] or 0)):
        nd, dl = m["ndcg@10"], m["delta_ndcg@10"]
        typer.echo(
            f"{name:<20} {nd['mean']:.3f} [{nd['lo']:.2f},{nd['hi']:.2f}] "
            f"{m['p@10']['mean']:>6.2f} {m['r@20']['mean'] or 0:>6.2f} "
            f"{dl['mean']:+.3f} [{dl['lo']:+.2f},{dl['hi']:+.2f}]"
        )


if __name__ == "__main__":
    app()
