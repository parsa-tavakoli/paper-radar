# Paper Radar

A weekly recommender for arXiv papers: it ingests new papers in my fields every week, ranks them against a research-interest profile with scientific-text embeddings and a label-trained re-ranker, and shows the results on a public dashboard.

## Roadmap

**Current phase: 3 — Evaluation.** Phases 1 and 2 are complete: every Monday the pipeline ingests the week's new papers and ranks them against the seed papers, and the dashboard shows the results. Phase 3 measures how good that ranking is: the benchmark tooling is built and the hand-labeling is under way.

| Phase | Overview | Status |
|---|---|---|
| 0. Setup | Repo, `uv`, lint, tests, CI, config schema | ✅ Done |
| 1. Ingestion | arXiv API client, store, watermark, idempotent upserts, weekly GitHub Action (Mondays) | ✅ Done |
| 2. Ranking + dashboard v0 | Embedding cache, calibrated similarity scoring, This week and Archive pages | ✅ Done |
| 3. Evaluation | Backfill, Label page, pooled labels, benchmark, Metrics page | 🚧 In progress |
| 4. Learning from labels | Re-ranker, learning curve, gated retraining, model registry | ⏳ Planned |
| 5. ML engineering | FastAPI, Docker, monitoring, Health page | ⏳ Planned |
| 6. Go public + polish | Deployed public dashboard, README, architecture diagram, demo GIF | ⏳ Planned |
| Optional | BERTopic Trends page | ⏳ Planned |
| Optional | Local LLM-as-judge: open models via Ollama, validated against human labels | ⏳ Planned |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras        # extras: embed (sentence-transformers, torch), dashboard (streamlit)
uv run radar check-config
uv run pytest
```

Enable the git hooks once:

```bash
uv run pre-commit install
```

## How ingestion works

The [weekly workflow](.github/workflows/weekly.yml) runs every Monday at 04:17 UTC, after arXiv's last announcement of the week (Sunday 20:00 US Eastern), with a backup run at 10:17 UTC in case GitHub drops the first (it runs schedules best-effort). If the early run happened, the backup finds nothing new and commits nothing. Each run:

1. Reads the watermark: the time of the last successful run.
2. Queries the arXiv API for papers in the configured categories submitted since then, 200 per page, 3 seconds between requests.
3. Merges them into the store by arXiv ID. New papers are added; a newer version replaces the stored one but keeps its original `first_seen` date, so it is never treated as new twice.
4. Moves the watermark forward, only if every step succeeded.
5. Commits the changes to the `data` branch.

Design choices:

- **Idempotent.** Repeating a run changes nothing, so a failed week is safely caught up by the next run.
- **7-day overlap.** Each run re-fetches the week before the watermark, because a paper only appears in the API once announced, which can be days after its submission time (weekends, holidays).
- **Fails loudly.** API errors and empty pages mid-result are retried with exponential backoff; HTTP 429 (arXiv throttling, which comes in bursts of a minute or more) backs off from 60 s up to 10 min and honors `Retry-After`. If retries run out, the job fails, the watermark stays put and GitHub sends an email.
- **Known limitation.** The API's `lastUpdatedDate` filter behaves exactly like `submittedDate` (verified: identical result sets), so revisions of older papers cannot be found by date. New papers, which are what the radar ranks, are all captured.

The workflow can also be started by hand from the Actions tab (**Weekly pipeline → Run workflow**), optionally with a start date.

### The `data` branch

Data lives on its own branch, separate from the code, so the stateless CI runner has somewhere to persist it:

```
papers/2026-W47.parquet        one file per ISO week of first publication
embeddings/<model>/*.parquet   cached embeddings, same partitions (plus seeds)
scores/2026-W47.parquet        score, closest seed and profile hash per paper
seeds/seeds.parquet            seed paper metadata; calibration.json: per-seed score scaling
state/watermark.json           time of the last successful run
state/runs.jsonl               one line per run (ingest and score): counts, duration
```

Partitioning by publication week means each weekly commit mostly touches the newest file, which keeps the git history small.

To inspect it locally:

```bash
git fetch origin data && git worktree add data origin/data
```

```bash
uv run radar stats --data-dir data
```

### Running ingestion locally

```bash
uv run radar ingest --data-dir data                                     # since the watermark
uv run radar ingest --data-dir data --since 2026-11-01 --until 2026-11-08  # a specific range
```

## How ranking works

After ingestion the same workflow runs `radar score`:

1. **Seed papers.** The profile is a list of seed papers in [config.yaml](config.yaml) (15 broad AI/ML papers: Transformer, scaling laws, diffusion, CLIP, SAM, PPO, GCN, sparse autoencoders, ...). Their titles and abstracts are fetched from the arXiv API once and stored in `seeds/seeds.parquet`.
2. **Embeddings.** Title and abstract of every paper and seed are embedded with [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions, 512-token context, so most abstracts fit whole) and cached as float16 in `embeddings/`. Only papers not yet in the cache, or with a new version, are embedded, so a weekly run embeds just that week's papers.
3. **Scores.** Each paper is compared with each seed by cosine similarity and ranked by its best match. Raw similarity favours crowded areas: on real data, 45 of the top 100 papers matched a single seed (Latent Diffusion), because every diffusion paper looks alike to the model. So each seed's similarities are standardized (z-scores) against how stored papers typically relate to that seed. A paper ranks high when it is *unusually* close to some seed, which spreads the top 100 across 13 of the 15 seeds. The calibration is fit once per profile and saved, so scores don't drift from week to week. Similarity to the seed centroid is stored too, as a baseline for the Phase 3 benchmark.
4. **Profile hash.** Scores carry a hash of the model, the seed versions and the scoring method. Change any of them and the next run rescores everything (from cached embeddings, in seconds); otherwise only weeks with new papers are rewritten.

Scoring all 10,000 stored papers from scratch took under two minutes on a laptop CPU.

```bash
uv run radar score --data-dir data
```

## Dashboard

A [Streamlit](https://streamlit.io) app with four pages:

- **This week:** the top papers first stored in a given week, each with its closest seed paper as the reason, its score and the abstract.
- **Archive:** every stored paper in a sortable table, with text search and week and category filters.
- **Model & metrics:** the benchmark results (see below).
- **Label:** rate the benchmark pool, one paper at a time, with the keys 0, 1 and 2. Local only.

```bash
uv run streamlit run dashboard/app.py
```

It reads `data/` (set `RADAR_DATA_DIR` to change), so check out the data branch first. It is local for now; Phase 6 deploys it publicly.

## How the ranking is evaluated

"The top of the list looks sensible" is not a measurement, so Phase 3 builds an offline benchmark:

1. **Frozen benchmark weeks.** `radar eval backfill` loads 10 past weeks (2026-W38 to W47, about 30,000 papers) into a separate store, `data/eval/`. Each week is fetched once, so the weekly pipeline never changes what is being measured.
2. **Seven rankers**, all scoring the same weeks:
   - `bm25`: keyword search with the config keywords, no ML. The floor to beat.
   - `bge-small:centroid`, `bge-small:max`, `bge-small:max-z`: the production model with three scoring rules (mean of the seeds, closest seed, closest seed standardized). The last one is production.
   - `minilm:max-z`, `specter:max-z`: a smaller general model and [SPECTER](https://huggingface.co/sentence-transformers/allenai-specter), trained on scientific papers and their citations.
   - `rrf`: reciprocal rank fusion of BM25, bge-small and SPECTER.
3. **Pooling.** Rating 3,000 papers a week is impossible, so each week's pool is every ranker's top 20 plus 15 random papers ([TREC-style pooling](https://trec.nist.gov/)). The random sample estimates how many relevant papers a week has at all. The pool is shuffled and stores no ranker names or scores, so ratings can't favour a method.
4. **Labels.** Every pool paper is rated by hand on the Label page: 0 not relevant, 1 somewhat, 2 very relevant, using one written rule shown on the page. Ratings go to [eval/labels.csv](eval/labels.csv).
5. **Metrics.** Per week: nDCG@10 (graded, rewards very relevant papers at the top), P@10 and R@20. Means over weeks come with bootstrap 95% intervals, and each method's difference to production with a paired bootstrap interval.
6. **Held-out test weeks.** Methods are compared on the first 6 weeks. The last 4 are scored once, after the choice (`radar eval benchmark --final`), so the reported result isn't tuned to the data it is reported on.

```bash
uv run radar eval backfill     # once: fetch the benchmark weeks
uv run radar eval pool         # embed with all three models, build the pool to label
uv run radar eval status       # labeling progress
uv run radar eval benchmark    # metrics on the labeled tuning weeks -> eval/results.json
```

## Configuration

Edit [config.yaml](config.yaml): arXiv categories, seed papers (by arXiv ID) that define the interest profile, keywords, the embedding model, the dashboard list size, the benchmark weeks and pool size (`eval`), and ingestion settings (rate limit, retries, lookback and overlap). `uv run radar check-config` validates it.

## Project layout

```
src/radar/
├── config.py         typed config loading and validation
├── models.py         Paper record, arXiv ID parsing
├── arxiv_client.py   API client: paging, rate limiting, retries, Atom parsing
├── store.py          Parquet store, watermark, run log, DuckDB view
├── ingest.py         the ingestion run
├── embed.py          embedding model wrapper and per-week embedding cache
├── profile.py        seed papers and profile hash
├── rank.py           calibrated similarity scoring, score files
├── score.py          the scoring run
├── dashboard_data.py data loading and filters for the dashboard
├── evaluation/       Phase 3: backfill, rankers (BM25, embeddings, fusion), pool and labels, benchmark
└── cli.py            `radar` command (`radar eval ...` for the benchmark)
dashboard/            Streamlit app: app.py, views/ (This week, Archive, Model & metrics, Label)
eval/                 benchmark pool, hand labels, results.json
tests/                unit, end-to-end and dashboard tests (no network, fake embedding model)
.github/workflows/    ci.yml (lint + tests), weekly.yml (pipeline)
```

## Acknowledgement

Thank you to arXiv for use of its open access interoperability.

Paper Radar uses arXiv's public API and metadata, which arXiv releases under CC0. It is an independent project: it has not been reviewed or approved by arXiv and does not necessarily reflect arXiv's policies or opinions. Paper titles and abstracts link back to their pages on [arxiv.org](https://arxiv.org).
