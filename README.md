# Paper Radar

[![CI](https://github.com/icerstop/paper_radar/actions/workflows/ci.yml/badge.svg)](https://github.com/icerstop/paper_radar/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**A research-paper radar for a thesis: find new papers on arXiv, OpenAlex and Semantic Scholar, merge the duplicates and rank them by relevance, with every score explained.**

- **Multi-source ingestion:** arXiv categories, OpenAlex topic search and Semantic Scholar enrichment.
- **Provenance-preserving merge:** every provider payload is kept; conflicting identifiers are flagged, not silently merged.
- **Explainable ranking:** deterministic scoring from a TOML topic profile, with signed reasons and full score history.
- **Built to be trusted:** strict mypy, ruff, offline tests with sanitized fixtures, and Alembic migrations on SQLite.

## Overview

Paper Radar is a Python 3.12 command-line application that discovers recent scholarly
papers, reconciles records from multiple providers into a provenance-preserving SQLite
corpus, and produces an explainable deterministic ranking for an AI/NLP thesis workflow.

The current implementation covers Milestones A–C plus the deterministic portion of
Milestone D. It does not use an LLM, full text, a vector database, or a web UI.

## Set up

Install [`uv`](https://docs.astral.sh/uv/), then synchronize the locked environment:

```bash
uv python install
uv sync --frozen
```

Copy `.env.example` to `.env`. Replace the placeholder contact address in
`ARXIV_USER_AGENT`. OpenAlex and Semantic Scholar keys are optional for basic use but
recommended for larger request budgets and more predictable rate limits. Runtime data is
written under `data/`, which is intentionally excluded from version control.

Create a new database or upgrade an existing Milestone B database:

```bash
uv run paper-radar db upgrade
```

## Workflow

```bash
uv run paper-radar ingest --window 7d
uv run paper-radar rank --window 7d
uv run paper-radar list --window 7d --limit 20
```

Explicit half-open UTC intervals are also accepted:

```bash
uv run paper-radar ingest --since 2026-08-01 --until 2026-08-08
```

Ingestion uses enabled providers as follows:

- arXiv for category-based discovery and authoritative arXiv version metadata;
- OpenAlex for topic-profile discovery and exact-ID enrichment (a key is optional);
- Semantic Scholar for batched exact-ID enrichment.

Each accepted provider payload is retained as a source observation. Canonical records use
stable precedence rules, exact scholarly identifiers are preferred, and strict
title/author/year matching is only a fallback. Contradictory identifier claims are stored
as reconciliation conflicts instead of being silently merged. A failed or rate-limited
provider does not roll back records already committed by another provider.

`rank` applies the packaged `thesis_ai_nlp_v1` TOML topic profile. It weights title matches
more strongly than abstract or topic metadata and applies explicit negative-context
penalties for terms such as feature attribution and artistic image style transfer. Every
historical score retains its profile/algorithm version, normalized-input hash, feature
totals, and signed reasons. Citation counts are stored as time-varying observations but do
not affect this ranking.

Set `TOPIC_PROFILE_PATH` to load a custom validated TOML profile instead of the packaged
default.

## Development

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
```

Ordinary tests are offline and use sanitized arXiv, OpenAlex, and Semantic Scholar
fixtures. They cover clean and Milestone B migrations, provider pagination/retries/rate
limits, reconciliation conflicts, failure isolation, idempotency, score history, ranking
order, and explanations.

Live provider behavior is implemented against the current official
[OpenAlex API documentation](https://developers.openalex.org/) and
[Semantic Scholar Academic Graph API](https://api.semanticscholar.org/api-docs/graph).
