# Paper Radar — Codex / Claude Code Implementation Instructions

## Role

Act as a senior Python engineer building a reliable research-information pipeline.

Your objective is **not** to produce the largest amount of code quickly.

Your objective is to create a maintainable tool that:
- discovers recent scientific papers,
- ranks them,
- supports human selection,
- deeply analyzes selected papers with traceable evidence,
- supports editorial drafting,
- preserves a durable processing history.

Read `00_PRODUCT_AND_ARCHITECTURE.md` and `02_SCORING_PROMPTS_EVALS.md` before implementing.

---

# 0. Non-negotiable working rules

1. Inspect the repository before changing anything.
2. Do not delete or rewrite working modules just to impose a preferred architecture.
3. Reuse existing project conventions when reasonable.
4. Keep commits/changes small and logically scoped.
5. Do not put API keys in source code.
6. Do not commit paper PDFs, caches, model responses or large datasets.
7. No silent exceptions.
8. No unbounded retries.
9. No network calls in ordinary unit tests.
10. Do not introduce LangGraph before the deterministic service functions are working and tested.
11. Do not add a vector database unless current scale proves SQLite + NumPy insufficient.
12. Do not use LLMs for deterministic tasks such as:
    - date filtering,
    - exact identifier matching,
    - DOI normalization,
    - state transitions,
    - arithmetic score aggregation.
13. Every persistent LLM output must validate against a typed schema.
14. Every scientific statement generated from a full paper should be traceable to evidence.
15. If a requested feature cannot be implemented safely/correctly, leave an explicit TODO and explain the blocker rather than faking behavior.

---

# 1. First action: repository reconnaissance

Before coding, inspect:

```text
.
├── pyproject.toml / requirements*.txt
├── uv.lock / poetry.lock / requirements lock files
├── src/
├── tests/
├── scripts/
├── migrations/
├── .github/
├── README*
├── .env.example
└── existing database / LLM / API utilities
```

Report:

```markdown
## Repository reconnaissance

### Existing stack
...

### Components that can be reused
...

### Conflicts with proposed architecture
...

### Minimal implementation path
...

### Files expected to change
...
```

Only then start implementation.

If the repository is empty, initialize the layout described below.

---

# 2. Target package layout

Prefer:

```text
paper-radar/
├── pyproject.toml
├── uv.lock
├── README.md
├── .env.example
├── .gitignore
├── alembic.ini
├── migrations/
├── src/
│   └── paper_radar/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── logging.py
│       │
│       ├── domain/
│       │   ├── models.py
│       │   ├── enums.py
│       │   ├── scoring.py
│       │   └── errors.py
│       │
│       ├── db/
│       │   ├── base.py
│       │   ├── models.py
│       │   ├── repositories.py
│       │   └── session.py
│       │
│       ├── sources/
│       │   ├── base.py
│       │   ├── arxiv.py
│       │   ├── openalex.py
│       │   ├── semantic_scholar.py
│       │   ├── huggingface.py
│       │   ├── crossref.py
│       │   ├── unpaywall.py
│       │   └── acl.py
│       │
│       ├── ingestion/
│       │   ├── normalize.py
│       │   ├── dedupe.py
│       │   ├── enrich.py
│       │   └── service.py
│       │
│       ├── ranking/
│       │   ├── topic_profile.py
│       │   ├── lexical.py
│       │   ├── embeddings.py
│       │   ├── triage.py
│       │   └── service.py
│       │
│       ├── llm/
│       │   ├── base.py
│       │   ├── client.py
│       │   ├── schemas.py
│       │   ├── prompts.py
│       │   └── telemetry.py
│       │
│       ├── fulltext/
│       │   ├── acquire.py
│       │   ├── parse.py
│       │   ├── chunks.py
│       │   ├── evidence.py
│       │   └── service.py
│       │
│       ├── analysis/
│       │   ├── structure.py
│       │   ├── claims.py
│       │   ├── experiments.py
│       │   ├── math_explainer.py
│       │   ├── limitations.py
│       │   ├── synthesis.py
│       │   └── service.py
│       │
│       ├── writing/
│       │   ├── angles.py
│       │   ├── post.py
│       │   └── service.py
│       │
│       └── ui/
│           ├── app.py
│           └── pages/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── fixtures/
│   └── golden/
│
└── data/                 # gitignored
```

Do not create all empty modules upfront if not needed.
Create them incrementally.

---

# 3. Configuration

Use `pydantic-settings`.

Example:

```python
class Settings(BaseSettings):
    database_url: str = "sqlite:///./data/paper_radar.db"

    arxiv_enabled: bool = True
    openalex_enabled: bool = True
    semantic_scholar_enabled: bool = True
    huggingface_enabled: bool = True

    openalex_api_key: SecretStr | None = None
    semantic_scholar_api_key: SecretStr | None = None
    hf_token: SecretStr | None = None

    llm_provider: str = "litellm"
    triage_model: str
    analysis_model: str
    writing_model: str
    embedding_model: str | None = None

    ingestion_window_days: int = 7
    max_llm_triage_candidates_per_run: int = 40
```

Create `.env.example`, never `.env`.

---

# 4. Domain models

Create typed domain objects independent of SQLAlchemy.

Minimum paper model:

```python
class PaperRecord(BaseModel):
    canonical_id: str | None = None

    title: str
    abstract: str | None = None
    authors: list[str] = []

    published_at: datetime | None = None
    updated_at: datetime | None = None

    arxiv_id: str | None = None
    doi: str | None = None
    semantic_scholar_id: str | None = None
    openalex_id: str | None = None
    acl_id: str | None = None

    source_name: str
    source_record_id: str
    source_url: str | None = None
    pdf_url: str | None = None

    categories: list[str] = []
    topics: list[str] = []

    venue: str | None = None
    publication_status: PublicationStatus = PublicationStatus.UNKNOWN

    code_urls: list[str] = []
    data_urls: list[str] = []
```

Avoid mutable defaults if not handled by Pydantic correctly in the chosen version.

---

# 5. Database schema

Use SQLAlchemy + Alembic.

Minimum tables:

## `papers`

Canonical record.

Important columns:
- `id`
- `canonical_key`
- `title`
- `normalized_title`
- `abstract`
- `published_at`
- `updated_at`
- `venue`
- `publication_status`
- `status`
- `created_at`
- `last_seen_at`

## `paper_identifiers`

```text
paper_id
namespace
value
```

Unique constraint on `(namespace, value)`.

Namespaces:
- arxiv
- doi
- semantic_scholar
- openalex
- acl
- hf

## `paper_sources`

Keep source provenance.

## `paper_authors`

Normalized enough for display/dedupe, without trying to solve global author disambiguation in MVP.

## `paper_scores`

Fields:
- score version;
- component scores;
- overall priority;
- confidence;
- evidence scope;
- reasons JSON;
- created_at.

## `paper_highlights`

Short evidence-backed interesting fragments/points.

## `analysis_runs`

- paper_id;
- status;
- prompt/version;
- model;
- started_at;
- completed_at;
- error.

## `analysis_items`

Structured outputs:
- contribution;
- method;
- experiment;
- result;
- limitation;
- math;
- glossary;
- open_question.

Each item can reference one or more evidence IDs.

## `llm_calls`

Telemetry only. Do not store secrets.

## `post_drafts`

- paper_id;
- version;
- title options;
- body;
- created_at;
- model/prompt version.

## `user_feedback`

- paper_id;
- label;
- value;
- optional note;
- created_at.

---

# 6. Source adapter contract

Define one shared protocol.

```python
class PaperSource(Protocol):
    name: str

    async def fetch_recent(
        self,
        *,
        since: datetime,
        until: datetime,
    ) -> AsyncIterator[PaperRecord]:
        ...
```

Optional enrichment contract:

```python
class PaperEnricher(Protocol):
    async def enrich(self, paper: PaperRecord) -> PaperEnrichment:
        ...
```

Do not make source adapters write directly to the database.

Flow:

```text
adapter -> domain object -> normalization -> dedupe -> repository persistence
```

---

# 7. arXiv adapter requirements

Use the official API.

The query must support:
- date range;
- relevant categories;
- optional topic terms;
- descending submitted/updated date.

Initial categories:

```python
ARXIV_CATEGORIES = {
    "cs.CL",
    "cs.AI",
    "cs.LG",
    "stat.ML",
    "cs.IR",
}
```

Do not rely exclusively on keyword terms because relevant papers may omit our preferred phrases.

Implement polite throttling.

Tests:
- Atom parsing;
- pagination;
- empty response;
- malformed field;
- rate limiting / transient errors;
- same arXiv ID with `v1` and `v2`.

---

# 8. OpenAlex adapter requirements

Use it for:
- recent work retrieval;
- query expansion;
- topics;
- DOI/source metadata.

Use explicit date filters.

Keep API key in configuration.

Persist OpenAlex ID.

Never assume OpenAlex publication date and arXiv submission date mean exactly the same thing. Preserve source-specific dates before choosing canonical display date.

---

# 9. Semantic Scholar adapter requirements

Use for enrichment rather than as the only discovery source.

Fields of interest:
- title;
- abstract;
- year/date if available;
- venue;
- external IDs;
- citation count;
- influential citation metadata if useful;
- references;
- open-access PDF metadata;
- code/data-related URLs if exposed;
- embeddings if enabled.

Respect rate limits.

Batch lookups where supported.

---

# 10. Hugging Face Papers adapter

Optional in first implementation, but high priority.

Collect:
- paper ID;
- upvotes / engagement;
- AI-generated HF summary only as third-party metadata;
- GitHub repo;
- project page;
- linked models/datasets/spaces.

Never treat the HF-generated summary as source truth for our final analysis.

Store it separately as an external annotation.

---

# 11. Deduplication algorithm

Implement in deterministic stages.

Pseudo-code:

```python
def find_existing(record):
    if record.arxiv_id:
        exact by canonical arxiv id

    if record.doi:
        exact by normalized DOI

    for external_id in known ids:
        exact identifier lookup

    candidate papers = recent/same-year title candidates

    similarity = normalized_title_similarity(...)
    author_overlap = ...

    if similarity >= strict_threshold and author_overlap >= threshold:
        return candidate

    return None
```

Normalize:
- case;
- Unicode;
- punctuation;
- repeated whitespace;
- DOI prefix/URL variants;
- arXiv version suffix.

Add tests for false-positive pairs with similar titles.

---

# 12. Daily ingestion service

Implement one idempotent application service:

```python
class IngestionService:
    async def run(self, since: datetime, until: datetime) -> IngestionRunResult:
        ...
```

Result:

```python
class IngestionRunResult(BaseModel):
    run_id: UUID
    fetched_by_source: dict[str, int]
    inserted: int
    updated: int
    deduplicated: int
    source_failures: dict[str, str]
    started_at: datetime
    completed_at: datetime
    status: RunStatus
```

One source failing must produce `PARTIAL_SUCCESS`, not rollback successful sources.

---

# 13. Ranking stages

Do not send every fetched paper straight to an LLM.

Sequence:

## Stage 1 — hard eligibility
- publication/update window;
- broad relevant categories/topics;
- language if explicitly configured;
- reject obviously unrelated material.

## Stage 2 — lexical/topic score
Deterministic.

Use topic profile definitions from `02_SCORING_PROMPTS_EVALS.md`.

## Stage 3 — embedding similarity
Compare:
- title + abstract embedding;
- positive topic prototypes;
- optionally already-liked papers.

Keep negative prototypes for common false positives, e.g.:
- "attribution" meaning feature attribution rather than authorship;
- artistic image style transfer rather than text style.

## Stage 4 — diversity
Avoid 15 near-identical papers occupying the top 20.

Use simple maximum marginal relevance or cluster-aware down-ranking.

## Stage 5 — LLM triage
Only top configurable candidates.

Return typed JSON.

---

# 14. No opaque single score

Persist all dimensions separately.

UI may show an overall priority score, but:
- component scores remain visible;
- reasons remain visible;
- confidence remains visible;
- score version remains visible.

Do not call the abstract-only stage `credibility`.
Call it:

```text
preliminary_scientific_signal
```

Deep full-text analysis may later produce:

```text
scientific_evidence_quality
```

---

# 15. LLM interface and structured outputs

Implement provider abstraction.

Preferred first implementation:
- LiteLLM SDK behind our own thin wrapper.

Do not leak LiteLLM objects into domain/business code.

Schemas are defined with Pydantic.

On validation failure:
1. retry once with validation error context;
2. if still invalid, mark structured task failed;
3. do not silently coerce arbitrary output.

Temperature:
- extraction/scoring: low;
- editorial angle generation: moderate;
- factual synthesis: low.

---

# 16. Prompt versioning

Prompts must not live as anonymous long strings inside service functions.

Use:

```text
prompts/
  triage_v1.md
  structure_v1.md
  experiments_v1.md
  synthesis_v1.md
  post_v1.md
```

or typed prompt constants with explicit version identifiers.

Persist prompt version with each LLM result.

---

# 17. Full-text acquisition

Create:

```python
class FullTextAcquirer:
    async def acquire(self, paper_id: int) -> FullTextArtifact:
        ...
```

Preference:
1. structured HTML;
2. markdown derived from structured HTML;
3. PDF.

Validate:
- content type;
- max size;
- non-empty content;
- expected paper identity when possible.

Hash all acquired artifacts.

Cache by content hash.

---

# 18. Evidence chunks

Create stable chunks.

Each:

```python
class EvidenceChunk(BaseModel):
    evidence_id: str
    paper_id: int
    section: str | None
    subsection: str | None
    page: int | None
    chunk_index: int
    text: str
    token_count: int
```

Chunk boundaries should prefer paragraph/section boundaries.

Do not split every N characters without structure unless no better parser output exists.

---

# 19. Deep-analysis service

Before LangGraph, implement an ordinary orchestrator:

```python
class DeepAnalysisService:
    async def analyze(self, paper_id: int) -> DeepPaperAnalysis:
        ...
```

Stages:

1. acquire full text;
2. parse;
3. build evidence index;
4. create paper outline;
5. extract claimed contributions;
6. extract methodology;
7. identify datasets;
8. identify baselines;
9. identify evaluation metrics;
10. extract experiments;
11. extract numerical results;
12. detect ablations/robustness checks;
13. identify limitations;
14. explain terminology;
15. explain mathematical operations/notation;
16. generate open questions;
17. assess reproducibility;
18. synthesize.

Each extraction must return evidence IDs.

---

# 20. Claim/evidence contract

Schema idea:

```python
class SupportedClaim(BaseModel):
    claim: str
    evidence_ids: list[str]
    confidence: float
    source_type: Literal[
        "paper_claim",
        "paper_result",
        "paper_method",
        "external_metadata",
        "model_interpretation",
    ]
```

Validation:

- `paper_claim`, `paper_result`, `paper_method` require at least one evidence ID;
- confidence range `[0,1]`;
- synthesis cannot cite nonexistent evidence IDs.

Add programmatic validation before saving.

---

# 21. Math explainer

Input:
- equation/notation chunk;
- neighboring method context.

Output:
- original symbol;
- plain-language meaning;
- operation step-by-step;
- why authors use it;
- what changes if a term grows/shrinks;
- assumptions;
- evidence IDs.

Never fabricate a missing definition of a symbol.

If undefined:
- return `definition_not_found`.

---

# 22. Editorial drafting

The writing model must consume the **validated analysis object**, not free-form model memory.

It may also receive selected evidence excerpts.

Required post-generation behavior:
- explain the problem first;
- define jargon when first used;
- distinguish author claims from established facts;
- explain experiments in readable terms;
- state what the results do and do not show;
- include practical implications;
- include at least one limitation/open question;
- avoid hype words unless directly justified;
- do not invent quotes;
- do not invent numerical values;
- do not claim "proved" when the experiment merely supports a claim.

Do not automatically publish.

---

# 23. CLI

Implement at minimum:

```bash
paper-radar db upgrade

paper-radar ingest --window 7d
paper-radar ingest --since 2026-08-01 --until 2026-08-08

paper-radar rank --window 7d

paper-radar list --status QUEUED

paper-radar analyze <paper-id>

paper-radar draft <paper-id>

paper-radar doctor
```

`doctor` checks:
- DB writable;
- configured sources;
- missing keys;
- LLM connectivity optionally;
- data directories;
- migration version.

---

# 24. Streamlit MVP

Pages:

```text
Inbox
Paper
Selected
Processed Library
Runs / Diagnostics
Settings (read-only config summary initially)
```

Do not put secrets into Streamlit session state.

Actions must call application services, not raw SQL from UI code.

---

# 25. Scheduling

The CLI command must be safe for external scheduling.

Document examples for:
- Windows Task Scheduler;
- cron.

Do not bake scheduling into import-time code.

If later using APScheduler, keep it in a separate deployment adapter.

---

# 26. Tests

## Unit tests
Required for:
- normalization;
- DOI normalization;
- arXiv ID normalization;
- title fingerprinting;
- dedupe;
- state transitions;
- score aggregation;
- schema validation;
- evidence validation.

## Contract tests
Use saved minimal sanitized fixtures for each external API response.

Do not hit real APIs in default CI.

## Integration tests
Use a temporary SQLite database.

Test:

```text
fixture source responses
 -> ingestion
 -> dedupe
 -> ranking
 -> queue
```

## LLM tests
Most tests should use a fake deterministic LLM client.

Live LLM tests:
- optional;
- tagged;
- excluded from default CI;
- small budget;
- never require them to merge ordinary code.

---

# 27. Golden-set evaluation

Create a small manually labeled dataset before tuning ranking.

File:

```text
tests/golden/paper_relevance.csv
```

Columns:

```text
paper_id
title
abstract
relevance_0_3
must_read
would_write_post
primary_topic
notes
```

Start with at least 50 examples, then grow toward 100–200.

Ranking metrics:
- Recall@20;
- Precision@10;
- NDCG@10;
- MRR for must-read papers.

Primary design goal:
- high recall for truly relevant papers;
- diversity within top results.

---

# 28. Deep-analysis evaluation

Use 10–20 manually inspected papers.

Measure:

### Evidence coverage
Percent of generated factual claims with at least one valid supporting evidence reference.

Target:
- 100% structural coverage.

### Supported-claim accuracy
Human check whether cited evidence actually supports the claim.

Initial target:
- >= 95%.

### Extraction completeness
Check whether system finds:
- dataset;
- baselines;
- metric;
- main result;
- limitations;
when those are actually present.

### Numeric fidelity
Numbers in output must match source evidence.

Any invented number is a critical failure.

---

# 29. Logging / observability

Use structured logs.

Every run:
- `run_id`;
- source;
- paper_id where relevant;
- operation;
- duration;
- status;
- retry number.

Never log:
- API keys;
- entire PDFs;
- unnecessary user text;
- huge LLM prompts by default.

Persist LLM cost/usage telemetry separately.

---

# 30. Error handling

Create explicit error types:

```text
SourceRateLimited
SourceUnavailable
SourceParseError
FullTextUnavailable
FullTextParseError
LLMValidationError
EvidenceValidationError
InvalidStateTransition
```

Distinguish retryable vs permanent failures.

---

# 31. CI quality gates

GitHub Actions should run:

```bash
uv sync --frozen
ruff check .
ruff format --check .
pyright  # or mypy
pytest
```

No production secrets.

No live provider dependencies.

---

# 32. Implementation order

Follow this order unless repository reconnaissance shows a strong reason not to.

## Milestone A
- project setup;
- config;
- domain enums/models;
- DB;
- migrations;
- repositories;
- CLI skeleton;
- tests.

## Milestone B
- arXiv adapter;
- ingestion;
- dedupe;
- idempotency;
- tests.

**Stop and demonstrate a working non-LLM ingestion CLI.**

## Milestone C
- OpenAlex;
- Semantic Scholar;
- source-failure isolation;
- enrichment.

## Milestone D
- topic profile;
- lexical score;
- embedding interface;
- deterministic ranking.

## Milestone E
- LLM wrapper;
- typed triage;
- score persistence;
- cost telemetry.

## Milestone F
- Streamlit Inbox / Paper detail.

**At this point validate whether the tool is useful before adding deep analysis.**

## Milestone G
- full-text acquisition;
- parsing;
- evidence chunks;
- PaperQA2 spike.

## Milestone H
- structured analysis;
- evidence checks;
- golden evaluation.

## Milestone I
- post generation;
- processed library.

## Milestone J
- optional LangGraph orchestration;
- only after existing analysis tests pass unchanged.

---

# 33. PaperQA2 spike instructions

Create a research branch or isolated module.

Do not integrate deeply first.

For 5 representative papers:
- index document;
- ask a fixed set of questions;
- capture evidence;
- measure retrieval quality manually.

Questions:

1. What is the main research question?
2. What are the claimed contributions?
3. Which datasets are used?
4. What are the strongest baselines?
5. Which evaluation metrics are used?
6. What is the main numerical result?
7. Are there ablations?
8. What limitations are explicitly stated?
9. Is code/data available?
10. What part of the paper would be hardest to explain to a non-specialist?

Produce:

```markdown
## PaperQA2 spike result

### Works well
...

### Fails / weak
...

### Integration recommendation
- use as evidence retriever / do not use / use only for ...
```

Only then decide.

---

# 34. Acceptance criteria for first usable MVP

MVP is complete only when all are true:

- [ ] `paper-radar ingest --window 7d` works.
- [ ] Running it twice creates zero duplicate papers.
- [ ] At least arXiv + OpenAlex + Semantic Scholar are integrated or the missing source has a documented blocker.
- [ ] One source failing does not abort successful ingestion from the others.
- [ ] Queue ranking works without requiring a large model for every paper.
- [ ] Score components and rationale are visible.
- [ ] User can mark a paper `SELECTED`, `SKIPPED`, `PROCESSED`.
- [ ] Streamlit displays an inbox and library.
- [ ] At least one selected paper can be fully analyzed.
- [ ] Analysis facts have evidence references.
- [ ] A post draft can be generated only from validated analysis.
- [ ] Unit/integration tests pass.
- [ ] `.env`, `data/`, PDFs and LLM caches are ignored by Git.
- [ ] README explains setup and daily usage.

---

# 35. What not to implement in the first pass

Do not prematurely build:
- multi-user authentication;
- Kubernetes;
- microservices;
- Kafka;
- Celery cluster;
- separate vector DB service;
- learned reranker without labels;
- browser extension;
- mobile app;
- automatic social-media publishing;
- autonomous code execution from linked paper repositories;
- generic multi-agent "research swarm".

The tool should first prove that it reliably surfaces the right papers.
