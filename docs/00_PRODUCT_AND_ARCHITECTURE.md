# Paper Radar — Product & Architecture Specification

**Status:** implementation blueprint

**Target:** single-user research + editorial assistant for tracking recent AI/ML/NLP/xAI papers
**Primary use case:** discover papers from the last 7 days, rank them, explain them, let the user select papers for deep analysis, generate a readable post, and keep a durable processed-paper library.

---

## 1. Product goal

Build a tool that continuously turns the stream of newly published scientific papers into a manageable, evidence-grounded reading queue.

The system must:

1. collect recent papers at least once per day;
2. cover broad AI/ML/xAI/NLP topics, with a strong configurable preference for:
   - Authorship Attribution,
   - Authorship Verification,
   - stylometry,
   - Text Style Transfer,
   - linguistic style representation,
   - AI-generated / machine-generated text detection,
   - LLM detection,
   - watermarking and provenance of generated text,
   - authorship/style embeddings,
   - multilingual authorship/style analysis,
   - related NLP/LLM evaluation and interpretability topics;
3. normalize and deduplicate records coming from multiple sources;
4. cheaply rank papers before downloading or deeply analyzing all of them;
5. show several independent scores instead of hiding everything behind one opaque number;
6. let the user explicitly select a paper for deep processing;
7. analyze the full text with traceable evidence;
8. explain:
   - the problem,
   - contribution,
   - methodology,
   - datasets,
   - experiments,
   - baselines,
   - metrics,
   - results,
   - mathematical notation,
   - limitations,
   - potential applications,
   - open questions;
9. produce a non-technical or moderately technical article/post draft grounded in the analysis;
10. move completed papers into a processed library while preserving the remaining queue;
11. remember user feedback so ranking can improve over time;
12. run idempotently and safely when scheduled repeatedly.

The tool must never present an LLM opinion as an objective scientific quality score without exposing the underlying evidence and uncertainty.

---

## 2. Core design principle: two separate pipelines

Do **not** analyze every new full paper with an LLM.

Use two pipelines.

### Pipeline A — Discovery / triage

Cheap and frequent.

```text
sources
  -> fetch metadata
  -> normalize
  -> deduplicate
  -> enrich metadata
  -> hard topic/date filters
  -> lexical + embedding ranking
  -> cheap LLM triage for finalists
  -> queue
```

Inputs:
- title,
- abstract,
- authors,
- categories/topics,
- publication/update date,
- venue/preprint metadata,
- links,
- code/data signals,
- community metadata where available.

Outputs:
- relevance score,
- editorial-interest score,
- preliminary scientific signal,
- topic tags,
- short plain-language summary,
- "why this may matter",
- confidence,
- ranking reasons.

Important: scientific credibility at this stage is **provisional** because the full method and experiments may not have been inspected.

### Pipeline B — Selected-paper deep analysis

Expensive and user-triggered.

```text
SELECTED
  -> acquire best full text
  -> parse sections
  -> build evidence index
  -> extract claims / methods / experiments / results
  -> explain math and terminology
  -> evaluate limitations and reproducibility
  -> produce evidence-backed synthesis
  -> user review
  -> generate post
  -> mark PROCESSED
```

This separation is mandatory.

---

## 3. Recommended data sources

Use source adapters behind one common interface.

### Tier 1 — required for MVP

#### arXiv
Role:
- primary source of very recent AI/ML/NLP preprints;
- date filtering;
- categories such as `cs.CL`, `cs.AI`, `cs.LG`, `stat.ML`, optionally `cs.IR`.

Implementation notes:
- use the official API rather than scraping search HTML;
- respect arXiv request etiquette and throttling;
- treat new versions of the same arXiv paper as the same canonical work;
- persist `published` and `updated` separately.

#### OpenAlex
Role:
- cross-source scholarly index;
- search across title/abstract/full text where indexed;
- publication date filters;
- topics;
- DOI / source / OA metadata;
- useful cross-check for canonical identity.

#### Semantic Scholar
Role:
- metadata enrichment;
- citations and references;
- paper recommendations;
- PDF/abstract metadata when available;
- optional SPECTER/SPECTER2 embeddings;
- author and venue information.

### Tier 2 — highly useful

#### Hugging Face Papers / Daily Papers
Role:
- AI-specific community curation;
- trending/upvote signal;
- links to GitHub repos, project pages, models, datasets and Spaces;
- useful editorial-interest feature.

Do not treat Daily Papers as a complete scientific index.

#### ACL Anthology
Role:
- authoritative publication source for ACL-family NLP/CL venues;
- especially important for authorship, stylometry, generation/detection and other NLP topics;
- use its supported Python/data access rather than fragile scraping.

#### Crossref
Role:
- DOI normalization;
- journal/conference metadata;
- post-publication metadata;
- retraction/update signals where deposited.

#### Unpaywall
Role:
- resolve lawful open-access full-text locations for DOI-based papers not available through arXiv.

### Tier 3 — later

#### OpenReview
Role:
- conference submissions/reviews/rebuttals for venues that expose them;
- interesting for deeper "how was this paper received?" analysis.

Do not make OpenReview mandatory for MVP.

---

## 4. Why not Google Scholar scraping

Do not build the product around scraping Google Scholar.

Reasons:
- brittle anti-bot behavior;
- unclear operational reliability;
- poor reproducibility;
- unnecessary because the required workflow can be covered by official/open scholarly APIs.

---

## 5. Full-text acquisition strategy

Preferred order:

1. arXiv HTML when available;
2. Hugging Face paper Markdown when it exposes arXiv HTML content;
3. ACL Anthology / publisher OA HTML when clearly available;
4. OA PDF from arXiv / ACL / Unpaywall;
5. user-provided PDF;
6. metadata-only fallback.

Persist:
- source URL,
- retrieval timestamp,
- content hash,
- license/access metadata where known,
- parser used,
- parser version.

Do **not** commit downloaded PDFs or full-text caches into Git.

Use:

```text
data/
  papers/
    <canonical_id>/
      source.html
      source.pdf
      parsed.json
      chunks.jsonl
```

and add the whole runtime data directory to `.gitignore`.

---

## 6. Parsing strategy

Prefer structured HTML over PDF when possible.

For PDF:
- first evaluate whether PaperQA2 can serve as evidence retrieval / parsing backend;
- otherwise use a robust parser such as Docling or another tested academic-document parser;
- preserve:
  - section title,
  - subsection title,
  - page number when available,
  - paragraph/chunk order,
  - table/figure captions,
  - equation text/LaTeX when recoverable.

Every chunk needs a stable local evidence identifier:

```text
paper_id:section:page:chunk_index
```

Example:

```text
2408.12345:4.2:7:003
```

---

## 7. Canonical paper identity and deduplication

Do not deduplicate only by title.

Priority:

1. exact canonical arXiv ID, ignoring version suffix;
2. DOI;
3. Semantic Scholar/OpenAlex identifier mapping;
4. normalized title + author signature + publication year;
5. high fuzzy-title similarity only as a fallback.

Store all source-specific identifiers in a mapping table.

A publisher version and an arXiv preprint should normally map to one canonical `paper`.

---

## 8. Paper lifecycle / state machine

Use explicit states.

```text
DISCOVERED
NORMALIZED
ENRICHED
SCORED
QUEUED
SELECTED
ANALYZING
ANALYZED
READY_TO_WRITE
POST_DRAFTED
PROCESSED

SKIPPED
FAILED_RETRYABLE
FAILED_PERMANENT
```

State changes must be validated.

Never use an uncontrolled free-text status field.

---

## 9. Recommended technical stack

### Baseline stack

- Python 3.12
- `uv` for dependency/environment management
- `httpx` for HTTP clients
- `pydantic` / `pydantic-settings` for schemas and configuration
- SQLAlchemy 2
- Alembic migrations
- SQLite for MVP
- Typer CLI
- Streamlit for the first usable dashboard
- LiteLLM as optional provider abstraction
- `tenacity` or equivalent for bounded retries
- `pytest`
- `pytest-asyncio`
- `respx` or equivalent HTTP mocking
- `ruff`
- static typing (`pyright` or `mypy`)

### Why SQLite first

This is initially a single-user research tool.

Expected data scale is small enough that:
- SQLite is sufficient for transactional metadata;
- paper embeddings can initially be stored as arrays/BLOBs and ranked with NumPy;
- a separate vector database is unnecessary at the beginning.

Migration path:
- PostgreSQL + pgvector only when scale, concurrent users or deployment actually requires it.

---

## 10. LLM architecture

Do not bind business logic to one provider.

Create an interface such as:

```python
class LLMClient(Protocol):
    async def structured(self, *, task: str, schema: type[T], messages: list[Message]) -> T:
        ...
```

Configuration:

```env
TRIAGE_MODEL=
ANALYSIS_MODEL=
WRITING_MODEL=
EMBEDDING_MODEL=
LLM_PROVIDER=
```

Use a small/cheap model for:
- abstract triage,
- tags,
- simple extraction,
- preliminary summaries.

Use a stronger model only for:
- selected-paper synthesis,
- difficult methods/math explanation,
- final editorial draft.

All LLM outputs that affect persistent state must be validated against typed schemas.

Store:
- model,
- provider,
- prompt version,
- input hash,
- response hash,
- token usage,
- cost if available,
- latency,
- retry count.

---

## 11. LangChain / LangGraph decision

### Do not use LangGraph for daily ingestion

Daily ingestion is predominantly deterministic ETL:

```text
fetch -> normalize -> dedupe -> enrich -> rank -> save
```

Plain Python services are easier to:
- test,
- replay,
- debug,
- keep idempotent.

### LangGraph is justified for selected-paper analysis

The deep-analysis workflow can benefit from:
- durable execution,
- checkpoints,
- retryable nodes,
- human-in-the-loop,
- resumability after the user selects or reviews a paper.

Potential graph:

```text
START
  -> acquire_full_text
  -> parse
  -> build_evidence_index
  -> extract_structure
  -> extract_claims
  -> analyze_experiments
  -> explain_terms_and_math
  -> assess_limitations
  -> synthesize
  -> HUMAN_REVIEW
  -> generate_post
  -> END
```

However:

**Do not introduce LangGraph until the same workflow works and is tested as ordinary Python functions/services.**

This prevents framework lock-in and makes failures easier to isolate.

---

## 12. PaperQA2 decision

Treat PaperQA2 as a candidate component, not the entire application.

Run an early spike:

1. choose 5 representative papers;
2. run PaperQA2 on them;
3. test whether it reliably retrieves evidence for:
   - central contribution,
   - dataset,
   - baselines,
   - evaluation metrics,
   - ablations,
   - limitations,
   - numerical results;
4. compare against a custom section-aware retriever.

Possible final role:
- evidence retrieval backend,
- scientific RAG/Q&A backend,
- metadata enrichment helper.

Keep our own:
- queue,
- state machine,
- scoring,
- user feedback,
- editorial workflow,
- post generation,
- persistence.

---

## 13. UI requirements for MVP

### Queue view

Columns:
- title,
- age,
- source,
- topic tags,
- thesis relevance,
- editorial interest,
- preliminary scientific signal,
- reproducibility signal,
- overall priority,
- confidence,
- code/data badges,
- status.

Controls:
- `Analyze deeply`
- `Save`
- `Skip`
- `Open source`
- `Why ranked?`

Filters:
- last 1 / 3 / 7 / 30 days,
- topic,
- score,
- source,
- has code,
- has data,
- status.

### Paper detail view

Show:
- bibliographic metadata;
- simple summary;
- scoring breakdown;
- evidence for scoring;
- links;
- deep analysis when available;
- methods;
- experiments;
- results;
- glossary;
- math explainer;
- limitations;
- "what is actually new?";
- "what would I question?";
- potential post angles.

### Library view

Processed papers with:
- generated drafts,
- analysis version,
- date processed,
- user notes,
- tags,
- search.

---

## 14. Scheduling

The ingestion command must be an idempotent CLI job:

```bash
paper-radar ingest --window 7d
```

Scheduling is external to business logic.

For local Windows:
- Windows Task Scheduler.

For Linux/server:
- cron/systemd timer or platform scheduler.

Do not rely on an always-running Python loop for the first version.

The same paper fetched repeatedly must update metadata without creating duplicates.

---

## 15. Reliability requirements

Every external source adapter must implement:

- timeout;
- bounded retries;
- exponential backoff;
- rate-limit handling;
- request identification where required/recommended;
- pagination;
- structured error mapping;
- local caching where appropriate.

A failure of one source must not fail the entire daily run.

Example:

```text
arXiv OK
OpenAlex OK
Semantic Scholar 429 -> retry exhausted
HF OK

RUN RESULT = PARTIAL_SUCCESS
```

Persist the failed enrichment task for retry.

---

## 16. Security and data hygiene

- no API keys in code;
- `.env` is gitignored;
- commit `.env.example`;
- never log secret values;
- sanitize URLs and filenames;
- set maximum PDF/file size;
- validate content type;
- do not execute code downloaded from paper repositories;
- do not automatically clone arbitrary GitHub repositories during ingestion;
- only fetch repository metadata until the user explicitly requests code analysis;
- keep user-generated drafts separate from source documents.

---

## 17. Scientific integrity rules

The application must distinguish:

- paper authors' claim;
- observed experimental result;
- model-generated interpretation;
- external metadata;
- user opinion.

Never convert:

> "The authors claim X"

into:

> "X is true"

without evidence.

For every deep-analysis factual statement, store supporting evidence IDs.

If support is weak:
- state uncertainty;
- do not invent missing experiment details;
- do not infer statistical significance when it was not reported.

A preprint must remain visibly marked as a preprint.

Retraction/update information, when found, must be surfaced prominently.

---

## 18. Copyright / repository hygiene

The repository should contain:
- code,
- configuration,
- schemas,
- test fixtures with minimal excerpts,
- synthetic test papers if needed.

The repository should not contain:
- downloaded paper PDFs,
- large scraped corpora,
- copyrighted full text,
- API response dumps containing unnecessary full text,
- secrets.

Store source provenance and links.

---

## 19. MVP phases

### Phase 0 — repository reconnaissance
Before editing:
- inspect the existing repo if one is provided;
- identify package manager, Python version, test stack, current modules;
- produce a short implementation-impact report;
- reuse existing conventions;
- do not create duplicate infrastructure.

### Phase 1 — deterministic ingestion
Implement:
- database;
- states;
- arXiv adapter;
- OpenAlex adapter;
- Semantic Scholar adapter;
- dedupe;
- CLI;
- tests.

No LLM required for Phase 1 completion.

### Phase 2 — ranking
Implement:
- configurable topic profile;
- lexical relevance;
- embeddings;
- metadata signals;
- LLM triage for finalists;
- score explanations.

### Phase 3 — usable queue UI
Implement Streamlit queue and paper detail.

At this point the tool should already be useful daily.

### Phase 4 — full-text analysis
Implement:
- acquisition;
- parsing;
- evidence chunks;
- structured extraction;
- synthesis;
- evaluation harness.

### Phase 5 — editorial workflow
Implement:
- post angles;
- draft generation;
- human review;
- processed library.

### Phase 6 — personalization
Use explicit user labels:
- must read,
- interesting,
- irrelevant,
- would post,
- processed.

Improve ranking through:
- weight tuning first;
- learned reranker only after enough labels exist.

---

## 20. Definition of success

The product is successful when:

1. a daily run can be repeated without duplicate papers;
2. a failed API does not corrupt the database;
3. the queue surfaces most manually judged high-value papers in the top results;
4. every score is explainable;
5. deep analysis can point to source evidence;
6. generated posts do not invent results;
7. the user can move a paper through the whole lifecycle without editing database rows manually;
8. cost and model usage are observable;
9. changing LLM providers does not require rewriting business logic;
10. full-text data is not accidentally committed.

---

## 21. References to inspect before implementation

Primary/official documentation:
- arXiv API: https://info.arxiv.org/help/api/
- OpenAlex developer docs: https://developers.openalex.org/
- Semantic Scholar API: https://www.semanticscholar.org/product/api
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- Unpaywall API: https://unpaywall.org/api
- ACL Anthology development/API: https://aclanthology.org/info/development/
- OpenReview API/docs: https://docs.openreview.net/
- Hugging Face Papers API behavior: inspect current Hugging Face Papers endpoints before implementation.
- LangGraph: https://docs.langchain.com/oss/python/langgraph/overview
- LiteLLM: https://docs.litellm.ai/

Useful open-source references:
- PaperQA2: https://github.com/Future-House/paper-qa
- arxiv-sanity-preserver: https://github.com/karpathy/arxiv-sanity-preserver

Do not blindly copy code. Check current licenses and dependency versions before reuse.
