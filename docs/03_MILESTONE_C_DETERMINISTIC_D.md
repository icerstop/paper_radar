# Paper Radar — Milestone C + deterministic Milestone D

## Goal

Continue development of **Paper Radar** after successful completion of Milestones A and B.

Current state:

- Python 3.12 + `uv`
- typed settings and domain models
- SQLAlchemy + SQLite
- Alembic migrations
- deterministic, idempotent arXiv ingestion
- provenance for source-specific metadata
- version-aware arXiv reconciliation
- structured CLI
- offline tests and CI

This iteration implements:

1. **Milestone C — OpenAlex + Semantic Scholar integration and reconciliation**
2. **Deterministic part of Milestone D — thesis-specific topic profile and explainable ranking**

Do **not** implement yet:

- LLM triage
- LiteLLM
- OpenAI / Gemini / Anthropic integration
- LangChain / LangGraph
- PaperQA2
- PDF/full-text analysis
- Streamlit
- post generation
- learned reranking
- external vector databases

The target end state is a reliable multi-source scholarly corpus and an explainable deterministic ranking system.

---

## 1. Inspect the current implementation first

Before editing anything, inspect:

- database schema
- migrations
- repositories
- domain models
- ingestion service
- arXiv adapter
- normalization
- CLI
- settings
- tests
- CI

First produce:

```markdown
## Current-state assessment

### Milestones A/B architecture

### Components reusable for Milestone C

### Schema changes required

### Risks in multi-source reconciliation

### Proposed implementation path
```

Then continue implementation without waiting for confirmation unless there is a genuine blocker.

---

## 2. OpenAlex integration

Implement an official OpenAlex adapter.

Its role:

1. discover recent scholarly works
2. enrich/reconcile papers already known from arXiv

Verify the **current official OpenAlex API documentation** before implementation.

Collect where available:

- OpenAlex work ID
- DOI
- title
- authors
- publication date
- primary location/source
- venue
- work type
- topics
- concepts if still exposed
- open-access status
- cited-by count
- referenced works count
- landing page
- OA location
- full-text metadata
- retraction/removal metadata if exposed

Do not assume every field exists.

Persist source-specific identifiers and provenance.

---

## 3. Semantic Scholar integration

Implement Semantic Scholar primarily as an **enrichment provider**, not the sole discovery source.

Verify the **current official Semantic Scholar API** and supported fields/batch endpoints.

Collect where available:

- Semantic Scholar paper ID
- external IDs
- DOI
- arXiv ID
- title
- abstract
- authors
- publication date/year
- venue
- citation count
- influential citation metadata where available
- references metadata where useful
- open-access PDF metadata
- fields of study/topics
- embedding metadata only if explicitly useful

Prefer batch operations where supported.

Use:

- explicit timeouts
- bounded retries
- exponential backoff
- provider-specific error mapping
- correct rate-limit handling

---

## 4. Canonical reconciliation

This is the most important part of Milestone C.

Never reconcile records using title similarity alone.

Priority:

```text
canonical arXiv ID
DOI
trusted external-ID mappings
strict title + author reconciliation fallback
```

Identifier matches must still be sanity-checked if metadata is contradictory.

If a source claims a DOI belongs to a completely unrelated title/authors, do **not** silently merge.

Create an explicit conflict/rejection path.

---

## 5. Metadata provenance

OpenAlex and Semantic Scholar must not blindly overwrite arXiv metadata.

Preserve enough provenance to answer:

> Where did this value come from?

At minimum preserve source-specific values for:

- title
- abstract
- publication date
- updated date
- venue
- DOI
- external IDs
- URLs
- publication status

Define deterministic canonical-field precedence rules.

### arXiv ID

arXiv is authoritative for its own identifier and versions.

### DOI

Prefer a DOI confirmed by multiple sources or an authoritative publication source.

### Abstract

Do not overwrite an existing arXiv abstract with a different external abstract without preserving both.

### Dates

Do not collapse:

```text
arXiv submitted
arXiv updated
publisher publication date
OpenAlex publication date
```

into one ambiguous date.

### Citation counts

Treat citation count as time-sensitive provider metadata.

Persist:

```text
value
source
observed_at
```

Do not treat it as immutable canonical metadata.

---

## 6. Multi-source ingestion behavior

The ingestion service must isolate provider failures.

Example:

```text
arXiv              OK
OpenAlex           OK
Semantic Scholar   RATE LIMITED
```

Expected result:

```text
PARTIAL_SUCCESS
```

Successful data must remain committed.

A provider failure must not discard valid data from another provider.

Persist enough diagnostics to determine:

- source
- error type
- retry count
- timestamps
- run status

If durable ingestion-run history does not exist, evaluate whether adding `ingestion_runs` / `source_run_results` is justified.

Do not add unnecessary tables if equivalent observability already exists.

---

## 7. Source adapter isolation

Maintain clean boundaries such as:

```python
PaperSource
PaperEnricher
```

or equivalent abstractions consistent with the existing implementation.

Adapters must not:

- manipulate UI code
- contain ranking logic
- decide editorial relevance
- leak provider-specific response objects into business logic

Preferred flow:

```text
source API
    ↓
source/domain representation
    ↓
normalization
    ↓
reconciliation
    ↓
repository persistence
```

---

## 8. Deterministic topic profile

Create a configurable topic profile, for example:

```text
config/topic_profiles/thesis_ai_nlp_v1.yaml
```

Strong priority topics:

- Authorship Attribution
- Authorship Verification
- stylometry
- author/writer identification
- writing-style representation
- author embeddings
- Text Style Transfer
- author-style imitation
- AI-generated text detection
- machine-generated text detection
- LLM-generated text detection
- synthetic-text detection
- text provenance
- watermarking

Secondary topics:

- NLP
- LLM evaluation
- interpretability / xAI
- multilingual NLP
- representation learning
- text generation
- embeddings
- retrieval / RAG
- agents

---

## 9. Ambiguous terminology

Handle false-positive meanings explicitly.

For example, `attribution` may mean:

```text
authorship attribution
```

or:

```text
feature attribution
integrated gradients
SHAP
model explainability attribution
```

Likewise `style transfer` may refer to image/artistic style transfer.

Use negative-context penalties rather than simplistic global exclusion.

Examples:

```text
"authorship attribution using..."
    -> strong positive

"feature attribution for transformer..."
    -> negative authorship relevance

"text style transfer..."
    -> strong positive

"neural artistic image style transfer..."
    -> negative textual-style relevance
```

Add regression tests.

---

## 10. Lexical relevance

Implement a deterministic precursor of `thesis_relevance`.

It may combine:

- exact phrase matches
- normalized token matches
- positive-topic weights
- secondary-topic weights
- negative-context penalties
- stronger weighting for title than abstract-only matches
- topic/category metadata

Do not pretend this is the final scientific relevance score.

Expose contributing factors.

Example:

```json
{
  "score": 83,
  "reasons": [
    {
      "feature": "phrase",
      "value": "authorship verification",
      "location": "title",
      "contribution": 35
    },
    {
      "feature": "topic",
      "value": "stylometry",
      "location": "abstract",
      "contribution": 20
    }
  ]
}
```

Explainability is mandatory.

---

## 11. Embedding interface

Design the abstraction for future semantic ranking.

If embeddings can be introduced cleanly without unnecessary infrastructure, implementation is acceptable.

Otherwise:

- create the interface
- keep lexical ranking fully operational
- document embeddings as the next step

Do **not** add:

- Pinecone
- Qdrant
- Weaviate
- Elasticsearch solely for vectors

At this scale prefer a future approach such as:

```text
SQLite-stored vectors + NumPy
```

If embeddings are implemented now, the model must be configurable.

---

## 12. Ranking CLI

Add a workflow conceptually equivalent to:

```bash
paper-radar rank --window 7d
```

It should:

1. select eligible recent papers
2. compute/recompute deterministic relevance
3. persist score version
4. retain score reasons
5. output concise ranked results

Also add a human-readable list command if it fits the current CLI:

```bash
paper-radar list --window 7d --limit 20
```

Do not overbuild terminal UI.

---

## 13. Score versioning

Persist at least:

- score type
- score value
- scoring/profile version
- timestamp
- reasons/features

Re-running after algorithm changes must not destroy the ability to explain previous rankings.

Either:

1. retain historical score runs, or
2. replace only scores from the exact same score/profile version

Document the selected behavior.

---

## 14. Citation count and prestige

Citation count may be stored.

Do **not** materially reward citation count for papers published within the last week.

Do not use:

- famous authors
- famous institutions
- raw citation count

as proxies for scientific quality.

Scientific evidence quality will be assessed later from full text.

---

## 15. Data-model evolution

Add new Alembic migrations.

Do not edit the original migration in place unless there is a very strong project-local reason.

Potential structures include:

```text
paper_scores
paper_topics
provider_observations
ingestion_runs
```

but create only what materially supports:

- provenance
- time-varying metadata
- ranking history
- explainability
- provider failure diagnostics

---

## 16. Testing requirements

Maintain the offline-test philosophy.

### OpenAlex

Test:

- recent-work response
- pagination
- missing abstract
- missing DOI
- topics
- OA metadata
- retryable error
- rate limit
- malformed response

### Semantic Scholar

Test:

- enrichment
- external-ID reconciliation
- missing fields
- batch response
- retryable error
- rate limit
- malformed response

### Reconciliation

Test:

- same arXiv ID from multiple sources
- same DOI
- arXiv + DOI mapping
- publisher version + preprint
- conflicting DOI metadata
- similar title but different authors
- similar title and same authors
- title changes across preprint versions
- rerun idempotency

### Ranking

Use examples such as:

**Strong positive**

```text
Authorship Verification Using Contrastive Style Embeddings
```

**Strong positive**

```text
Robust Detection of LLM-Generated Text Under Paraphrasing
```

**Strong positive**

```text
Cross-Domain Authorship Attribution with Large Language Models
```

**False-positive attribution**

```text
Feature Attribution Methods for Explaining Transformer Predictions
```

**False-positive style transfer**

```text
Improving Neural Artistic Style Transfer for Diffusion Models
```

**Secondary**

```text
Evaluating Multilingual Sentence Embeddings for NLP
```

Verify both order and explanations.

---

## 17. Regression requirements

All existing tests must continue to pass unless replaced intentionally by a stricter equivalent.

Do not reduce coverage to make new functionality pass.

---

## 18. Verification before completion

Run the project's equivalents of:

```bash
uv sync --frozen
ruff format --check .
ruff check .
mypy src/
pytest
```

Additionally verify:

1. clean database migration from zero
2. upgrade from Milestone B schema
3. arXiv fixture ingestion
4. OpenAlex integration
5. Semantic Scholar integration
6. one provider failing while others succeed
7. same-paper reconciliation across providers
8. repeated ingestion creates no canonical duplicates
9. deterministic ranking
10. ranking rerun is reproducible for the same profile/version

Fix discovered issues rather than only reporting them.

---

## 19. Expected result

The following workflow should conceptually work:

```bash
paper-radar db upgrade
paper-radar ingest --window 7d
paper-radar rank --window 7d
paper-radar list --window 7d --limit 20
```

Example:

```text
1. Cross-Domain Authorship Verification with Style Embeddings
   thesis relevance: 94
   reasons:
   + authorship verification in title
   + writing-style embeddings
   + cross-domain evaluation

2. Detecting LLM-Generated Text After Human Editing
   thesis relevance: 91
   reasons:
   + AI-generated text detection
   + robustness / post-editing
```

No LLM should be required.

---

## 20. Final report

Provide:

```markdown
# Milestone C/D implementation summary

## Current architecture after changes

## OpenAlex integration

## Semantic Scholar integration

## Reconciliation strategy

## Metadata provenance strategy

## Database migrations

## Deterministic ranking algorithm

## Score explainability

## CLI changes

## Tests added

## Verification results

## Data-quality conflicts discovered

## Known limitations

## Recommended next milestone
```

For `Recommended next milestone`, evaluate readiness for:

1. embeddings, if not implemented
2. LLM triage only for top deterministic candidates
3. first Streamlit Inbox

Do not implement those next-stage features during this task.

---

## Primary success criterion

> Paper Radar can ingest and reconcile recent scholarly records from multiple sources and generate an explainable thesis-specific ranking without using an LLM.
