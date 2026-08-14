# Paper Radar — Scoring, Prompts & Evaluation Specification

## 1. Purpose

This document defines how papers are:
- recognized as relevant,
- ranked,
- evaluated,
- deeply analyzed,
- converted into an editorial draft.

The system must avoid the common failure mode:

> "LLM reads an abstract, outputs 8.7/10 scientific quality, and nobody knows why."

Scores are multidimensional, versioned, evidence-backed and calibrated against user labels.

---

# 2. Topic profile

Keep topic configuration in data, not hardcoded conditionals.

Example YAML:

```yaml
profile_id: jakub_thesis_ai_nlp_v1

primary_topics:
  - name: authorship_attribution
    weight: 1.00
    phrases:
      - "authorship attribution"
      - "author attribution"
      - "authorship identification"
      - "writer identification"
      - stylometry
    related:
      - "author representation"
      - "writing style representation"
      - "author embeddings"

  - name: authorship_verification
    weight: 1.00
    phrases:
      - "authorship verification"
      - "same-author verification"
      - "author verification"
      - "same author"

  - name: text_style_transfer
    weight: 1.00
    phrases:
      - "text style transfer"
      - "textual style transfer"
      - "writing style transfer"
      - "style-controlled generation"
      - "style imitation"
      - "author style imitation"

  - name: ai_text_detection
    weight: 1.00
    phrases:
      - "AI-generated text detection"
      - "machine-generated text detection"
      - "LLM-generated text detection"
      - "AI text detection"
      - "synthetic text detection"
      - "text provenance"
      - "LLM watermarking"

secondary_topics:
  - multilingual_nlp
  - llm_evaluation
  - interpretability
  - explainable_ai
  - text_generation
  - text_classification
  - representation_learning
  - rag
  - agents

negative_contexts:
  - name: feature_attribution_not_authorship
    examples:
      - "feature attribution"
      - "integrated gradients"
      - "attribution method"
      - "Shapley attribution"

  - name: image_style_transfer
    examples:
      - "neural style transfer"
      - "image style transfer"
      - "artistic style transfer"
```

Negative contexts should down-rank false-positive meanings, not hard-block every occurrence.

---

# 3. Ranking dimensions

Use separate 0–100 values.

## A. `thesis_relevance`

Question:

> How useful is this paper for the target research area?

Subcomponents:

| Component | Weight |
|---|---:|
| Direct topic fit | 35 |
| Methodological usefulness | 20 |
| Dataset/evaluation usefulness | 15 |
| Connection to authorship/style/detection research | 20 |
| Reusability for thesis experiment design | 10 |

Output must explain the top 2–4 reasons.

---

## B. `editorial_interest`

Question:

> Is there a clear, explainable and potentially interesting story here?

Subcomponents:

| Component | Weight |
|---|---:|
| Clear hook | 20 |
| Surprising/counterintuitive result | 20 |
| Practical consequence | 20 |
| Broad relevance | 15 |
| Debate/controversy/question worth explaining | 15 |
| Ease of explaining without distorting | 10 |

Do not equate "sensational" with "interesting".

---

## C. `preliminary_scientific_signal`

This is abstract/metadata-stage only.

It is **not** a claim that the paper is scientifically valid.

Subcomponents:

| Component | Weight |
|---|---:|
| Research question/contribution is concrete | 20 |
| Evaluation appears to include meaningful baselines | 20 |
| Dataset/task scope seems adequate | 15 |
| Claims appear proportional to described evidence | 15 |
| Reproducibility signals available | 15 |
| Venue/status/external integrity metadata | 5 |
| Limitations/robustness signals visible in abstract/metadata | 10 |

Set lower confidence when only abstract-level evidence exists.

Do not strongly reward famous institutions/authors.

Do not meaningfully use citation count for a paper only days old.

---

## D. `reproducibility_signal`

At triage stage, based on available links/metadata.

At full-text stage, recompute.

Full version:

| Component | Weight |
|---|---:|
| Code availability | 20 |
| Data availability / clear public datasets | 15 |
| Method specification | 20 |
| Hyperparameters/training details | 10 |
| Evaluation protocol detail | 15 |
| Seeds/statistics/variance reporting | 10 |
| Clear license/run instructions/artifacts | 10 |

Missing artifacts are not always misconduct. Report absence rather than moralizing.

---

## E. `novelty_signal`

Question:

> Does the work plausibly introduce a distinct idea, evaluation setup, dataset or result relative to the recent local library?

Sources:
- paper's claimed novelty;
- semantic similarity to recent papers;
- references/related-work context;
- not citation count.

Subcomponents:

| Component | Weight |
|---|---:|
| Distinct research question | 20 |
| Distinct method/approach | 25 |
| New dataset/benchmark/evaluation | 20 |
| New empirical finding | 20 |
| Semantic distance from recent queue/library | 15 |

Call this a signal, not objective novelty.

---

# 4. Deep-analysis scientific dimensions

After full-text processing, add:

## `scientific_evidence_quality`

| Component | Weight |
|---|---:|
| Experimental design | 20 |
| Baseline quality | 15 |
| Evaluation metric suitability | 10 |
| Robustness / ablation / sensitivity analysis | 15 |
| Statistical reporting / uncertainty | 10 |
| Dataset validity / leakage control | 10 |
| Claim-evidence alignment | 15 |
| Limitations and scope discipline | 5 |

The LLM must return evidence IDs for each subscore.

If a component is not applicable:
- mark `not_applicable`;
- renormalize only if scoring policy explicitly allows it;
- do not silently assign full points.

---

# 5. Overall priority scores

Keep at least two profiles.

## Research priority

```text
0.45 * thesis_relevance
+ 0.15 * editorial_interest
+ 0.15 * preliminary_scientific_signal
+ 0.15 * reproducibility_signal
+ 0.10 * novelty_signal
```

## Post priority

```text
0.30 * thesis_relevance
+ 0.35 * editorial_interest
+ 0.15 * preliminary_scientific_signal
+ 0.10 * reproducibility_signal
+ 0.10 * novelty_signal
```

These are starting heuristics, not permanent truths.

Weights must be configuration.

---

# 6. Confidence

Every LLM-scored dimension returns:

```python
confidence: float  # 0..1
```

Confidence should drop when:
- abstract is missing;
- metadata conflicts;
- text is too vague;
- score depends on information not visible at current evidence scope;
- parser quality is poor;
- paper is non-English and model capability is uncertain;
- linked artifact cannot be verified.

Never use confidence merely as "how sure the model feels".

Prompt it to estimate **evidence sufficiency**.

---

# 7. Score evidence

Example schema:

```python
class ScoreReason(BaseModel):
    dimension: str
    reason: str
    evidence_scope: Literal["title", "abstract", "metadata", "full_text"]
    evidence_ids: list[str] = []
    direction: Literal["positive", "negative", "neutral"]
```

At abstract stage, full-text evidence IDs are absent.

At full-text stage, scores must cite evidence IDs.

---

# 8. Triage schema

```python
class TriageResult(BaseModel):
    summary_plain: str
    main_topic: str
    secondary_topics: list[str]

    thesis_relevance: int
    editorial_interest: int
    preliminary_scientific_signal: int
    reproducibility_signal: int
    novelty_signal: int

    confidence: float

    reasons: list[ScoreReason]

    why_read: list[str]
    possible_post_angles: list[str]

    potential_red_flags: list[str]

    needs_full_text_to_verify: list[str]
```

Validate all scores are 0–100.

---

# 9. Triage system prompt

Store as `triage_v1`.

```text
You are screening a newly published scientific paper for a researcher's reading queue.

You are NOT performing peer review from the abstract alone.

Your job is to estimate:
1. relevance to the configured research topics,
2. editorial interest,
3. preliminary scientific signal,
4. reproducibility signals visible in metadata,
5. plausible novelty signal.

Rules:
- Use only supplied title, abstract and metadata.
- Do not invent methods, datasets, results or limitations.
- If information is absent, say it requires full-text verification.
- Do not use author/institution prestige as a major quality proxy.
- Do not use early citation counts as a major quality proxy.
- Distinguish authorship attribution from ML feature attribution.
- Distinguish textual style transfer from image/artistic style transfer.
- Scores must be justified.
- Confidence means sufficiency of available evidence.
- Return only the requested structured schema.
```

---

# 10. Plain-language summary prompt requirements

The summary must answer:

1. What problem are the authors trying to solve?
2. What is their central idea?
3. What did they test?
4. What do they claim happened?
5. Why might it matter?
6. What still needs checking in the full paper?

Avoid:
- unexplained abbreviations;
- "leverages", "robust", "novel" as filler;
- saying a result was "proven";
- implying causality from correlation.

---

# 11. Full-paper structure extraction schema

```python
class PaperStructure(BaseModel):
    research_question: list[SupportedClaim]
    claimed_contributions: list[SupportedClaim]

    methods: list[SupportedClaim]
    datasets: list[SupportedClaim]
    baselines: list[SupportedClaim]
    metrics: list[SupportedClaim]

    experiments: list["Experiment"]
    results: list["Result"]
    ablations: list[SupportedClaim]

    stated_limitations: list[SupportedClaim]
    inferred_limitations: list[SupportedClaim]

    glossary: list["GlossaryItem"]
    math_items: list["MathExplanation"]

    open_questions: list[str]
```

`inferred_limitations` must use `source_type="model_interpretation"` and evidence showing why the inference is reasonable.

---

# 12. Experiment schema

```python
class Experiment(BaseModel):
    name: str
    purpose: str

    dataset_or_task: list[str]
    compared_methods: list[str]
    metrics: list[str]

    procedure_plain: str
    result_plain: str | None

    numeric_results: list["NumericResult"]

    evidence_ids: list[str]
```

---

# 13. Numeric-result schema

```python
class NumericResult(BaseModel):
    metric: str
    value: float | str
    comparator: str | None
    comparator_value: float | str | None
    direction: str | None

    evidence_ids: list[str]
```

Before saving, verify that every numeric string/value occurs in or can be deterministically derived from cited evidence.

If not, reject the item.

---

# 14. Glossary schema

```python
class GlossaryItem(BaseModel):
    term: str
    definition_plain: str
    why_it_matters_here: str
    evidence_ids: list[str]
```

Explanation target:
- technically competent reader,
- not necessarily a specialist in the subfield.

---

# 15. Math explanation schema

```python
class MathExplanation(BaseModel):
    label: str
    original_expression: str | None
    symbols: list["SymbolMeaning"]
    explanation_steps: list[str]
    intuition: str
    purpose_in_method: str
    assumptions: list[str]
    evidence_ids: list[str]
    unresolved_symbols: list[str]
```

System instruction:

```text
Never invent a symbol definition.
If the paper does not define it in retrieved evidence, add it to unresolved_symbols.
Explain operations conceptually before giving formal detail.
```

---

# 16. Claim extraction prompt

```text
Extract claims from the provided evidence chunks.

For each claim:
- preserve the scope and uncertainty used by the authors;
- classify it as method, result, contribution or limitation;
- cite one or more evidence IDs;
- do not merge two claims if they require different evidence;
- do not strengthen words such as "suggests", "may", "outperforms on dataset X"
  into universal claims;
- keep numerical values exactly faithful to evidence.

Return structured output only.
```

---

# 17. Experiment analysis prompt

The model must explicitly answer:

```text
What hypothesis/question is this experiment testing?
What is varied?
What is held fixed?
What dataset/task is used?
What are the baselines?
What metric decides success?
What is the observed result?
How large is the improvement/difference?
Is uncertainty reported?
Does this experiment actually support the associated claim?
What alternative explanation remains?
```

If the paper does not answer a question:
- return `not_reported`.

---

# 18. Scientific evidence review prompt

```text
Evaluate the paper's evidence, not its prestige.

Inspect:
- whether baselines match the claim;
- whether dataset selection is appropriate;
- whether evaluation metrics measure the claimed property;
- whether test contamination/leakage risks are addressed;
- whether hyperparameters/search budget create an unfair comparison;
- whether multiple datasets/domains/languages are used when generality is claimed;
- whether ablations isolate the proposed contribution;
- whether random seeds / variance / confidence intervals / significance are reported when relevant;
- whether negative results are omitted or scope is overstated;
- whether limitations are acknowledged.

Every criticism must cite evidence or explicitly state that it is an inference from missing reporting.
```

---

# 19. Editorial synthesis object

Before writing prose, create a structured "editorial packet":

```python
class EditorialPacket(BaseModel):
    one_sentence_takeaway: str

    problem_plain: str
    contribution_plain: str
    experiment_story_plain: str
    main_result_plain: str

    what_is_new: list[str]
    what_is_not_proven: list[str]
    limitations: list[str]

    useful_definitions: list[GlossaryItem]
    useful_math: list[MathExplanation]

    practical_uses: list[str]
    questions_and_answers: list["QAItem"]

    post_angles: list["PostAngle"]

    source_claims: list[SupportedClaim]
```

Post generator reads this object.

---

# 20. Post angle schema

```python
class PostAngle(BaseModel):
    title_seed: str
    thesis: str
    target_reader: str
    why_interesting: str
    supporting_claim_ids: list[str]
    risk_of_overstatement: str
```

Generate several angles, for example:
- direct paper explainer;
- surprising result;
- implication for journalists;
- implication for AI detection;
- implication for authorship research;
- methodological caution;
- "what this does not prove".

---

# 21. Post generation prompt

```text
Write a readable Polish post/article based ONLY on the validated editorial packet.

Audience:
a generally educated reader interested in AI, not necessarily an NLP researcher.

Requirements:
- open with the actual problem or interesting finding;
- explain jargon at first use;
- explain the key experiment as a story: setup -> comparison -> measurement -> result;
- explain important math only when it helps understand the method;
- distinguish the authors' claims from your interpretation;
- state what the evidence does NOT establish;
- include at least one limitation/open question;
- use numerical results only when present in the packet;
- do not invent quotes;
- do not invent examples supposedly used by the authors;
- avoid empty AI-marketing phrases;
- avoid "researchers proved" unless the evidence truly supports that wording.

The article should make the writer sound informed because the explanation is precise,
not because it uses more jargon.
```

---

# 22. "Interesting fragments" extraction

Do not simply select the longest paragraphs.

Rank candidate fragments/ideas for:
- central methodological insight;
- clearest experiment description;
- surprising quantitative result;
- counterintuitive limitation;
- unusually useful definition;
- statement with direct practical consequence;
- important caveat.

Store:
- short excerpt or paraphrase;
- evidence ID;
- why interesting;
- category.

Avoid excessive verbatim copying.

---

# 23. Human feedback labels

Minimum:

```text
MUST_READ
INTERESTING
MAYBE
IRRELEVANT

WOULD_POST
WOULD_NOT_POST

GOOD_SUMMARY
BAD_SUMMARY

GOOD_ANALYSIS
BAD_ANALYSIS
```

Feedback should influence ranking only after it is stored and versioned.

Never overwrite historical score runs when weights/model change.

---

# 24. Ranking evaluation

Build a human-labeled golden set.

Recommended labeling scale:

```text
0 = unrelated
1 = loosely related / background
2 = useful
3 = directly important / must inspect
```

Primary metrics:

## Recall@20
Most important initially.

Question:
> Of papers the user marked 3, how many appear in top 20?

## NDCG@10
Measures ordering quality when labels are graded.

## Precision@10
Prevents the queue from becoming noisy.

## Topic coverage
Top 20 should not collapse into one trendy micro-topic.

---

# 25. Calibration test

Group predicted score:

```text
0-20
21-40
41-60
61-80
81-100
```

Compare against actual user labels.

If 90-point papers are frequently rejected, the score is not calibrated.

Do not solve this only with more prompt wording.
Tune:
- weights;
- lexical/embedding features;
- model;
- score mapping.

---

# 26. A/B evaluation for prompts/models

When changing:
- prompt;
- model;
- retrieval strategy;
- score weights;

run both versions on the same frozen golden set.

Store:

```text
experiment_id
git_commit
prompt_version
model
dataset_version
metrics
notes
```

Do not judge improvements from 3 anecdotal papers.

---

# 27. Cost evaluation

For each pipeline stage store:

```text
papers_seen
papers_sent_to_llm
input_tokens
output_tokens
embedding_tokens
provider_cost
mean_latency
p95_latency
errors
```

Optimization priority:

1. reduce unnecessary LLM calls;
2. reduce context size with retrieval;
3. cache by content+prompt hash;
4. batch where provider supports it;
5. only then switch models solely for price.

---

# 28. Cache keys

LLM cache key should include:

```text
task_name
prompt_version
model
normalized_input_hash
schema_version
```

A prompt or schema update must invalidate the old result.

---

# 29. Common scientific-paper failure modes to check

Especially for AI/NLP:

- train/test contamination;
- benchmark leakage;
- weak/random baselines;
- comparing against outdated models;
- unequal compute/search budgets;
- cherry-picked datasets;
- one-language result generalized universally;
- no cross-domain evaluation;
- style transfer preserving content poorly;
- style metric measuring topic instead of style;
- authorship classifier learning publication/site/topic artifacts;
- author leakage across splits;
- same documents/near-duplicates crossing splits;
- AI-text detector tested only on models seen during development;
- detector performance collapsing after paraphrasing;
- accuracy reported without class balance;
- macro vs micro metric ambiguity;
- no confidence intervals/variance;
- LLM-as-a-judge without judge validation;
- human evaluation with too few annotators;
- inter-annotator agreement omitted;
- data licensing/provenance unclear.

These checks are hypotheses to investigate, not automatic accusations.

---

# 30. Thesis-specific checks

For Authorship Attribution / Verification:

- closed-set vs open-set;
- attribution vs verification formulation;
- number of authors;
- number of texts per author;
- document length;
- topic confounding;
- source/portal confounding;
- chronological split;
- cross-domain split;
- cross-topic split;
- same-author pair construction;
- negative pair construction;
- class imbalance;
- metrics: accuracy/F1 vs EER/AUC/c@1 where appropriate;
- calibration;
- embedding model;
- stylometric features;
- character/word/subword features;
- transformers/LLMs;
- cross-lingual transfer.

For Text Style Transfer:

- definition of style;
- content preservation;
- style strength;
- fluency;
- human evaluation;
- automatic style classifier circularity;
- author impersonation vs broad stylistic attributes;
- training leakage;
- controllability;
- diversity;
- evaluation robustness.

For AI-generated text detection:

- generator models used;
- unseen-model generalization;
- temperature/sampling settings;
- human vs machine domain match;
- paraphrase/adversarial robustness;
- multilingual behavior;
- false-positive rate;
- calibration;
- document length sensitivity;
- watermark assumptions;
- post-editing by humans;
- distribution shift.

---

# 31. Deep-analysis quality gates

Reject final analysis if any are true:

- factual claims exist without evidence;
- cited evidence ID is invalid;
- numeric value cannot be found/derived;
- full-text parser confidence is below threshold and result fails manual fallback;
- title/identity mismatch is detected;
- model output schema is invalid after bounded retry.

Mark result as:

```text
NEEDS_REVIEW
```

rather than pretending success.

---

# 32. Minimum output for a selected paper

The UI should expose:

```markdown
# One-sentence takeaway

# What problem does the paper solve?

# What is actually new?

# How does the method work?

# Key terms explained

# Math explained

# Experiments
- experiment 1
- experiment 2
...

# Main numerical results

# What do these results support?

# What do they NOT prove?

# Strengths

# Weaknesses / limitations

# Reproducibility

# Why this matters for the thesis

# Possible practical uses

# Questions worth asking

# 3–5 possible post angles

# Evidence map
```

---

# 33. Versioning

Version:
- topic profile;
- scoring formula;
- prompt;
- schema;
- parser;
- embedding model;
- LLM model.

Historical paper score/analysis results must remain reproducible enough to explain why a paper was ranked on a given day.

---

# 34. Initial target thresholds

These are provisional targets to validate, not product promises.

Ranking:
- Recall@20 for manually labeled `3` papers: >= 0.90
- Precision@10: >= 0.60
- NDCG@10: track and improve against baseline

Deep analysis:
- evidence-reference presence: 100%
- human-verified support accuracy: >= 95%
- invented numeric values: 0 tolerated

Operational:
- duplicate canonical paper creation on rerun: 0
- failed source causing loss of successful-source results: 0
- secrets committed: 0
