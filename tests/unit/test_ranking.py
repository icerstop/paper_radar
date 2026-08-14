"""Tests for versioned, deterministic lexical thesis relevance."""

from importlib.resources import files
from pathlib import Path

import pytest

from paper_radar.domain.scoring import (
    ContributionDirection,
    RankingDocument,
    RankingFeature,
    RankingLocation,
)
from paper_radar.ranking import (
    LEXICAL_ALGORITHM_VERSION,
    LexicalScorer,
    load_topic_profile,
    load_topic_profile_path,
)
from paper_radar.ranking.lexical import ranking_input_hash


@pytest.fixture(scope="module")
def scorer() -> LexicalScorer:
    return LexicalScorer(load_topic_profile("thesis_ai_nlp_v1"))


def test_default_profile_is_packaged_and_validated() -> None:
    resource = files("paper_radar.topic_profiles").joinpath("thesis_ai_nlp_v1.toml")
    profile = load_topic_profile()

    assert resource.is_file()
    assert profile.profile_name == "thesis_ai_nlp_v1"
    assert profile.profile_version == "1.1.0"
    assert profile.profile_id == "thesis_ai_nlp_v1:1.1.0"
    assert {rule.key for rule in profile.negative_contexts} == {
        "feature_attribution_context",
        "visual_style_transfer_context",
    }


def test_custom_profile_can_be_loaded_from_configured_path(tmp_path: Path) -> None:
    resource = files("paper_radar.topic_profiles").joinpath("thesis_ai_nlp_v1.toml")
    custom_path = tmp_path / "custom-profile.toml"
    custom_path.write_text(resource.read_text(encoding="utf-8"), encoding="utf-8")

    profile = load_topic_profile_path(custom_path)

    assert profile.profile_name == "thesis_ai_nlp_v1"
    assert profile.profile_version == "1.1.0"


def test_required_example_titles_have_expected_ranking_order(scorer: LexicalScorer) -> None:
    strong_titles = [
        "Authorship Verification Using Contrastive Style Embeddings",
        "Robust Detection of LLM-Generated Text Under Paraphrasing",
        "Cross-Domain Authorship Attribution with Large Language Models",
    ]
    secondary_title = "Evaluating Multilingual Sentence Embeddings for NLP"
    false_positive_titles = [
        "Feature Attribution Methods for Explaining Transformer Predictions",
        "Improving Neural Artistic Style Transfer for Diffusion Models",
    ]

    strong_scores = [scorer.score_fields(title=title).score for title in strong_titles]
    secondary_score = scorer.score_fields(title=secondary_title).score
    false_positive_scores = [
        scorer.score_fields(title=title).score for title in false_positive_titles
    ]

    assert min(strong_scores) > secondary_score
    assert secondary_score > max(false_positive_scores)


@pytest.mark.parametrize(
    ("title", "expected_rule"),
    [
        (
            "Feature Attribution Methods for Explaining Transformer Predictions",
            "feature_attribution_context",
        ),
        (
            "Improving Neural Artistic Style Transfer for Diffusion Models",
            "visual_style_transfer_context",
        ),
    ],
)
def test_ambiguous_false_positives_receive_explicit_penalties(
    scorer: LexicalScorer,
    title: str,
    expected_rule: str,
) -> None:
    result = scorer.score_fields(title=title)

    assert result.score == 0
    assert result.raw_score < 0
    assert result.negative_total < 0
    assert any(
        reason.rule_key == expected_rule
        and reason.feature is RankingFeature.NEGATIVE_CONTEXT
        and reason.direction is ContributionDirection.NEGATIVE
        and reason.contribution < 0
        for reason in result.reasons
    )


def test_mixed_context_exposes_positive_and_negative_contributions(
    scorer: LexicalScorer,
) -> None:
    result = scorer.score_fields(
        title="Authorship Attribution Beyond Feature Attribution",
    )

    assert result.positive_total > 0
    assert result.negative_total < 0
    assert {reason.direction for reason in result.reasons} == {
        ContributionDirection.POSITIVE,
        ContributionDirection.NEGATIVE,
    }
    assert sum(reason.contribution for reason in result.reasons) == result.raw_score


def test_location_precedence_is_title_then_abstract_then_category_then_topic(
    scorer: LexicalScorer,
) -> None:
    """Provider-assigned topics rank below even the coarse arXiv category.

    Author-declared metadata (title, abstract, arXiv category) is trusted
    above provider topics, which are unmoderated third-party classifier
    output and, per the ranking-quality investigation, a frequent source of
    false-positive strong-topic matches when used without corroboration.
    """

    title = scorer.score_fields(title="Authorship Verification")
    abstract = scorer.score_fields(
        title="A General Study",
        abstract="We study authorship verification.",
    )
    category = scorer.score_fields(
        title="A General Study",
        categories=["Authorship Verification"],
    )
    topic = scorer.score_fields(
        title="A General Study",
        topics=["Authorship Verification"],
    )

    assert title.score > abstract.score > category.score > topic.score
    assert title.reasons[0].location is RankingLocation.TITLE
    assert abstract.reasons[0].location is RankingLocation.ABSTRACT
    assert category.reasons[0].location is RankingLocation.CATEGORY
    assert topic.reasons[0].location is RankingLocation.TOPIC


def test_generic_secondary_signals_alone_cannot_reach_high_priority(
    scorer: LexicalScorer,
) -> None:
    """A paper with no primary thesis-topic evidence must not be competitive.

    Regression test for a live-ingestion ranking-quality defect: papers whose
    only relevance signal was generic secondary vocabulary (NLP, multilingual,
    embeddings, RAG, ...) repeated across title/abstract/category/topic
    locations accumulated scores of 18-30, occasionally outranking genuinely
    on-topic papers.
    """

    primary = scorer.score_fields(
        title="Authorship Verification Using Contrastive Style Embeddings"
    )
    ai_detection = scorer.score_fields(
        title="Robust Detection of LLM-Generated Text Under Paraphrasing"
    )
    generic_only = scorer.score_fields(
        title="Multilingual Embedding Methods for Low-Resource Machine Translation",
        abstract=(
            "We study multilingual embedding techniques for natural language "
            "processing pipelines and cross-lingual retrieval augmented generation."
        ),
        categories=["cs.CL"],
        topics=["Natural Language Processing Techniques"],
    )

    assert generic_only.score < min(primary.score, ai_detection.score)
    assert generic_only.score <= 15
    assert all(reason.feature is RankingFeature.SECONDARY_TOPIC for reason in generic_only.reasons)


def test_secondary_signals_still_boost_an_already_relevant_paper(
    scorer: LexicalScorer,
) -> None:
    """The same secondary phrases contribute at full weight once relevance is established.

    Confirms the discount introduced for generic-only documents does not
    weaken secondary topics as a *booster* for papers that already carry
    strong-topic evidence.
    """

    secondary_alone = scorer.score_fields(
        title="Multilingual NLP Embeddings for Retrieval Augmented Generation"
    )
    secondary_with_strong_evidence = scorer.score_fields(
        title=(
            "Authorship Verification with Multilingual NLP Embeddings for "
            "Retrieval Augmented Generation"
        )
    )

    secondary_only_total = sum(
        reason.contribution
        for reason in secondary_alone.reasons
        if reason.feature is RankingFeature.SECONDARY_TOPIC
    )
    boosted_secondary_total = sum(
        reason.contribution
        for reason in secondary_with_strong_evidence.reasons
        if reason.feature is RankingFeature.SECONDARY_TOPIC
    )

    assert boosted_secondary_total > secondary_only_total


def test_provider_topic_only_match_is_not_competitive_with_genuine_evidence(
    scorer: LexicalScorer,
) -> None:
    """A provider-assigned topic alone must not make an unrelated paper competitive.

    Regression test for a live-ingestion ranking-quality defect: OpenAlex
    assigns each work a handful of automatically classified topics, and
    "Authorship Attribution and Profiling" was observed attached (at low
    confidence, well below the work's primary topic) to papers with no
    textual connection to authorship at all -- granting them the same
    strong-topic rule match as a genuine title/abstract phrase.
    """

    primary = scorer.score_fields(
        title="Authorship Verification Using Contrastive Style Embeddings"
    )
    provider_topic_only = scorer.score_fields(
        title="Improving Machine Translation Robustness to Noisy Input",
        abstract=(
            "We propose a new training procedure that improves machine "
            "translation quality under noisy input conditions."
        ),
        topics=["Authorship Attribution and Profiling"],
    )

    assert provider_topic_only.score < primary.score / 4
    assert all(reason.location is RankingLocation.TOPIC for reason in provider_topic_only.reasons)


def test_scoring_is_reproducible_and_metadata_order_is_irrelevant(
    scorer: LexicalScorer,
) -> None:
    first = RankingDocument(
        title="Cross-Domain Authorship Attribution",
        abstract="A multilingual NLP study using style embeddings.",
        categories=("cs.CL", "stat.ML"),
        topics=("Multilingual", "Natural Language Processing"),
    )
    reordered = RankingDocument(
        title="Cross-Domain Authorship Attribution",
        abstract="A multilingual NLP study using style embeddings.",
        categories=("stat.ML", "cs.CL", "cs.CL"),
        topics=("Natural Language Processing", "Multilingual"),
    )

    first_result = scorer.score(first)
    repeated_result = scorer.score(first)
    reordered_result = scorer.score(reordered)

    assert first_result == repeated_result == reordered_result
    assert first_result.input_hash == ranking_input_hash(first)
    assert first_result.algorithm_version == LEXICAL_ALGORITHM_VERSION
    assert first_result.profile_name == "thesis_ai_nlp_v1"


def test_score_is_clamped_and_hash_changes_with_normalized_input(
    scorer: LexicalScorer,
) -> None:
    dense = scorer.score_fields(
        title=(
            "Authorship Attribution and Verification with Stylometry, Author Embeddings, "
            "Text Style Transfer, LLM-Generated Text Detection, Provenance, and Text Watermarking"
        )
    )
    changed = scorer.score_fields(title="Authorship Verification")

    assert dense.score == 100
    assert dense.raw_score > 100
    assert dense.input_hash != changed.input_hash
