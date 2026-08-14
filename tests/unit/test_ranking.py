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
    assert profile.profile_version == "1.0.0"
    assert profile.profile_id == "thesis_ai_nlp_v1:1.0.0"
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
    assert profile.profile_version == "1.0.0"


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


def test_location_precedence_is_title_then_abstract_then_topics_and_categories(
    scorer: LexicalScorer,
) -> None:
    title = scorer.score_fields(title="Authorship Verification")
    abstract = scorer.score_fields(
        title="A General Study",
        abstract="We study authorship verification.",
    )
    topic = scorer.score_fields(
        title="A General Study",
        topics=["Authorship Verification"],
    )
    category = scorer.score_fields(
        title="A General Study",
        categories=["Authorship Verification"],
    )

    assert title.score > abstract.score > topic.score > category.score
    assert title.reasons[0].location is RankingLocation.TITLE
    assert abstract.reasons[0].location is RankingLocation.ABSTRACT
    assert topic.reasons[0].location is RankingLocation.TOPIC
    assert category.reasons[0].location is RankingLocation.CATEGORY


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
