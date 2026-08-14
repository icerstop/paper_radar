"""Typed values for deterministic, explainable paper ranking."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from paper_radar.domain.models import DomainModel


class RankingFeature(StrEnum):
    """Kinds of deterministic profile rules that may affect a score."""

    STRONG_TOPIC = "strong_topic"
    SECONDARY_TOPIC = "secondary_topic"
    NEGATIVE_CONTEXT = "negative_context"


class RankingLocation(StrEnum):
    """Metadata field in which a profile phrase was matched."""

    TITLE = "title"
    ABSTRACT = "abstract"
    CATEGORY = "category"
    TOPIC = "topic"


class ContributionDirection(StrEnum):
    """Whether one explainable feature raises or lowers the score."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


class TopicRule(DomainModel):
    """One semantic concept represented by equivalent lexical phrases."""

    key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    weight: int = Field(ge=1, le=100)
    phrases: tuple[str, ...] = Field(min_length=1)

    @field_validator("phrases")
    @classmethod
    def unique_non_empty_phrases(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(" ".join(phrase.split()) for phrase in value)
        if any(not phrase for phrase in cleaned):
            raise ValueError("topic-rule phrases must not be empty")
        folded = [phrase.casefold() for phrase in cleaned]
        if len(folded) != len(set(folded)):
            raise ValueError("topic-rule phrases must be unique")
        return cleaned


class LocationMultipliers(DomainModel):
    """Integer percentages used to avoid platform-dependent float arithmetic."""

    title: int = Field(ge=1, le=100)
    abstract: int = Field(ge=1, le=100)
    category: int = Field(ge=1, le=100)
    topic: int = Field(ge=1, le=100)

    @model_validator(mode="after")
    def title_and_abstract_have_required_precedence(self) -> Self:
        if self.title <= self.abstract:
            raise ValueError("title multiplier must exceed abstract multiplier")
        if self.abstract <= max(self.category, self.topic):
            raise ValueError("abstract multiplier must exceed category and topic multipliers")
        return self


class TopicProfile(DomainModel):
    """Versioned, configurable lexical policy loaded from a packaged resource."""

    profile_name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    profile_version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    location_multipliers: LocationMultipliers
    strong_topics: tuple[TopicRule, ...] = Field(min_length=1)
    secondary_topics: tuple[TopicRule, ...] = Field(min_length=1)
    negative_contexts: tuple[TopicRule, ...] = Field(min_length=1)
    # Secondary-topic phrases are generic to the thesis (NLP, multilingual,
    # embeddings, RAG, ...) and are individually cheap to match across several
    # metadata locations at once. Without a document already carrying strong-
    # topic evidence, secondary matches must not be able to accumulate into a
    # high-priority score on their own; this integer percentage scales every
    # secondary contribution down in that case only.
    secondary_without_strong_scale: int = Field(ge=1, le=100)

    @model_validator(mode="after")
    def rule_keys_are_globally_unique(self) -> Self:
        rules = self.strong_topics + self.secondary_topics + self.negative_contexts
        keys = [rule.key for rule in rules]
        if len(keys) != len(set(keys)):
            raise ValueError("topic-profile rule keys must be globally unique")
        return self

    @property
    def profile_id(self) -> str:
        """Return the stable identifier to persist with score records."""

        return f"{self.profile_name}:{self.profile_version}"


class RankingDocument(DomainModel):
    """Provider-independent metadata consumed by deterministic ranking."""

    title: str = Field(min_length=1)
    abstract: str | None = None
    categories: tuple[str, ...] = Field(default_factory=tuple)
    topics: tuple[str, ...] = Field(default_factory=tuple)


class ScoreReason(DomainModel):
    """One signed, reproducible contribution to a lexical score."""

    feature: RankingFeature
    rule_key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    value: str = Field(min_length=1)
    location: RankingLocation
    contribution: int
    direction: ContributionDirection

    @model_validator(mode="after")
    def direction_matches_contribution(self) -> Self:
        if self.contribution == 0:
            raise ValueError("score contributions must not be zero")
        if self.direction is ContributionDirection.POSITIVE and self.contribution < 0:
            raise ValueError("positive score reasons require a positive contribution")
        if self.direction is ContributionDirection.NEGATIVE and self.contribution > 0:
            raise ValueError("negative score reasons require a negative contribution")
        return self


class LexicalScoreResult(DomainModel):
    """Complete deterministic score plus the information needed to reproduce it."""

    score_type: Literal["thesis_relevance_lexical"] = "thesis_relevance_lexical"
    score: int = Field(ge=0, le=100)
    raw_score: int
    positive_total: int = Field(ge=0)
    negative_total: int = Field(le=0)
    profile_name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    profile_version: str = Field(min_length=1)
    algorithm_version: str = Field(min_length=1)
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    reasons: tuple[ScoreReason, ...] = Field(default_factory=tuple)

    @model_validator(mode="after")
    def totals_and_clamp_are_consistent(self) -> Self:
        positive = sum(reason.contribution for reason in self.reasons if reason.contribution > 0)
        negative = sum(reason.contribution for reason in self.reasons if reason.contribution < 0)
        if positive != self.positive_total or negative != self.negative_total:
            raise ValueError("score totals must equal their reason contributions")
        if positive + negative != self.raw_score:
            raise ValueError("raw score must equal the sum of all reason contributions")
        if self.score != max(0, min(100, self.raw_score)):
            raise ValueError("score must be the raw score clamped to 0..100")
        return self


__all__ = [
    "ContributionDirection",
    "LexicalScoreResult",
    "LocationMultipliers",
    "RankingDocument",
    "RankingFeature",
    "RankingLocation",
    "ScoreReason",
    "TopicProfile",
    "TopicRule",
]
