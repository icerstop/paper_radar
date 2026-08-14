"""Deterministic, explainable lexical relevance scoring."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from paper_radar.domain.scoring import (
    ContributionDirection,
    LexicalScoreResult,
    RankingDocument,
    RankingFeature,
    RankingLocation,
    ScoreReason,
    TopicProfile,
    TopicRule,
)
from paper_radar.ingestion.normalize import normalize_title
from paper_radar.ranking.profile import load_topic_profile

LEXICAL_ALGORITHM_VERSION = "lexical_v2"

_LOCATION_ORDER = {
    RankingLocation.TITLE: 0,
    RankingLocation.ABSTRACT: 1,
    RankingLocation.CATEGORY: 2,
    RankingLocation.TOPIC: 3,
}
_FEATURE_ORDER = {
    RankingFeature.STRONG_TOPIC: 0,
    RankingFeature.SECONDARY_TOPIC: 1,
    RankingFeature.NEGATIVE_CONTEXT: 2,
}


@dataclass(frozen=True, slots=True)
class _CompiledRule:
    rule: TopicRule
    phrases: tuple[tuple[str, str], ...]


def _compile_rule(rule: TopicRule) -> _CompiledRule:
    phrases = tuple(
        sorted(
            ((normalize_title(phrase), phrase) for phrase in rule.phrases),
            key=lambda item: (-len(item[0].split()), item[0], item[1]),
        )
    )
    return _CompiledRule(rule=rule, phrases=phrases)


def _contains_phrase(text: str, phrase: str) -> bool:
    return phrase == text or f" {phrase} " in f" {text} "


def _first_match(
    rule: _CompiledRule,
    values: Sequence[str],
) -> str | None:
    for value in values:
        for normalized_phrase, display_phrase in rule.phrases:
            if _contains_phrase(value, normalized_phrase):
                return display_phrase
    return None


def _scaled_contribution(weight: int, multiplier: int) -> int:
    """Apply an integer percentage with deterministic half-up rounding."""

    return (weight * multiplier + 50) // 100


def _canonical_values(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({normalized for value in values if (normalized := normalize_title(value))}))


def ranking_input_hash(document: RankingDocument) -> str:
    """Hash only normalized ranking inputs, independent of list order and duplicates."""

    payload = {
        "abstract": normalize_title(document.abstract or ""),
        "categories": _canonical_values(document.categories),
        "title": normalize_title(document.title),
        "topics": _canonical_values(document.topics),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class LexicalScorer:
    """Score paper metadata using one immutable, versioned topic profile."""

    def __init__(self, profile: TopicProfile | None = None) -> None:
        self.profile = profile or load_topic_profile()
        self._strong_rules = tuple(_compile_rule(rule) for rule in self.profile.strong_topics)
        self._secondary_rules = tuple(_compile_rule(rule) for rule in self.profile.secondary_topics)
        self._negative_rules = tuple(_compile_rule(rule) for rule in self.profile.negative_contexts)

    def score(self, document: RankingDocument) -> LexicalScoreResult:
        """Return a clamped score and every signed lexical contribution."""

        values = {
            RankingLocation.TITLE: (normalize_title(document.title),),
            RankingLocation.ABSTRACT: (
                (normalize_title(document.abstract),) if document.abstract else ()
            ),
            RankingLocation.CATEGORY: _canonical_values(document.categories),
            RankingLocation.TOPIC: _canonical_values(document.topics),
        }
        multipliers = {
            RankingLocation.TITLE: self.profile.location_multipliers.title,
            RankingLocation.ABSTRACT: self.profile.location_multipliers.abstract,
            RankingLocation.CATEGORY: self.profile.location_multipliers.category,
            RankingLocation.TOPIC: self.profile.location_multipliers.topic,
        }

        reasons: list[ScoreReason] = []
        self._append_matches(
            reasons,
            rules=self._strong_rules,
            feature=RankingFeature.STRONG_TOPIC,
            direction=ContributionDirection.POSITIVE,
            values=values,
            multipliers=multipliers,
        )
        # A document with no strong-topic evidence at all must not be able to
        # reach a high-priority score purely by accumulating generic secondary
        # phrases (NLP, multilingual, embeddings, ...) across several metadata
        # locations at once. Secondary matches remain full-strength once at
        # least one strong-topic match already established relevance.
        has_strong_topic_evidence = bool(reasons)
        self._append_matches(
            reasons,
            rules=self._secondary_rules,
            feature=RankingFeature.SECONDARY_TOPIC,
            direction=ContributionDirection.POSITIVE,
            values=values,
            multipliers=multipliers,
            scale=(
                None if has_strong_topic_evidence else self.profile.secondary_without_strong_scale
            ),
        )
        self._append_matches(
            reasons,
            rules=self._negative_rules,
            feature=RankingFeature.NEGATIVE_CONTEXT,
            direction=ContributionDirection.NEGATIVE,
            values=values,
            multipliers=multipliers,
        )

        ordered_reasons = tuple(sorted(reasons, key=self._reason_sort_key))
        positive_total = sum(
            reason.contribution for reason in ordered_reasons if reason.contribution > 0
        )
        negative_total = sum(
            reason.contribution for reason in ordered_reasons if reason.contribution < 0
        )
        raw_score = positive_total + negative_total
        return LexicalScoreResult(
            score=max(0, min(100, raw_score)),
            raw_score=raw_score,
            positive_total=positive_total,
            negative_total=negative_total,
            profile_name=self.profile.profile_name,
            profile_version=self.profile.profile_version,
            algorithm_version=LEXICAL_ALGORITHM_VERSION,
            input_hash=ranking_input_hash(document),
            reasons=ordered_reasons,
        )

    def score_fields(
        self,
        *,
        title: str,
        abstract: str | None = None,
        categories: Sequence[str] = (),
        topics: Sequence[str] = (),
    ) -> LexicalScoreResult:
        """Convenience boundary for repository and CLI integration."""

        return self.score(
            RankingDocument(
                title=title,
                abstract=abstract,
                categories=tuple(categories),
                topics=tuple(topics),
            )
        )

    @staticmethod
    def _append_matches(
        reasons: list[ScoreReason],
        *,
        rules: Sequence[_CompiledRule],
        feature: RankingFeature,
        direction: ContributionDirection,
        values: dict[RankingLocation, tuple[str, ...]],
        multipliers: dict[RankingLocation, int],
        scale: int | None = None,
    ) -> None:
        sign = 1 if direction is ContributionDirection.POSITIVE else -1
        for rule in rules:
            for location in RankingLocation:
                match = _first_match(rule, values[location])
                if match is None:
                    continue
                magnitude = _scaled_contribution(rule.rule.weight, multipliers[location])
                if scale is not None:
                    magnitude = _scaled_contribution(magnitude, scale)
                if magnitude == 0:
                    continue
                reasons.append(
                    ScoreReason(
                        feature=feature,
                        rule_key=rule.rule.key,
                        value=match,
                        location=location,
                        contribution=sign * magnitude,
                        direction=direction,
                    )
                )

    @staticmethod
    def _reason_sort_key(reason: ScoreReason) -> tuple[int, int, int, str, str]:
        return (
            -abs(reason.contribution),
            _FEATURE_ORDER[reason.feature],
            _LOCATION_ORDER[reason.location],
            reason.rule_key,
            reason.value.casefold(),
        )


__all__ = ["LEXICAL_ALGORITHM_VERSION", "LexicalScorer", "ranking_input_hash"]
