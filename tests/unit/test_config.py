"""Tests for typed runtime configuration."""

import pytest
from pydantic import ValidationError

from paper_radar.config import DEFAULT_ARXIV_CATEGORIES, Settings


def test_settings_defaults_match_example_configuration() -> None:
    settings = Settings(_env_file=None)

    assert settings.database_url == "sqlite:///./data/paper_radar.db"
    assert settings.arxiv_categories == list(DEFAULT_ARXIV_CATEGORIES)
    assert settings.arxiv_request_delay_seconds == 3
    assert settings.arxiv_max_retry_after_seconds == 60
    assert settings.openalex_enabled is True
    assert settings.openalex_page_size == 100
    assert settings.semantic_scholar_batch_size == 100
    assert settings.ranking_default_limit == 20


def test_settings_use_unprefixed_environment_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGESTION_WINDOW_DAYS", "14")
    monkeypatch.setenv("ARXIV_CATEGORIES", '["cs.CL", "stat.ML"]')

    settings = Settings(_env_file=None)

    assert settings.ingestion_window_days == 14
    assert settings.arxiv_categories == ["cs.CL", "stat.ML"]


def test_live_arxiv_delay_cannot_be_less_than_three_seconds() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 3"):
        Settings(_env_file=None, arxiv_request_delay_seconds=2.99)
