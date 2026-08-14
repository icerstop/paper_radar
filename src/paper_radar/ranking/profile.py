"""Load and validate versioned topic profiles packaged with Paper Radar."""

import re
import tomllib
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from pydantic import ValidationError

from paper_radar.domain.scoring import TopicProfile

DEFAULT_TOPIC_PROFILE = "thesis_ai_nlp_v1"
_PROFILE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class TopicProfileLoadError(ValueError):
    """A requested topic profile is missing, malformed, or invalid."""


def _parse_profile(text: str, *, label: str) -> TopicProfile:
    try:
        payload = tomllib.loads(text)
        return TopicProfile.model_validate(payload)
    except (tomllib.TOMLDecodeError, ValidationError) as exc:
        raise TopicProfileLoadError(f"could not load topic profile {label}: {exc}") from exc


@lru_cache(maxsize=8)
def load_topic_profile(profile_name: str = DEFAULT_TOPIC_PROFILE) -> TopicProfile:
    """Load one validated TOML profile from package resources."""

    if _PROFILE_NAME_RE.fullmatch(profile_name) is None:
        raise TopicProfileLoadError(f"invalid topic-profile name: {profile_name!r}")

    resource = files("paper_radar.topic_profiles").joinpath(f"{profile_name}.toml")
    if not resource.is_file():
        raise TopicProfileLoadError(f"unknown topic profile: {profile_name!r}")

    try:
        profile = _parse_profile(resource.read_text(encoding="utf-8"), label=repr(profile_name))
    except (OSError, UnicodeError) as exc:
        raise TopicProfileLoadError(
            f"could not load topic profile {profile_name!r}: {exc}"
        ) from exc

    if profile.profile_name != profile_name:
        raise TopicProfileLoadError(
            "topic-profile resource name does not match its declared profile_name"
        )
    return profile


def load_topic_profile_path(path: Path) -> TopicProfile:
    """Load a validated custom TOML profile from an explicit local path."""

    resolved = path.expanduser().resolve()
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise TopicProfileLoadError(
            f"could not read topic profile {str(resolved)!r}: {exc}"
        ) from exc
    return _parse_profile(text, label=repr(str(resolved)))


__all__ = [
    "DEFAULT_TOPIC_PROFILE",
    "TopicProfileLoadError",
    "load_topic_profile",
    "load_topic_profile_path",
]
