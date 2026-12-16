"""Packaged Markdown manual loader for the Boundry CLI."""

from __future__ import annotations

from importlib.resources import files

AVAILABLE_TOPICS: tuple[str, ...] = (
    "overview",
    "cli",
    "protocols",
    "workflows",
    "benchmarks",
    "schemas",
)


def load_manual(topic: str = "overview") -> str:
    """Load packaged plain-Markdown documentation for the requested manual topic."""
    normalized = topic.strip().lower()
    if normalized not in AVAILABLE_TOPICS:
        valid = ", ".join(AVAILABLE_TOPICS)
        raise ValueError(f"Unknown manual topic '{topic}'. Valid topics: {valid}.")
    resource = files("boundry.data.manual").joinpath(f"{normalized}.md")
    return resource.read_text(encoding="utf-8")
