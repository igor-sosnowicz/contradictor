"""Shared types for component configuration values."""

from pathlib import Path

type ConfigurationValue = (
    str
    | float
    | int
    | bool
    | Path
    | tuple[str, ...]
    | list["ConfigurationValue"]
    | dict[str, "ConfigurationValue"]
    | None
)
