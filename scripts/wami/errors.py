"""Exception hierarchy for the wami package.

All package-specific errors inherit from :class:`WamiError` so that
``cli.py`` can catch them in a single handler and map to exit codes.
"""

from __future__ import annotations


class WamiError(Exception):
    pass


class ConfigError(WamiError):
    """The environment or the requested options are not usable."""


class ToolNotFoundError(WamiError):
    def __init__(self, name: str, searched: str) -> None:
        super().__init__(f"{name} not found ({searched})")


class ToolError(WamiError):
    """A tool exited with a non-zero status; its own output explains why."""

    def __init__(self, step: str, returncode: int) -> None:
        super().__init__(f"{step} failed (exit code {returncode})")
