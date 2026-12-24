"""Apollo Universal neural architecture definitions (vendored from JusperLee/Apollo)."""

from __future__ import annotations

from typing import Any

__all__ = ["Apollo"]


def __getattr__(name: str) -> Any:
    if name == "Apollo":
        from dijay.ai.apollo_arch.apollo import Apollo

        return Apollo
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
