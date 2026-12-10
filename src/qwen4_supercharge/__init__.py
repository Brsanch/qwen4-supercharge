"""qwen4-supercharge: Supercharged test-time compute routing + universal orthogonal de-suppression for Qwen4-35B-A3B."""

from __future__ import annotations

from typing import Any

_LAZY_ROUTER_EXPORTS = {
    "ScriptRoutedSidecar",
    "UniversalSubspaceIntervention",
    "contains_cjk",
    "detect_target_language",
    "is_faithful_text_transform_task",
}

__all__ = [
    "ScriptRoutedSidecar",
    "UniversalSubspaceIntervention",
    "contains_cjk",
    "detect_target_language",
    "is_faithful_text_transform_task",
]

__version__ = "1.0.0"


def __getattr__(name: str) -> Any:
    if name in _LAZY_ROUTER_EXPORTS:
        from . import universal_router

        return getattr(universal_router, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
