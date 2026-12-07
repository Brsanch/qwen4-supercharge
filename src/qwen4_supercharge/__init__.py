"""qwen4-supercharge: Supercharged test-time compute routing + universal orthogonal de-suppression for Qwen4-35B-A3B."""

from .universal_router import (
    ScriptRoutedSidecar,
    UniversalSubspaceIntervention,
    contains_cjk,
    detect_target_language,
    is_faithful_text_transform_task,
)

__all__ = [
    "ScriptRoutedSidecar",
    "UniversalSubspaceIntervention",
    "contains_cjk",
    "detect_target_language",
    "is_faithful_text_transform_task",
]

__version__ = "1.0.0"
