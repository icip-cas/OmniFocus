"""OmniFocus: query-guided audio-video token compression for Qwen2.5-Omni."""

from .compression import OmniFocusConfig, OmniFocusTokenIds, compress_tokens
from .integration import disable_omnifocus, enable_omnifocus

__all__ = [
    "OmniFocusConfig",
    "OmniFocusTokenIds",
    "compress_tokens",
    "disable_omnifocus",
    "enable_omnifocus",
]
