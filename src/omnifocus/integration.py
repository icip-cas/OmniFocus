"""Helpers for enabling OmniFocus on the bundled Qwen2.5-Omni model."""

from __future__ import annotations

from .compression import OmniFocusConfig


def enable_omnifocus(
    model,
    audio_drop_ratio: float,
    video_drop_ratio: float,
    min_chunk_drop_ratio: float = 0.35,
    max_chunk_drop_ratio: float = 0.75,
):
    """Attach OmniFocus compression config to a Qwen2.5-Omni model or thinker."""
    target = getattr(model, "thinker", model)
    target.omnifocus_config = OmniFocusConfig(
        audio_drop_ratio=audio_drop_ratio,
        video_drop_ratio=video_drop_ratio,
        min_chunk_drop_ratio=min_chunk_drop_ratio,
        max_chunk_drop_ratio=max_chunk_drop_ratio,
    )
    return model


def disable_omnifocus(model):
    """Remove OmniFocus compression config from a Qwen2.5-Omni model or thinker."""
    target = getattr(model, "thinker", model)
    if hasattr(target, "omnifocus_config"):
        delattr(target, "omnifocus_config")
    return model
