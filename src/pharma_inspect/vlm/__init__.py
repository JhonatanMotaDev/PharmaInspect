"""Interpretação visual auxiliar via API; nunca altera a decisão do YOLO."""

from __future__ import annotations

from .client import OpenRouterClient, VLMError, build_client
from .prompts import build_prompt, build_visual_prompt, system_prompt
from .review import resolve_report, review_key

__all__ = [
    "OpenRouterClient",
    "VLMError",
    "build_client",
    "build_prompt",
    "build_visual_prompt",
    "resolve_report",
    "review_key",
    "system_prompt",
]
