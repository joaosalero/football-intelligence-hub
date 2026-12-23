"""Product 1: Hybrid 3-layer anti-hallucination tactical analysis."""

from __future__ import annotations

from .deterministic_analytics import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    analyze_cv_tracks,
    analyze_shot_events,
)
from .providers import (
    AIProvider,
    AIResponse,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    ToolCall,
    ToolDefinition,
    create_ai_provider,
)
from .tactical_analyst import HybridTacticalAnalyst, TacticalAnalysisResult

__all__ = [
    "PITCH_LENGTH_M",
    "PITCH_WIDTH_M",
    "AIProvider",
    "AIResponse",
    "GeminiProvider",
    "HybridTacticalAnalyst",
    "OllamaProvider",
    "OpenAIProvider",
    "TacticalAnalysisResult",
    "ToolCall",
    "ToolDefinition",
    "analyze_cv_tracks",
    "analyze_shot_events",
    "create_ai_provider",
]
