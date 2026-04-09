import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("colab_tracker")


@dataclass
class ProviderConfig:
    """Configuration for a single LLM provider."""

    name: str
    base_url: Optional[str]  # None for providers with native SDKs
    default_model: str
    env_key: Optional[str]  # Colab Secret / env var name for API key
    cost_per_million_input: float  # USD per 1M input tokens (0 = free)
    cost_per_million_output: float
    speed: str  # "fastest" | "fast" | "medium" | "slow"
    free_tier: bool
    notes: str = ""


# ═══════════════════════════════════════════════════════════════
# PROVIDER REGISTRY — add new providers here
# ═══════════════════════════════════════════════════════════════

PROVIDERS: dict[str, ProviderConfig] = {
    # ── FREE PROVIDERS (no credit card needed) ──
    "groq": ProviderConfig(
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        env_key="GROQ_API_KEY",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="fastest",
        free_tier=True,
        notes="30 RPM, 1K RPD. Fastest inference available.",
    ),
    "gemini": ProviderConfig(
        name="Google Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-2.5-flash",
        env_key="GEMINI_API_KEY",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="fast",
        free_tier=True,
        notes="15 RPM, 1M context. Best free model quality.",
    ),
    "cerebras": ProviderConfig(
        name="Cerebras",
        base_url="https://api.cerebras.ai/v1",
        default_model="llama-3.3-70b",
        env_key="CEREBRAS_API_KEY",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="very fast",
        free_tier=True,
        notes="30 RPM, 14.4K RPD. Most generous free limits.",
    ),
    "openrouter": ProviderConfig(
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
        env_key="OPENROUTER_API_KEY",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="varies",
        free_tier=True,
        notes="$5/mo free gateway credit. Multi-model gateway.",
    ),
    "mistral": ProviderConfig(
        name="Mistral AI",
        base_url="https://api.mistral.ai/v1",
        default_model="mistral-small-latest",
        env_key="MISTRAL_API_KEY",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="fast",
        free_tier=True,
        notes="1 req/s, 1B tok/mo. Strong at code.",
    ),
    "github": ProviderConfig(
        name="GitHub Models",
        base_url="https://models.inference.ai.azure.com",
        default_model="gpt-4o",
        env_key="GITHUB_TOKEN",
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="medium",
        free_tier=True,
        notes="10-15 RPM. Needs GitHub account.",
    ),
    # ── CHEAP PAID PROVIDERS ──
    "deepseek": ProviderConfig(
        name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        env_key="DEEPSEEK_API_KEY",
        cost_per_million_input=0.14,
        cost_per_million_output=0.28,
        speed="fast",
        free_tier=False,
        notes="Cheapest paid option. Strong at code.",
    ),
    "openai": ProviderConfig(
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4.1-mini",
        env_key="OPENAI_API_KEY",
        cost_per_million_input=0.40,
        cost_per_million_output=1.60,
        speed="fast",
        free_tier=False,
        notes="Largest ecosystem.",
    ),
    "anthropic": ProviderConfig(
        name="Anthropic",
        base_url=None,  # uses native SDK, not OpenAI-compatible
        default_model="claude-haiku-4-5-20250315",
        env_key="ANTHROPIC_API_KEY",
        cost_per_million_input=0.80,
        cost_per_million_output=4.00,
        speed="fast",
        free_tier=False,
        notes="Best code quality. Native SDK.",
    ),
    # ── LOCAL / SELF-HOSTED ──
    "ollama": ProviderConfig(
        name="Ollama (local)",
        base_url="http://localhost:11434/v1",
        default_model="qwen2.5-coder:7b",
        env_key=None,  # no key needed
        cost_per_million_input=0,
        cost_per_million_output=0,
        speed="slow",
        free_tier=True,
        notes="Unlimited. Runs on your machine. No internet needed.",
    ),
}


@dataclass
class DiagnosisResult:
    """Structured result from an LLM diagnosis."""

    fixed_code: str
    explanation: str
    confidence: str  # "high" | "medium" | "low"
    provider_name: str
    model_used: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class LLMProvider(ABC):
    """Abstract base class — all providers implement this."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""

    @abstractmethod
    def diagnose(
        self,
        cell_source: str,
        traceback_text: str,
        context: dict[str, Any],
    ) -> Optional[DiagnosisResult]:
        """
        Diagnose an error and propose a fix.

        Returns:
            DiagnosisResult with fixed_code + explanation, or None if diagnosis failed.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is configured (API key set)."""


def create_provider(provider_name: str) -> LLMProvider:
    """Factory function to create a provider instance."""
    if provider_name == "auto":
        from colab_tracker.ai.fallback import AutoProvider

        return AutoProvider()
    elif provider_name == "anthropic":
        from colab_tracker.ai.anthropic_native import AnthropicProvider

        return AnthropicProvider()
    elif provider_name == "ollama":
        from colab_tracker.ai.ollama_local import OllamaProvider

        return OllamaProvider()
    elif provider_name in PROVIDERS:
        from colab_tracker.ai.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(provider_name)
    else:
        available = ", ".join(sorted(PROVIDERS.keys()))
        raise ValueError(
            f"[ColabTracker] Unknown provider '{provider_name}'.\nAvailable: {available}, auto"
        )


def list_providers() -> str:
    """Return a formatted string listing all providers (for /provider command)."""
    lines: list[str] = ["<b>Available AI providers:</b>\n"]

    lines.append("<b>Free (no credit card):</b>")
    for key, cfg in PROVIDERS.items():
        if cfg.free_tier:
            lines.append(f"  <code>{key}</code> — {cfg.name} ({cfg.speed})")

    lines.append("\n<b>Paid:</b>")
    for key, cfg in PROVIDERS.items():
        if not cfg.free_tier:
            cost = f"${cfg.cost_per_million_input}/M in"
            lines.append(f"  <code>{key}</code> — {cfg.name} ({cost})")

    lines.append("\n<code>auto</code> — tries free providers first")
    lines.append("\nSwitch: /provider &lt;name&gt;")
    return "\n".join(lines)
