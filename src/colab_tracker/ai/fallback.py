import logging
from typing import Any, Optional

from colab_tracker.ai.provider import DiagnosisResult, LLMProvider, create_provider

logger = logging.getLogger("colab_tracker")


class AutoProvider(LLMProvider):
    """
    Tries free providers in order. If all fail (rate limit, no API key, error),
    returns None gracefully.

    Chain order: Groq (fastest) -> Gemini (best quality) -> Cerebras ->
                 OpenRouter -> Mistral -> give up
    """

    CHAIN: list[str] = ["groq", "gemini", "cerebras", "openrouter", "mistral"]

    def __init__(self) -> None:
        self._providers: list[LLMProvider] = []
        self._last_used: Optional[str] = None

        for name in self.CHAIN:
            try:
                provider = create_provider(name)
                if provider.is_available():
                    self._providers.append(provider)
                    logger.debug(f"[ColabTracker] Auto: {name} available")
                else:
                    logger.debug(f"[ColabTracker] Auto: {name} not configured, skipping")
            except Exception as e:
                logger.debug(f"[ColabTracker] Auto: {name} init failed: {e}")

        if not self._providers:
            logger.warning(
                "[ColabTracker] No AI providers configured. "
                "Add a free API key (GROQ_API_KEY or GEMINI_API_KEY) to Colab Secrets "
                "for AI-powered error fixing."
            )

    @property
    def name(self) -> str:
        if self._last_used:
            return f"Auto ({self._last_used})"
        return "Auto"

    def is_available(self) -> bool:
        return len(self._providers) > 0

    def diagnose(
        self,
        cell_source: str,
        traceback_text: str,
        context: dict[str, Any],
    ) -> Optional[DiagnosisResult]:
        """Try each provider in the chain until one succeeds."""
        for provider in self._providers:
            try:
                logger.debug(f"[ColabTracker] Auto: trying {provider.name}...")
                result = provider.diagnose(cell_source, traceback_text, context)
                if result is not None:
                    self._last_used = provider.name
                    logger.debug(f"[ColabTracker] Auto: {provider.name} succeeded")
                    return result
                logger.debug(f"[ColabTracker] Auto: {provider.name} returned None, trying next")
            except Exception as e:
                error_str = str(e).lower()
                if "rate" in error_str or "429" in error_str or "limit" in error_str:
                    logger.debug(f"[ColabTracker] Auto: {provider.name} rate-limited, trying next")
                elif "key" in error_str or "auth" in error_str or "401" in error_str:
                    logger.debug(f"[ColabTracker] Auto: {provider.name} auth error, trying next")
                else:
                    logger.warning(f"[ColabTracker] Auto: {provider.name} error: {e}")
                continue

        logger.warning("[ColabTracker] Auto: all providers exhausted")
        return None
