import logging
from typing import Any, Optional

from colab_tracker.ai.openai_compat import OpenAICompatProvider
from colab_tracker.ai.provider import DiagnosisResult

logger = logging.getLogger("colab_tracker")


class OllamaProvider(OpenAICompatProvider):
    """
    Adapter for local Ollama server.
    Inherits from OpenAICompatProvider since Ollama exposes an OpenAI-compatible API.
    Adds connection checking since the server may not be running.
    """

    def __init__(self, model: Optional[str] = None):
        super().__init__("ollama", model=model)

    def is_available(self) -> bool:
        """Check if Ollama server is reachable."""
        try:
            import httpx

            resp = httpx.get("http://localhost:11434/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def diagnose(
        self,
        cell_source: str,
        traceback_text: str,
        context: dict[str, Any],
    ) -> Optional[DiagnosisResult]:
        if not self.is_available():
            logger.warning("[ColabTracker] Ollama server not reachable at localhost:11434")
            return None
        return super().diagnose(cell_source, traceback_text, context)
