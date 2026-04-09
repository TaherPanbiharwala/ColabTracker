import logging
import time
from typing import Any, Optional

from colab_tracker.ai.json_parser import extract_json, validate_diagnosis
from colab_tracker.ai.prompts import SYSTEM_PROMPT, build_user_prompt
from colab_tracker.ai.provider import PROVIDERS, DiagnosisResult, LLMProvider
from colab_tracker.config.secrets import get_secret

logger = logging.getLogger("colab_tracker")


class AnthropicProvider(LLMProvider):
    """Native Anthropic SDK adapter for Claude models."""

    def __init__(self, model: Optional[str] = None):
        self.config = PROVIDERS["anthropic"]
        self.model = model or self.config.default_model
        self._client: Any = None

    @property
    def name(self) -> str:
        return "Anthropic Claude"

    def is_available(self) -> bool:
        return get_secret("ANTHROPIC_API_KEY") is not None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as err:
                raise ImportError(
                    "[ColabTracker] The 'anthropic' package is required for Claude.\n"
                    "Install it with: pip install colab-tracker[anthropic]"
                ) from err
            self._client = anthropic.Anthropic(
                api_key=get_secret("ANTHROPIC_API_KEY"),
                timeout=30.0,
            )
        return self._client

    def diagnose(
        self,
        cell_source: str,
        traceback_text: str,
        context: dict[str, Any],
    ) -> Optional[DiagnosisResult]:
        try:
            client = self._get_client()

            user_prompt = build_user_prompt(
                cell_source=cell_source,
                traceback_text=traceback_text,
                error_type=context.get("error_type", ""),
                error_message=context.get("error_message", ""),
                imports=context.get("imports", ""),
                variables=context.get("variables", ""),
                packages=context.get("packages", ""),
                cell_index=context.get("cell_index", 0),
            )

            start_time = time.time()
            response = client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0.2,
            )
            elapsed = time.time() - start_time

            raw_text = response.content[0].text
            if not raw_text:
                return None

            data = extract_json(raw_text)
            if data is None or not validate_diagnosis(data):
                return None

            input_tokens = response.usage.input_tokens or 0
            output_tokens = response.usage.output_tokens or 0
            cost = (input_tokens / 1_000_000) * self.config.cost_per_million_input + (
                output_tokens / 1_000_000
            ) * self.config.cost_per_million_output

            logger.debug(
                f"[ColabTracker] Claude diagnosis: {elapsed:.1f}s, "
                f"{input_tokens}+{output_tokens} tokens, ${cost:.4f}"
            )

            return DiagnosisResult(
                fixed_code=data["fixed_code"],
                explanation=data["explanation"],
                confidence=data["confidence"],
                provider_name="anthropic",
                model_used=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
            )

        except ImportError:
            raise
        except Exception as e:
            logger.warning(f"[ColabTracker] Claude diagnosis failed: {e}")
            return None
