import logging
import time
from typing import Any, Optional

from colab_tracker.ai.json_parser import extract_json, validate_diagnosis
from colab_tracker.ai.prompts import SYSTEM_PROMPT, build_user_prompt
from colab_tracker.ai.provider import PROVIDERS, DiagnosisResult, LLMProvider, ProviderConfig
from colab_tracker.config.secrets import get_secret

logger = logging.getLogger("colab_tracker")


class OpenAICompatProvider(LLMProvider):
    """
    Universal adapter for all OpenAI-compatible APIs.
    Works with: Groq, Gemini, Cerebras, OpenRouter, DeepSeek,
    Mistral, OpenAI, GitHub Models.
    """

    def __init__(self, provider_name: str, model: Optional[str] = None):
        if provider_name not in PROVIDERS:
            raise ValueError(f"Unknown provider: {provider_name}")
        self.config: ProviderConfig = PROVIDERS[provider_name]
        self.provider_name = provider_name
        self.model = model or self.config.default_model
        self._client: Any = None

    @property
    def name(self) -> str:
        return self.config.name

    def is_available(self) -> bool:
        if self.config.env_key is None:
            return True  # Ollama, no key needed
        return get_secret(self.config.env_key) is not None

    def _get_client(self) -> Any:
        """Lazy-initialize the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ImportError(
                    "[ColabTracker] The 'openai' package is required for AI patching.\n"
                    "Install it with: pip install colab-tracker[ai]"
                ) from err
            api_key = get_secret(self.config.env_key) if self.config.env_key else "not-needed"
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.base_url,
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

            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 4096,
            }

            # Only add response_format for providers known to support it
            if self.provider_name in ("groq", "openai", "deepseek"):
                kwargs["response_format"] = {"type": "json_object"}

            start_time = time.time()
            response = client.chat.completions.create(**kwargs)
            elapsed = time.time() - start_time

            raw_text = response.choices[0].message.content
            if not raw_text:
                logger.warning(f"[ColabTracker] {self.name} returned empty response")
                return None

            data = extract_json(raw_text)
            if data is None:
                logger.warning(f"[ColabTracker] Could not parse {self.name} response as JSON")
                return None

            if not validate_diagnosis(data):
                return None

            input_tokens = 0
            output_tokens = 0
            if hasattr(response, "usage") and response.usage:
                input_tokens = response.usage.prompt_tokens or 0
                output_tokens = response.usage.completion_tokens or 0

            cost = (input_tokens / 1_000_000) * self.config.cost_per_million_input + (
                output_tokens / 1_000_000
            ) * self.config.cost_per_million_output

            logger.debug(
                f"[ColabTracker] {self.name} diagnosis: {elapsed:.1f}s, "
                f"{input_tokens}+{output_tokens} tokens, ${cost:.4f}"
            )

            return DiagnosisResult(
                fixed_code=data["fixed_code"],
                explanation=data["explanation"],
                confidence=data["confidence"],
                provider_name=self.provider_name,
                model_used=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
            )

        except ImportError:
            raise
        except Exception as e:
            logger.warning(f"[ColabTracker] {self.name} diagnosis failed: {e}")
            return None
