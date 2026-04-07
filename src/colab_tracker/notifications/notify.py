import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger("colab_tracker")


class TelegramNotifier:
    """Sends messages to Telegram via Bot API HTTP endpoints."""

    def __init__(self, token: str, chat_id: str) -> None:
        self.token = token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{token}"
        self._client = httpx.Client(timeout=10)

    def send_message(
        self,
        text: str,
        reply_markup: Optional[dict[str, Any]] = None,
        silent: bool = False,
    ) -> bool:
        from colab_tracker.notifications.formatters import split_message

        chunks = split_message(text)
        success = True

        for i, chunk in enumerate(chunks):
            payload: dict[str, Any] = {
                "chat_id": self.chat_id,
                "text": chunk,
                "parse_mode": "HTML",
            }
            if silent:
                payload["disable_notification"] = True
            if reply_markup and i == len(chunks) - 1:
                payload["reply_markup"] = reply_markup

            try:
                resp = self._client.post(f"{self.base_url}/sendMessage", json=payload)
                if resp.status_code != 200:
                    logger.warning(
                        f"[ColabTracker] Telegram API error {resp.status_code}: {resp.text[:200]}"
                    )
                    success = False
            except Exception as e:
                logger.warning(f"[ColabTracker] Telegram send failed: {e}")
                success = False
        return success

    def send_photo(self, photo_bytes: bytes, caption: str = "") -> bool:
        """Send a photo (used for training charts in Phase 2)."""
        try:
            resp = self._client.post(
                f"{self.base_url}/sendPhoto",
                data={"chat_id": self.chat_id, "caption": caption, "parse_mode": "HTML"},
                files={"photo": ("chart.png", photo_bytes, "image/png")},
            )
            return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[ColabTracker] Telegram photo send failed: {e}")
            return False

    def answer_callback(self, callback_query_id: str, text: str = "") -> bool:
        try:
            resp = self._client.post(
                f"{self.base_url}/answerCallbackQuery",
                json={"callback_query_id": callback_query_id, "text": text},
            )
            return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[ColabTracker] Callback answer failed: {e}")
            return False

    def close(self) -> None:
        self._client.close()


def build_inline_keyboard(buttons: list[list[dict[str, str]]]) -> dict[str, Any]:
    """Build an inline keyboard markup dict."""
    return {"inline_keyboard": buttons}
