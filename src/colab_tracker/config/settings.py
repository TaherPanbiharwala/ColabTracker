from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ColabTrackerSettings(BaseModel):
    """All ColabTracker configuration in one place."""

    model_config = ConfigDict(extra="ignore")

    # Telegram
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None

    # GPU management
    auto_disconnect: bool = True
    disconnect_delay: int = Field(default=30, ge=0, le=300)

    # Monitoring
    idle_timeout: int = Field(default=60, ge=10, le=600)

    # Keep-alive
    keepalive_timeout: int = Field(default=300, ge=30, le=1800)

    # Debug
    debug: bool = False
