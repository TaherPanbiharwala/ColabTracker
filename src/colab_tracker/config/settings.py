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
    # 1800s (30 min) is a deliberate ceiling: Colab itself disconnects idle GPU
    # runtimes after ~90 min on free tier, so anything higher is wasted budget.
    # 30 min is long enough that no human-driven interactive flow will trip it
    # while reading output / interacting with Telegram on their phone.
    idle_timeout: int = Field(default=1800, ge=10, le=86400)

    # Keep-alive
    keepalive_timeout: int = Field(default=300, ge=30, le=1800)

    # Debug
    debug: bool = False

    # Phase 2: Training metrics
    metrics_interval: int = Field(default=5, ge=1, le=100)  # send update every N epochs
    metrics_time_interval: int = Field(default=10, ge=1, le=120)  # or every N minutes
    anomaly_detection: bool = True
    auto_stop_on_critical: bool = False  # auto-stop on NaN/Inf
    drive_folder: str = "ColabTracker_Results"

    # Phase 3: AI patching
    provider: Optional[str] = "auto"
    mode: str = "notify"  # "notify" | "suggest" | "auto"
    max_retries: int = Field(default=2, ge=0, le=5)
    daily_cost_cap: float = Field(default=0, ge=0)  # 0 = no cap
