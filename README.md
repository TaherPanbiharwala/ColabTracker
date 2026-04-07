# ColabTracker

Monitor your Google Colab notebooks from your phone. Get Telegram notifications on cell errors, track GPU usage, and auto-disconnect when done to save compute units.

## Quick start

```python
!pip install colab-tracker

import colab_tracker
colab_tracker.start()
```

## Setup (one time)

1. **Create a Telegram bot:** Message [@BotFather](https://t.me/BotFather), send `/newbot`, copy the token.
2. **Get your chat ID:** Message [@userinfobot](https://t.me/userinfobot), copy the ID.
3. **Add to Colab Secrets** (🔑 key icon in the left sidebar):
   - `TELEGRAM_BOT_TOKEN` → your bot token
   - `TELEGRAM_CHAT_ID` → your chat ID

## What you get

- Telegram notification on every cell error with full traceback
- Completion notification when your notebook finishes
- Auto GPU disconnect after completion (saves compute units)
- 5-minute keep-alive prompt — tap to stay connected or auto-disconnect
- Bot commands: `/status`, `/stop`, `/kill`, `/newchat`, `/help`
- Inline buttons on notifications: Disconnect GPU, Keep alive, Summary

## API

```python
colab_tracker.start(
    auto_disconnect=True,   # disconnect GPU when done
    disconnect_delay=30,    # seconds to wait before disconnecting
    debug=False,            # enable verbose logging
)

colab_tracker.done()   # signal manual completion
colab_tracker.stop()   # stop monitoring
```

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -v
ruff check src/
```
