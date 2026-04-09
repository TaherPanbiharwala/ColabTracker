#!/usr/bin/env python3
"""
tools/telegram_tail.py — Telethon user-client helper for e2e debugging.

Logs in as YOUR Telegram user account (not the bot) and appends any new
message in the configured chat to a local file that Claude Code can Read.

Why this exists:
  The colab_tracker bot uses long-polling (getUpdates). Telegram allows
  exactly one concurrent getUpdates client per bot token, so running a
  second poller on the same token would conflict with the running bot
  in Colab and cause the very error we just fixed. Logging in as a user
  account via MTProto (Telethon) is a completely separate auth channel
  and does not interfere with the bot.

Setup (one-time):
  1. Go to https://my.telegram.org → API development tools
     → Create an app. You get an api_id (integer) and api_hash (string).
  2. Put your credentials in a .env file in the repo root:
         TELETHON_API_ID=12345678
         TELETHON_API_HASH=abcd1234...
         TELETHON_PHONE=+1XXXXXXXXXX
         TELEGRAM_CHAT_ID=...   # same chat the bot writes to
  3. First run will prompt for the SMS/Telegram login code in your
     terminal. Subsequent runs reuse .telegram_tail.session.

Usage:
    python tools/telegram_tail.py           # tail to tools/telegram_tail.log
    python tools/telegram_tail.py --once    # dump last 20 messages then exit
    python tools/telegram_tail.py --tail 5  # dump last N messages then exit

The tail file is appended to, one JSON object per line, so Claude Code
can `Read` it at any point to see the latest messages the bot has sent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from telethon import TelegramClient, events
except ImportError:
    print(
        "telethon is not installed. Run:\n"
        "  .venv/bin/pip install telethon\n"
        "then re-run this script.",
        file=sys.stderr,
    )
    sys.exit(1)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "tools" / "telegram_tail.log"
SESSION_PATH = REPO_ROOT / "tools" / ".telegram_tail.session"


def _load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip().strip("'").strip('"')
    for k in (
        "TELETHON_API_ID",
        "TELETHON_API_HASH",
        "TELETHON_PHONE",
        "TELEGRAM_CHAT_ID",
    ):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def _format_entry(message) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "msg_id": message.id,
        "sender_id": getattr(message, "sender_id", None),
        "from_bot": bool(getattr(getattr(message, "sender", None), "bot", False)),
        "text": message.message or "",
        "has_photo": bool(getattr(message, "photo", None)),
        "has_buttons": bool(getattr(message, "buttons", None)),
    }


def _append(entry: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


async def _run(args: argparse.Namespace) -> None:
    env = _load_env()
    missing = [
        k
        for k in ("TELETHON_API_ID", "TELETHON_API_HASH", "TELETHON_PHONE", "TELEGRAM_CHAT_ID")
        if k not in env
    ]
    if missing:
        print(
            f"Missing required env vars: {', '.join(missing)}\n"
            f"Add them to {REPO_ROOT / '.env'} or export them.",
            file=sys.stderr,
        )
        sys.exit(2)

    api_id = int(env["TELETHON_API_ID"])
    api_hash = env["TELETHON_API_HASH"]
    phone = env["TELETHON_PHONE"]
    chat_id = env["TELEGRAM_CHAT_ID"]
    # Telethon accepts int for private chats, negative int for groups.
    try:
        chat_ref: int | str = int(chat_id)
    except ValueError:
        chat_ref = chat_id

    client = TelegramClient(str(SESSION_PATH), api_id, api_hash)
    await client.start(phone=lambda: phone)

    # Resolve the target entity once so both the one-shot and streaming
    # paths reference the same chat.
    entity = await client.get_entity(chat_ref)

    if args.once or args.tail:
        n = args.tail or 20
        msgs = []
        async for m in client.iter_messages(entity, limit=n):
            msgs.append(m)
        # iter_messages returns newest-first; reverse to chronological
        for m in reversed(msgs):
            entry = _format_entry(m)
            _append(entry)
            print(json.dumps(entry, ensure_ascii=False))
        await client.disconnect()
        return

    print(
        f"[telegram_tail] watching chat {chat_ref} — appending to {LOG_PATH}",
        file=sys.stderr,
    )

    @client.on(events.NewMessage(chats=entity))
    async def _on_new(event):  # noqa: ANN001
        entry = _format_entry(event.message)
        _append(entry)
        preview = entry["text"][:80].replace("\n", " ")
        print(
            f"[telegram_tail] {entry['ts']} id={entry['msg_id']} "
            f"bot={entry['from_bot']} {preview}",
            file=sys.stderr,
        )

    await client.run_until_disconnected()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--once",
        action="store_true",
        help="Dump the last 20 messages and exit (no streaming).",
    )
    p.add_argument(
        "--tail",
        type=int,
        default=0,
        help="Dump the last N messages and exit (implies --once).",
    )
    args = p.parse_args()
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
