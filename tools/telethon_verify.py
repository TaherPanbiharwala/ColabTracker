#!/usr/bin/env python3
"""
tools/telethon_verify.py — Telegram user-account verifier for Phase 2 e2e.

Companion to tools/telegram_tail.py. Where telegram_tail.py is a passive
tail-to-file, this module is the active verifier used by the Phase 2 e2e
driver: it waits for bot messages matching a pattern, sends commands as
the user, clicks inline buttons, and asserts button grids. Each call
threads a cursor through a shared file so consecutive steps can't match
the same bot message twice.

Usage:
    # As a library
    from tools.telethon_verify import wait_for_message, send_command, ...

    # As a CLI (returns JSON on stdout, exit codes below)
    python tools/telethon_verify.py wait-for-message --pattern "🟢" --timeout 15
    python tools/telethon_verify.py wait-for-photo --timeout 20
    python tools/telethon_verify.py send --text "/metrics"
    python tools/telethon_verify.py click --message-id 42 --label "Chart"
    python tools/telethon_verify.py assert-buttons --message-id 42 --labels "Chart,Save,Disconnect"
    python tools/telethon_verify.py list --limit 10

Exit codes:
    0  success
    2  assertion failure (pattern/buttons didn't match what was found)
    3  timeout (no matching message within --timeout)
    4  auth / session failure (Telethon couldn't log in)
    5  bad usage / missing env

Cursor threading:
    Every subcommand reads and updates a cursor file whose path is:
        $COLABTRACKER_E2E_RUN_DIR/telegram.cursor   (if env var set)
        tests/e2e/artifacts/current/telegram.cursor (default)
    An append-only telegram.cursor.log sits next to it for post-mortem.
    The cursor is an ISO-8601 timestamp; wait-for-* commands use it as a
    lower bound on message.date, and rewrite it to the matched message's
    date on success (or to "now" for `send` which has no match).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Reuse env-loading + session path from the existing tail helper.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from telegram_tail import REPO_ROOT, SESSION_PATH, _load_env  # noqa: E402

try:
    from telethon import TelegramClient
    from telethon.tl.custom.message import Message
except ImportError:
    print(
        json.dumps(
            {
                "ok": False,
                "error": "telethon not installed; run .venv/bin/pip install telethon",
            }
        )
    )
    sys.exit(4)


# --- Exit codes -------------------------------------------------------------

EXIT_OK = 0
EXIT_ASSERT = 2
EXIT_TIMEOUT = 3
EXIT_AUTH = 4
EXIT_USAGE = 5


# --- MessageRecord ----------------------------------------------------------


@dataclass
class MessageRecord:
    id: int
    date: str  # ISO-8601
    text: str
    has_photo: bool
    buttons: list[list[str]] = field(default_factory=list)
    sender_is_bot: bool = False

    @classmethod
    def from_telethon(cls, m: Message) -> "MessageRecord":
        text = m.message or ""
        has_photo = bool(getattr(m, "photo", None))
        # m.buttons is list[list[Button]] or None; flatten labels only.
        buttons: list[list[str]] = []
        raw_buttons = getattr(m, "buttons", None)
        if raw_buttons:
            for row in raw_buttons:
                buttons.append([getattr(b, "text", "") or "" for b in row])
        sender = getattr(m, "sender", None)
        sender_is_bot = bool(getattr(sender, "bot", False))
        date = m.date or datetime.now(timezone.utc)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return cls(
            id=m.id,
            date=date.isoformat(timespec="seconds"),
            text=text,
            has_photo=has_photo,
            buttons=buttons,
            sender_is_bot=sender_is_bot,
        )

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


# --- Cursor file ------------------------------------------------------------


def _run_dir() -> Path:
    override = os.environ.get("COLABTRACKER_E2E_RUN_DIR")
    if override:
        d = Path(override)
    else:
        d = REPO_ROOT / "tests" / "e2e" / "artifacts" / "current"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cursor_path() -> Path:
    return _run_dir() / "telegram.cursor"


def _cursor_log_path() -> Path:
    return _run_dir() / "telegram.cursor.log"


def _read_cursor() -> datetime:
    p = _cursor_path()
    if not p.exists():
        return datetime.now(timezone.utc)
    raw = p.read_text().strip()
    if not raw:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return datetime.now(timezone.utc)


def _write_cursor(ts: datetime, *, reason: str) -> None:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    iso = ts.isoformat(timespec="seconds")
    _cursor_path().write_text(iso)
    with _cursor_log_path().open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "cursor": iso,
                    "reason": reason,
                }
            )
            + "\n"
        )


# --- Client helpers ---------------------------------------------------------


def _require_env() -> dict[str, str]:
    env = _load_env()
    # Either TELEGRAM_BOT_USERNAME (preferred for user-account Telethon) or
    # TELEGRAM_CHAT_ID must be present. The bot username resolves to the
    # bot's User entity directly; TELEGRAM_CHAT_ID (which is typically the
    # user's own id in a DM-with-bot) does not — it would resolve to the
    # user's Saved Messages chat, which has no bot history.
    base_missing = [
        k
        for k in ("TELETHON_API_ID", "TELETHON_API_HASH", "TELETHON_PHONE")
        if k not in env
    ]
    has_target = "TELEGRAM_BOT_USERNAME" in env or "TELEGRAM_CHAT_ID" in env
    missing = list(base_missing)
    if not has_target:
        missing.append("TELEGRAM_BOT_USERNAME or TELEGRAM_CHAT_ID")
    if missing:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"missing env vars: {', '.join(missing)}",
                    "hint": f"add them to {REPO_ROOT / '.env'} or export them",
                }
            )
        )
        sys.exit(EXIT_USAGE)
    return env


async def _connect(env: dict[str, str]) -> tuple[TelegramClient, Any]:
    api_id = int(env["TELETHON_API_ID"])
    api_hash = env["TELETHON_API_HASH"]
    phone = env["TELETHON_PHONE"]
    # Prefer the explicit bot username over TELEGRAM_CHAT_ID. In a user↔bot
    # DM, the bot's effective_chat.id (what python-telegram-bot exposes and
    # what users typically store in TELEGRAM_CHAT_ID) equals the user's own
    # user_id — which Telethon as the logged-in user would resolve to the
    # user's Saved Messages, not the DM with the bot.
    bot_username = env.get("TELEGRAM_BOT_USERNAME", "").strip()
    if bot_username:
        chat_ref: int | str = bot_username.lstrip("@")
    else:
        chat_id_raw = env["TELEGRAM_CHAT_ID"]
        try:
            chat_ref = int(chat_id_raw)
        except ValueError:
            chat_ref = chat_id_raw
    client = TelegramClient(str(SESSION_PATH), api_id, api_hash)
    try:
        await client.start(phone=lambda: phone)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"telethon auth failed: {e}"}))
        sys.exit(EXIT_AUTH)
    entity = await client.get_entity(chat_ref)
    return client, entity


def _match(pattern: str | re.Pattern[str], text: str, *, regex: bool) -> bool:
    if isinstance(pattern, re.Pattern):
        return bool(pattern.search(text))
    if regex:
        return bool(re.search(pattern, text))
    return pattern in text


# --- Core operations --------------------------------------------------------


async def wait_for_message(
    pattern: str | re.Pattern[str],
    since: datetime,
    timeout: float,
    *,
    from_bot: bool = True,
    regex: bool = False,
    want_photo: bool = False,
) -> MessageRecord:
    env = _require_env()
    client, entity = await _connect(env)
    try:
        deadline = time.monotonic() + timeout
        last_seen: list[MessageRecord] = []
        while time.monotonic() < deadline:
            # offset_date + reverse=True returns messages *after* `since`,
            # oldest-first. We scan forward looking for the first match.
            async for m in client.iter_messages(
                entity, offset_date=since, reverse=True, limit=100
            ):
                rec = MessageRecord.from_telethon(m)
                last_seen.append(rec)
                if len(last_seen) > 10:
                    last_seen.pop(0)
                if from_bot and not rec.sender_is_bot:
                    continue
                if want_photo and not rec.has_photo:
                    continue
                if _match(pattern, rec.text, regex=regex):
                    msg_date = datetime.fromisoformat(rec.date)
                    _write_cursor(msg_date, reason=f"match:{pattern}")
                    return rec
            await asyncio.sleep(1.0)
        # Timeout — surface the last 10 messages seen so the caller can
        # diagnose without re-running.
        raise TimeoutError(
            json.dumps(
                {
                    "pattern": str(pattern),
                    "since": since.isoformat(timespec="seconds"),
                    "timeout_s": timeout,
                    "last_seen": [r.to_json() for r in last_seen],
                }
            )
        )
    finally:
        await client.disconnect()


async def wait_for_photo(
    caption_pattern: str | re.Pattern[str] | None,
    since: datetime,
    timeout: float,
    *,
    regex: bool = False,
) -> MessageRecord:
    # Reuse wait_for_message with want_photo=True. If no caption pattern
    # was given, accept any photo (match-all sentinel).
    pattern: str | re.Pattern[str] = caption_pattern if caption_pattern is not None else re.compile("")
    return await wait_for_message(
        pattern,
        since,
        timeout,
        from_bot=True,
        regex=regex,
        want_photo=True,
    )


async def send_command(text: str) -> datetime:
    env = _require_env()
    client, entity = await _connect(env)
    try:
        sent = await client.send_message(entity, text)
        ts = sent.date or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        _write_cursor(ts, reason=f"send:{text}")
        return ts
    finally:
        await client.disconnect()


async def click_button(message_id: int, label: str) -> None:
    env = _require_env()
    client, entity = await _connect(env)
    try:
        msg = await client.get_messages(entity, ids=message_id)
        if msg is None:
            raise ValueError(f"message id {message_id} not found in target chat")
        # Telethon's Message.click supports text= as a substring match.
        result = await msg.click(text=label)
        if result is None:
            # Fallback: walk the grid ourselves and click by index.
            grid = getattr(msg, "buttons", None) or []
            for ri, row in enumerate(grid):
                for ci, btn in enumerate(row):
                    btn_text = getattr(btn, "text", "") or ""
                    if label == btn_text or label.lower() in btn_text.lower():
                        await msg.click(i=ri, j=ci)
                        return
            observed = [[getattr(b, "text", "") for b in row] for row in grid]
            raise AssertionError(
                f"button {label!r} not found on message {message_id}; "
                f"observed buttons: {observed}"
            )
    finally:
        await client.disconnect()


async def assert_has_buttons(message_id: int, labels: list[str]) -> list[list[str]]:
    env = _require_env()
    client, entity = await _connect(env)
    try:
        msg = await client.get_messages(entity, ids=message_id)
        if msg is None:
            raise ValueError(f"message id {message_id} not found in target chat")
        grid = getattr(msg, "buttons", None) or []
        observed: list[list[str]] = [
            [getattr(b, "text", "") or "" for b in row] for row in grid
        ]
        flat = [b for row in observed for b in row]
        missing = [
            lbl
            for lbl in labels
            if not any(lbl == b or lbl.lower() in b.lower() for b in flat)
        ]
        if missing:
            raise AssertionError(
                f"message {message_id} missing buttons {missing}; observed {observed}"
            )
        return observed
    finally:
        await client.disconnect()


async def list_messages_since(
    since: datetime | None, limit: int = 50
) -> list[MessageRecord]:
    # Telethon quirk: offset_date=epoch(1970) with reverse=True returns
    # zero messages. Pass None when there's no real lower bound.
    env = _require_env()
    client, entity = await _connect(env)
    try:
        out: list[MessageRecord] = []
        if since is None:
            # No cursor: newest-first, most recent N messages.
            async for m in client.iter_messages(entity, limit=limit):
                out.append(MessageRecord.from_telethon(m))
        else:
            async for m in client.iter_messages(
                entity, offset_date=since, reverse=True, limit=limit
            ):
                out.append(MessageRecord.from_telethon(m))
        return out
    finally:
        await client.disconnect()


# --- CLI --------------------------------------------------------------------


def _print_ok(payload: dict[str, Any]) -> None:
    payload.setdefault("ok", True)
    payload.setdefault("cursor", _cursor_path().read_text().strip() if _cursor_path().exists() else "")
    print(json.dumps(payload, ensure_ascii=False))


def _print_fail(exit_code: int, error: str, **extra: Any) -> None:
    payload: dict[str, Any] = {"ok": False, "error": error}
    payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False))
    sys.exit(exit_code)


def _cmd_wait_for_message(args: argparse.Namespace) -> None:
    since = _read_cursor()
    try:
        rec = asyncio.run(
            wait_for_message(
                args.pattern,
                since,
                args.timeout,
                from_bot=not args.any_sender,
                regex=args.regex,
            )
        )
    except TimeoutError as e:
        _print_fail(EXIT_TIMEOUT, "timeout waiting for message", detail=str(e))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"message": rec.to_json()})


def _cmd_wait_for_photo(args: argparse.Namespace) -> None:
    since = _read_cursor()
    try:
        rec = asyncio.run(
            wait_for_photo(args.caption, since, args.timeout, regex=args.regex)
        )
    except TimeoutError as e:
        _print_fail(EXIT_TIMEOUT, "timeout waiting for photo", detail=str(e))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"message": rec.to_json()})


def _cmd_send(args: argparse.Namespace) -> None:
    try:
        ts = asyncio.run(send_command(args.text))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"sent_at": ts.isoformat(timespec="seconds")})


def _cmd_click(args: argparse.Namespace) -> None:
    try:
        asyncio.run(click_button(args.message_id, args.label))
    except AssertionError as e:
        _print_fail(EXIT_ASSERT, str(e))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"clicked": {"message_id": args.message_id, "label": args.label}})


def _cmd_assert_buttons(args: argparse.Namespace) -> None:
    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    try:
        observed = asyncio.run(assert_has_buttons(args.message_id, labels))
    except AssertionError as e:
        _print_fail(EXIT_ASSERT, str(e))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"message_id": args.message_id, "observed": observed, "asserted": labels})


def _cmd_list(args: argparse.Namespace) -> None:
    since = _read_cursor() if args.since_cursor else None
    try:
        records = asyncio.run(list_messages_since(since, args.limit))
    except Exception as e:  # noqa: BLE001
        _print_fail(EXIT_AUTH, f"telethon error: {e}")
    _print_ok({"messages": [r.to_json() for r in records]})


def _cmd_reset_cursor(args: argparse.Namespace) -> None:
    _write_cursor(datetime.now(timezone.utc), reason="manual-reset")
    _print_ok({"reset": True})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    wf = sub.add_parser("wait-for-message", help="wait for a bot message matching --pattern")
    wf.add_argument("--pattern", required=True)
    wf.add_argument("--regex", action="store_true", help="treat --pattern as a regex")
    wf.add_argument("--timeout", type=float, default=15.0)
    wf.add_argument("--any-sender", action="store_true", help="allow non-bot senders")
    wf.set_defaults(func=_cmd_wait_for_message)

    wp = sub.add_parser("wait-for-photo", help="wait for a bot photo (optional caption filter)")
    wp.add_argument("--caption", default=None)
    wp.add_argument("--regex", action="store_true")
    wp.add_argument("--timeout", type=float, default=20.0)
    wp.set_defaults(func=_cmd_wait_for_photo)

    sd = sub.add_parser("send", help="send text (command) to the chat as the user")
    sd.add_argument("--text", required=True)
    sd.set_defaults(func=_cmd_send)

    ck = sub.add_parser("click", help="click an inline button on a message")
    ck.add_argument("--message-id", type=int, required=True)
    ck.add_argument("--label", required=True)
    ck.set_defaults(func=_cmd_click)

    ab = sub.add_parser("assert-buttons", help="assert a message has all of the given button labels")
    ab.add_argument("--message-id", type=int, required=True)
    ab.add_argument("--labels", required=True, help="comma-separated labels")
    ab.set_defaults(func=_cmd_assert_buttons)

    ls = sub.add_parser("list", help="list recent messages (for debugging)")
    ls.add_argument("--limit", type=int, default=20)
    ls.add_argument("--since-cursor", action="store_true", help="only messages after the current cursor")
    ls.set_defaults(func=_cmd_list)

    rc = sub.add_parser("reset-cursor", help="reset the cursor to now()")
    rc.set_defaults(func=_cmd_reset_cursor)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
