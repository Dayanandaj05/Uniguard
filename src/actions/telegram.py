"""Telegram alert sender using Python stdlib `urllib` only.

Security rules (CONTEXT.md section 19):
- Reads bot token exclusively from `TELEGRAM_BOT_TOKEN` env var.
- Defaults to `dry_run=True` (prints formatted message, performs zero network I/O).
- Never logs or includes the bot token in stdout, stderr, or exception text.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Mapping, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request


def format_alert_message(record: Mapping[str, Any]) -> str:
    """Format an alert record dict into a concise Telegram message."""
    scores_str = ", ".join(
        f"{k}={v:.2f}" for k, v in dict(record.get("expert_scores", {})).items()
    )
    lines = [
        f"[UniGuard {record.get('level', 'Alert')}] {record.get('category', 'abnormal')}",
        f"Time: {record.get('timestamp', 'unknown')}",
        f"Track: {record.get('track_id')} (heuristic attribution)",
        f"Rule: {record.get('rule_fired', 'threshold')}",
    ]
    if scores_str:
        lines.append(f"Scores: {scores_str}")
    if record.get("clip_path"):
        lines.append(f"Clip: {record['clip_path']}")
    return "\n".join(lines)


def send_telegram_alert(
    message: str,
    *,
    chat_id: str | None = None,
    dry_run: bool = True,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Send a Telegram message via Bot API, or print in `dry_run` mode.

    When `dry_run=True` (default), prints the message and makes NO network call.
    """
    if dry_run:
        print(f"[TELEGRAM DRY-RUN]\n{message}")
        return {"sent": False, "dry_run": True, "message": message}

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    resolved_chat_id = (chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()

    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN environment variable is not set."
        )
    if not resolved_chat_id:
        raise RuntimeError(
            "Telegram chat_id is missing (pass chat_id or set TELEGRAM_CHAT_ID)."
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = urllib_parse.urlencode(
        {"chat_id": resolved_chat_id, "text": message}
    ).encode("utf-8")
    req = urllib_request.Request(url, data=payload, method="POST")

    try:
        with urllib_request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {"sent": bool(body.get("ok", False)), "dry_run": False, "response": body}
    except urllib_error.URLError as exc:
        # Scrub token before raising so secrets never appear in logs/tracebacks.
        safe_reason = str(exc.reason).replace(token, "[REDACTED]")
        raise RuntimeError(f"Telegram send failed: {safe_reason}") from None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI helper defaulting to `--dry-run` unless `--send` is explicitly passed."""
    parser = argparse.ArgumentParser(description="Send or dry-run a UniGuard Telegram alert.")
    parser.add_argument("--message", type=str, required=True, help="Alert text.")
    parser.add_argument("--chat_id", type=str, default=None, help="Telegram chat ID.")
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Print message without sending (default).",
    )
    parser.add_argument(
        "--send",
        dest="dry_run",
        action="store_false",
        help="Actually transmit via Telegram Bot API.",
    )
    args = parser.parse_args(argv)
    send_telegram_alert(args.message, chat_id=args.chat_id, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

