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
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from src.app.ui_helpers import fmt_ids, module_label


def format_alert_message(record: Mapping[str, Any]) -> str:
    """Format an alert record dict into a concise Telegram message."""
    scores_str = ", ".join(
        f"{k}={v:.2f}" for k, v in dict(record.get("expert_scores", {})).items()
    )
    lines = [
        f"[UniGuard {record.get('level', 'Alert')}] {module_label(dict(record))}: {record.get('category', 'abnormal')}",
        f"Time: {record.get('timestamp', 'unknown')}",
        f"Person: {fmt_ids(record.get('track_id'), record.get('later_track_ids'))} "
        f"({dict(record.get('attribution') or {}).get('attribution_label', 'heuristic attribution')})",
        f"Rule: {record.get('rule_fired', 'threshold')}",
    ]
    if scores_str:
        lines.append(f"Scores: {scores_str}")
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


# alert field -> (Bot API method, form field, caption)
ATTACHMENTS = {"crop_path": ("sendPhoto", "photo", "Person image"), "clip_path": ("sendVideo", "video", "Alert clip"),
               "video_path": ("sendVideo", "video", "Full annotated video")}
MAX_BYTES = 50_000_000  # Bot API upload limit


def _multipart(fields: Mapping[str, str], name: str, path: Path) -> tuple[bytes, str]:
    """(body, content type) of a form upload with one file."""
    edge = uuid.uuid4().hex
    body = b"".join(f'--{edge}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    body += (f'--{edge}\r\nContent-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
             "Content-Type: application/octet-stream\r\n\r\n").encode()
    return body + path.read_bytes() + f"\r\n--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}"


def send_telegram_evidence(record: Mapping[str, Any], *, dry_run: bool = True,
                           timeout_s: float = 60.0) -> list[str]:
    """Upload the alert's person image and clip, when they exist. Returns the file names sent (or that would be)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not dry_run and not (token and chat):
        raise RuntimeError("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is not set.")
    done = []
    for key, (method, field, caption) in ATTACHMENTS.items():
        if not record.get(key) or not Path(record[key]).is_file():
            continue
        path = Path(record[key])
        if path.stat().st_size > MAX_BYTES:
            done.append(f"{path.name} skipped (over 50 MB)")
            continue
        if not dry_run:
            body, kind = _multipart({"chat_id": chat, "caption": caption}, field, path)
            req = urllib_request.Request(f"https://api.telegram.org/bot{token}/{method}", data=body,
                                         headers={"Content-Type": kind}, method="POST")
            try:
                with urllib_request.urlopen(req, timeout=timeout_s) as resp:
                    if not json.loads(resp.read().decode("utf-8")).get("ok"):
                        raise RuntimeError(f"Telegram rejected {path.name}")
            except urllib_error.URLError as exc:
                safe_reason = str(exc.reason).replace(token, "[REDACTED]")
                raise RuntimeError(f"Telegram upload of {path.name} failed: {safe_reason}") from None
        done.append(path.name)
    return done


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

