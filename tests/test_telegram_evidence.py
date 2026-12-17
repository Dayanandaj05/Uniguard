"""Attachments are uploaded only when asked, and only the files that exist."""

from __future__ import annotations

import io

from src.actions import telegram


def test_uploads_existing_files_and_dry_run_is_silent(tmp_path, monkeypatch) -> None:
    (tmp_path / "p.jpg").write_bytes(b"JPEG")
    record = {"crop_path": str(tmp_path / "p.jpg"), "clip_path": str(tmp_path / "missing.mp4")}
    calls = []

    def fake(req, timeout):
        calls.append(req)
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(telegram.urllib_request, "urlopen", fake)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "5")
    assert telegram.send_telegram_evidence(record) == ["p.jpg"] and not calls
    assert telegram.send_telegram_evidence(record, dry_run=False) == ["p.jpg"]
    assert len(calls) == 1 and calls[0].full_url.endswith("/sendPhoto") and b"JPEG" in calls[0].data
