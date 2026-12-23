"""One Telegram message per incident, rate limited. A dry run unless the config says otherwise."""
from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any, Callable, Mapping

from src.actions.telegram import format_alert_message, send_telegram_alert
from src.live.incidents import RANK

log = logging.getLogger("uniguard.live")


class Notifier:
    """`offer` an incident each time it opens or escalates; at most one message goes out for it."""

    def __init__(self, cfg: Mapping[str, Any], send: Callable[..., Any] = send_telegram_alert,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg, self.send, self.clock = cfg, send, clock
        self.sent_at: deque[float] = deque()
        self.done: set[int] = set()

    def offer(self, incident: int, record: Mapping[str, Any]) -> str | None:
        """What was done ("dry run", "sent", "rate limited", "failed"), or None if no message is due."""
        if incident in self.done or RANK[record["level"]] < RANK[self.cfg["min_level"]]:
            return None
        now = self.clock()
        while self.sent_at and now - self.sent_at[0] >= 3600:
            self.sent_at.popleft()
        self.done.add(incident)
        if len(self.sent_at) >= self.cfg["max_per_hour"]:
            return "rate limited"
        self.sent_at.append(now)
        try:
            self.send(format_alert_message(record), dry_run=not self.cfg["send"])
        except (RuntimeError, OSError) as exc:  # a message that fails must not stop the watching
            log.warning("Telegram message failed: %s", exc)
            return "failed"
        return "sent" if self.cfg["send"] else "dry run"
