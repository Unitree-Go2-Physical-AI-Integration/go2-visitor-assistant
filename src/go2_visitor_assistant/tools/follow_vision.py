from __future__ import annotations

import time
from typing import Any

from ..config import FollowVisionConfig


class FollowVisionEscortMonitor:
    def __init__(self, config: FollowVisionConfig):
        self._cfg = config
        self._last_seen_at: float | None = None
        self._missing_started_at: float | None = None
        self._last_warning_at: float | None = None
        self._last_check_at = 0.0
        self._missing_warning_count = 0
        self._check_count = 0
        self._last_state: dict[str, Any] = {
            "status": "unavailable",
            "reason": "not_checked",
            "enabled": bool(config.enabled),
        }

    def should_check(self, now_monotonic: float | None = None) -> bool:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return (now - self._last_check_at) >= float(self._cfg.check_interval_s)

    def observe(self, state: dict[str, Any], now_monotonic: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        self._last_check_at = now
        self._check_count += 1
        self._last_state = dict(state)
        if str(state.get("status") or "") == "present":
            self._last_seen_at = now
            self._missing_started_at = None
        elif str(state.get("status") or "") == "missing" and self._missing_started_at is None:
            self._missing_started_at = now
        return self.summary(now_monotonic=now)

    def should_warn(self, now_monotonic: float | None = None) -> bool:
        if not self._cfg.enabled:
            return False
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        if self._missing_started_at is None:
            return False
        missing_for = now - self._missing_started_at
        if missing_for < float(self._cfg.missing_timeout_s):
            return False
        if self._last_warning_at is not None and (now - self._last_warning_at) < float(self._cfg.warning_interval_s):
            return False
        return True

    def mark_warning(self, now_monotonic: float | None = None) -> None:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        self._last_warning_at = now
        self._missing_warning_count += 1

    def summary(self, now_monotonic: float | None = None) -> dict[str, Any]:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        missing_for = 0.0
        if self._missing_started_at is not None:
            missing_for = max(0.0, now - self._missing_started_at)
        return {
            "enabled": bool(self._cfg.enabled),
            "status": str(self._last_state.get("status") or "unavailable"),
            "missing_for_s": round(missing_for, 3),
            "check_count": int(self._check_count),
            "missing_warning_count": int(self._missing_warning_count),
            "last_state": dict(self._last_state),
        }
