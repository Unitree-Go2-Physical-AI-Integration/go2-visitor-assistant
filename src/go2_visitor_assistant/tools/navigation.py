from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

from ..config import AssistantSettings
from ..domain.models import NavResult
from ..infra.rosbridge import RosbridgeConnector
from .follow_vision import FollowVisionEscortMonitor
from .recognition_runtime import RecognitionRuntime
from .registry import DestinationCatalog

STATUS_ACCEPTED = 1
STATUS_EXECUTING = 2
STATUS_CANCELING = 3
STATUS_SUCCEEDED = 4
STATUS_CANCELED = 5
STATUS_ABORTED = 6
TERMINAL_STATUSES = {STATUS_SUCCEEDED, STATUS_CANCELED, STATUS_ABORTED}
DEFAULT_FOLLOW_WARNING = "Please keep following me."


def _now_stamp() -> dict[str, int]:
    now = time.time()
    sec = int(now)
    nanosec = int((now - sec) * 1_000_000_000)
    return {"sec": sec, "nanosec": nanosec}


def _to_quaternion(yaw_deg: float) -> dict[str, float]:
    yaw_rad = math.radians(float(yaw_deg))
    half = yaw_rad / 2.0
    return {
        "x": 0.0,
        "y": 0.0,
        "z": math.sin(half),
        "w": math.cos(half),
    }


def _status_name(code: int) -> str:
    mapping = {
        STATUS_ACCEPTED: "accepted",
        STATUS_EXECUTING: "executing",
        STATUS_CANCELING: "canceling",
        STATUS_SUCCEEDED: "succeeded",
        STATUS_CANCELED: "canceled",
        STATUS_ABORTED: "aborted",
    }
    return mapping.get(int(code), "unknown")


class NavigationRuntime:
    def __init__(
        self,
        settings: AssistantSettings,
        destinations: DestinationCatalog,
        recognition: RecognitionRuntime,
        emit_assistant_message: Callable[[str], None] | None = None,
        on_follow_update: Callable[[dict[str, Any]], None] | None = None,
    ):
        self._settings = settings
        self._destinations = destinations
        self._recognition = recognition
        self._emit_assistant_message = emit_assistant_message
        self._on_follow_update = on_follow_update
        self._connector = RosbridgeConnector(
            host=settings.rosbridge_host,
            port=settings.rosbridge_port,
            connect_timeout_s=5.0,
        )
        self._lock = threading.Lock()
        self._status_event = threading.Event()
        self._nav_started_wall_s = 0.0
        self._last_status_code: int | None = None
        self._last_status_payload: dict[str, Any] = {}
        self._follow_warning_lines: list[str] = [DEFAULT_FOLLOW_WARNING]
        self._follow_warning_index = 0
        self._connector.connect()
        self._connector.register_callback(
            topic_name=settings.nav_status_topic,
            topic_type="action_msgs/GoalStatusArray",
            callback=self._on_nav_status,
        )

    def shutdown(self) -> None:
        self._connector.shutdown()

    def set_follow_warning_lines(self, lines: list[str] | None) -> None:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in lines or []:
            text = str(raw).strip()
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(text)
        if not cleaned:
            cleaned = [DEFAULT_FOLLOW_WARNING]
        with self._lock:
            self._follow_warning_lines = cleaned
            self._follow_warning_index = 0

    def _on_nav_status(self, payload: dict[str, Any]) -> None:
        rows = payload.get("status_list")
        if not isinstance(rows, list) or not rows:
            return

        latest_code: int | None = None
        latest_row: dict[str, Any] | None = None
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                latest_code = int(row.get("status"))
            except (TypeError, ValueError):
                continue
            latest_row = row

        if latest_code is None or latest_row is None:
            return

        with self._lock:
            self._last_status_code = latest_code
            self._last_status_payload = dict(latest_row)
            if self._nav_started_wall_s > 0.0:
                self._status_event.set()

    def _emit_follow_warning(self) -> None:
        if self._emit_assistant_message is None:
            return
        with self._lock:
            lines = self._follow_warning_lines or [DEFAULT_FOLLOW_WARNING]
            index = self._follow_warning_index % len(lines)
            text = lines[index]
            self._follow_warning_index = (index + 1) % len(lines)
        self._emit_assistant_message(text)

    def _attach_follow_details(self, details: dict[str, Any], follow_summary: dict[str, Any] | None) -> dict[str, Any]:
        if follow_summary is not None:
            details["follow_verification"] = follow_summary
        return details

    def navigate_to(self, destination_id: str, enable_follow_verification: bool = True) -> NavResult:
        try:
            destination = self._destinations.destinations[destination_id]
        except KeyError as exc:
            raise KeyError(f"destination_not_found:{destination_id}") from exc

        payload = {
            "header": {
                "stamp": _now_stamp(),
                "frame_id": destination.frame_id,
            },
            "pose": {
                "position": {
                    "x": float(destination.x),
                    "y": float(destination.y),
                    "z": 0.0,
                },
                "orientation": _to_quaternion(destination.yaw_deg),
            },
        }

        with self._lock:
            self._nav_started_wall_s = time.time()
            self._last_status_code = None
            self._last_status_payload = {}
            self._status_event.clear()

        self._connector.send_message(
            topic_name="/goal_pose",
            topic_type="geometry_msgs/PoseStamped",
            payload=payload,
        )

        follow_monitor = FollowVisionEscortMonitor(self._settings.follow_vision)
        follow_summary: dict[str, Any] | None = None
        deadline = time.monotonic() + float(self._settings.navigation_timeout_s)
        while time.monotonic() < deadline:
            if enable_follow_verification and self._settings.follow_vision.enabled and follow_monitor.should_check():
                follow_state = self._recognition.follow_check()
                follow_summary = follow_monitor.observe(follow_state)
                if self._on_follow_update is not None:
                    self._on_follow_update(follow_summary)
                if follow_monitor.should_warn():
                    self._emit_follow_warning()
                    follow_monitor.mark_warning()
                    follow_summary = follow_monitor.summary()
                    if self._on_follow_update is not None:
                        self._on_follow_update(follow_summary)

            remaining = max(0.1, deadline - time.monotonic())
            triggered = self._status_event.wait(timeout=min(remaining, 1.0))
            if not triggered:
                continue

            with self._lock:
                status_code = self._last_status_code
                status_payload = dict(self._last_status_payload)
                self._status_event.clear()

            if status_code is None:
                continue
            if status_code not in TERMINAL_STATUSES:
                continue

            if status_code == STATUS_SUCCEEDED:
                if enable_follow_verification:
                    follow_summary = follow_monitor.summary()
                return NavResult(
                    status="succeeded",
                    destination_id=destination.destination_id,
                    destination_name=destination.name,
                    message=f"Navigation to {destination.name} succeeded.",
                    details=self._attach_follow_details(
                        {"nav_status": _status_name(status_code), "status_payload": status_payload},
                        follow_summary,
                    ),
                )

            if enable_follow_verification:
                follow_summary = follow_monitor.summary()
            return NavResult(
                status="failed",
                destination_id=destination.destination_id,
                destination_name=destination.name,
                message=f"Navigation to {destination.name} ended with status {_status_name(status_code)}.",
                details=self._attach_follow_details(
                    {"nav_status": _status_name(status_code), "status_payload": status_payload},
                    follow_summary,
                ),
            )

        if enable_follow_verification:
            follow_summary = follow_monitor.summary()
        return NavResult(
            status="timeout",
            destination_id=destination.destination_id,
            destination_name=destination.name,
            message=f"Navigation to {destination.name} timed out.",
            details=self._attach_follow_details(
                {"timeout_s": float(self._settings.navigation_timeout_s)},
                follow_summary,
            ),
        )
