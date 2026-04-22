from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SessionPhase(str, Enum):
    IDLE = "IDLE"
    RECOGNIZING = "RECOGNIZING"
    AWAITING_HOST_CONFIRMATION = "AWAITING_HOST_CONFIRMATION"
    AWAITING_FALLBACK_INPUT = "AWAITING_FALLBACK_INPUT"
    ESCORTING = "ESCORTING"
    AT_DESTINATION = "AT_DESTINATION"
    RETURNING = "RETURNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class Destination:
    destination_id: str
    name: str
    frame_id: str
    x: float
    y: float
    yaw_deg: float
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class VisitorProfile:
    person_id: str
    display_name: str
    host_name: str
    destination_id: str
    aliases: tuple[str, ...] = ()
    confirmation_hint: str = ""


@dataclass(frozen=True)
class HostProfile:
    host_name: str
    destination_id: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class NavResult:
    status: str
    destination_id: str
    destination_name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolveResult:
    status: str
    destination_id: str | None = None
    destination_name: str | None = None
    matched_via: str | None = None
    host_name: str | None = None
    candidates: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AssistantSession:
    phase: SessionPhase = SessionPhase.IDLE
    recognized_person_id: str | None = None
    active_destination_id: str | None = None
    active_host_name: str | None = None
    last_recognition: dict[str, Any] | None = None
    last_resolution: dict[str, Any] | None = None
    last_nav_result: dict[str, Any] | None = None
    last_follow_verification: dict[str, Any] | None = None
    cycle_id: int = 0
    final_message: str = ""
    failure_reason: str = ""

    def start_cycle(self) -> None:
        self.cycle_id += 1
        self.phase = SessionPhase.IDLE
        self.recognized_person_id = None
        self.active_destination_id = None
        self.active_host_name = None
        self.last_recognition = None
        self.last_resolution = None
        self.last_nav_result = None
        self.last_follow_verification = None
        self.final_message = ""
        self.failure_reason = ""

    def mark_failed(self, reason: str) -> None:
        self.phase = SessionPhase.FAILED
        self.failure_reason = reason

    def mark_completed(self, message: str = "") -> None:
        self.phase = SessionPhase.COMPLETED
        self.final_message = message

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "recognized_person_id": self.recognized_person_id,
            "active_destination_id": self.active_destination_id,
            "active_host_name": self.active_host_name,
            "last_recognition": self.last_recognition,
            "last_resolution": self.last_resolution,
            "last_nav_result": self.last_nav_result,
            "last_follow_verification": self.last_follow_verification,
            "cycle_id": self.cycle_id,
            "final_message": self.final_message,
            "failure_reason": self.failure_reason,
        }
