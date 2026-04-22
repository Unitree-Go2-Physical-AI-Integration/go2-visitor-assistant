from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from ..config import AssistantSettings
from ..domain.models import AssistantSession, SessionPhase
from ..tools.navigation import NavigationRuntime
from ..tools.recognition_runtime import RecognitionRuntime
from ..tools.registry import VisitorRegistry

try:
    from rai.agents.langchain.core import create_react_runnable
except ImportError as exc:  # pragma: no cover - import error depends on local install
    raise RuntimeError(
        "RAI packages are not importable. Add the local rai-main source tree to PYTHONPATH "
        "or install the RAI dependencies before running the assistant."
    ) from exc


def _json(payload: dict[str, Any]) -> str:
    """Serialize tool responses into compact JSON strings for the agent."""
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def _message_text(message: BaseMessage | Any) -> str:
    """Normalize a LangChain message payload into plain text."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


class ReceptionAgentRuntime:
    """Wrap the LLM agent plus the stateful tools used during visitor reception."""

    def __init__(
        self,
        settings: AssistantSettings,
        session: AssistantSession,
        registry: VisitorRegistry,
        navigation: NavigationRuntime,
        recognition: RecognitionRuntime,
        emit_assistant_message: Callable[[str], None] | None = None,
    ) -> None:
        """Create the chat model and bind it to the assistant toolset and prompt."""
        self._session = session
        self._registry = registry
        self._navigation = navigation
        self._recognition = recognition
        self._emit_assistant_message = emit_assistant_message
        self._runtime_line_lock = threading.Lock()
        self._pending_runtime_line: str | None = None
        self._follow_warning_cache_lock = threading.Lock()
        self._follow_warning_cache: dict[str, list[str]] = {}
        self._llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
        )
        self._agent = create_react_runnable(
            llm=self._llm,
            tools=self._build_tools(),
            system_prompt=self._system_prompt(),
        )

    def invoke(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Run one agent turn and return the updated LangChain message history."""
        state = self._agent.invoke({"messages": messages})
        return list(state["messages"])

    def _allowed(self, *phases: SessionPhase) -> bool:
        """Check whether the current session phase permits a tool call."""
        return self._session.phase in phases

    def _invalid_phase(self, tool_name: str, allowed: tuple[SessionPhase, ...]) -> str:
        """Build a structured error payload for tool calls made in the wrong phase."""
        return _json(
            {
                "status": "error",
                "error_code": "invalid_phase",
                "tool": tool_name,
                "phase": self._session.phase.value,
                "allowed_phases": [phase.value for phase in allowed],
            }
        )

    def _emit_runtime_line(self, text: str) -> None:
        """Emit an immediate assistant line outside the normal post-turn rendering path."""
        cleaned = str(text).strip()
        if not cleaned or self._emit_assistant_message is None:
            return
        with self._runtime_line_lock:
            self._pending_runtime_line = cleaned
        self._emit_assistant_message(cleaned)

    @staticmethod
    def _normalize_output_text(text: str) -> str:
        """Normalize assistant text for duplicate suppression across output paths."""
        normalized = str(text).strip().lower()
        normalized = re.sub(r"[^\w\s]", "", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def consume_reply_for_output(self, text: str) -> str:
        """Suppress a final agent reply if the same line was already emitted during a tool call."""
        cleaned = str(text).strip()
        with self._runtime_line_lock:
            pending = self._pending_runtime_line
            self._pending_runtime_line = None
        if not cleaned:
            return ""
        if pending and self._normalize_output_text(cleaned) == self._normalize_output_text(pending):
            return ""
        return cleaned

    @staticmethod
    def _sanitize_follow_warning_lines(lines: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in lines:
            line = str(raw).strip()
            line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line)
            line = re.sub(r"\s+", " ", line).strip().strip("\"'")
            if not line:
                continue
            if line[-1] not in ".!?":
                line = f"{line}."
            key = line.lower()
            if key in seen:
                continue
            seen.add(key)
            cleaned.append(line[:90].rstrip())
            if len(cleaned) >= 3:
                break
        return cleaned

    def _generate_follow_warning_lines(self, destination_name: str) -> list[str]:
        default_lines = [
            "Please keep following me.",
            "Please stay close behind me.",
            "If you lose me, call out to me.",
        ]
        cache_key = str(destination_name).strip().lower() or "default"
        with self._follow_warning_cache_lock:
            cached = self._follow_warning_cache.get(cache_key)
        if cached:
            return list(cached)

        lines = list(default_lines)
        try:
            response = self._llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You write short spoken escort reminders for a robot. "
                            "Return only a JSON array with exactly three strings."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Destination: {destination_name or 'office'}.\n"
                            "Need: 3 polite reminder lines said when the visitor stops following.\n"
                            "Constraints: each line under 9 words, simple English, no emojis, no numbering."
                        )
                    ),
                ]
            )
            raw_text = _message_text(response).strip()
            candidates: list[str] = []
            try:
                payload = json.loads(raw_text)
                if isinstance(payload, list):
                    candidates = [str(item) for item in payload]
            except json.JSONDecodeError:
                bracket_start = raw_text.find("[")
                bracket_end = raw_text.rfind("]")
                if bracket_start != -1 and bracket_end > bracket_start:
                    maybe_json = raw_text[bracket_start : bracket_end + 1]
                    payload = json.loads(maybe_json)
                    if isinstance(payload, list):
                        candidates = [str(item) for item in payload]
                else:
                    candidates = [row for row in raw_text.splitlines() if row.strip()]

            sanitized = self._sanitize_follow_warning_lines(candidates)
            if sanitized:
                lines = sanitized
        except Exception:
            lines = list(default_lines)

        with self._follow_warning_cache_lock:
            self._follow_warning_cache[cache_key] = list(lines)
        return list(lines)

    def _system_prompt(self) -> str:
        """Define the agent's role, workflow, and tool-usage constraints."""
        return (
            "You are the reception assistant for a quadruped office robot. "
            "Use the provided tools to identify visitors, confirm their host, escort them, and optionally return to arrival pose. "
            "Keep responses short and professional. "
            "Never invent visitors, hosts, rooms, or destinations. "
            "Rely only on tool outputs. "
            "Workflow rules: "
            "1) Conversation begins from the human's actual words; there are no transport-layer command phrases. "
            "2) When the phase is IDLE, begin the receptionist workflow by calling identify_current_visitor before giving a normal conversational answer. "
            "3) When identify_current_visitor returns status ok and the phase becomes AWAITING_HOST_CONFIRMATION, call get_visitor_profile, tell the visitor who you believe they are and which host is on file, and ask for confirmation. Include a brief thank-you in that confirmation question. "
            "4) Do not call navigate_to_destination immediately after get_visitor_profile. While the phase is AWAITING_HOST_CONFIRMATION, navigation is allowed by code but should only be used after the visitor has clearly confirmed the recognized host or after the conversation has moved to an explicitly resolved fallback destination. "
            "5) If the recognition result is unknown, no_face, denied, or the visitor corrects the recognized host, ask for the intended host or destination and use resolve_host_or_destination. "
            "5a) Whenever you ask the visitor for confirmation or clarification, include a short thank-you phrase. "
            "6) When you are ready to escort the visitor, call navigate_to_destination with the resolved destination_id and a short spoken_intro. The spoken_intro is said immediately before motion starts, so make it a brief natural escort invitation that fits the destination. Do not repeat the same sentence again as a normal assistant reply in that turn. "
            "7) If resolve_host_or_destination returns ambiguous, ask a short disambiguation question and wait for the user's answer. If it returns unresolved, ask once again for the host or destination more clearly. "
            "8) If the user requests a fresh scan while the phase is IDLE, AWAITING_HOST_CONFIRMATION, or AWAITING_FALLBACK_INPUT, call identify_current_visitor again instead of guessing. "
            "9) After navigation succeeds, answer at most one short follow-up question if needed, then ask whether the robot should return to reception. "
            "10) If the visitor is done or the human message is exactly '<<timeout>>', call return_to_arrival_pose with a short farewell message that fits leaving the visitor at the current place. That farewell is said immediately before the robot departs, so do not repeat the same sentence again as a normal assistant reply in that turn. "
            "11) If a tool returns an error, explain it briefly and end the session. "
            "12) Do not invent visitor identities, host names, destinations, or navigation outcomes. Use get_session_context when unsure about the current state."
        )

    def _build_tools(self) -> list[Any]:
        """Create the tool functions exposed to the ReAct agent for this session."""
        session = self._session
        registry = self._registry
        navigation = self._navigation
        recognition = self._recognition

        @tool
        def identify_current_visitor() -> str:
            """Identify the visitor standing in front of the robot."""
            allowed = (
                SessionPhase.IDLE,
                SessionPhase.AWAITING_HOST_CONFIRMATION,
                SessionPhase.AWAITING_FALLBACK_INPUT,
            )
            if not self._allowed(*allowed):
                return self._invalid_phase("identify_current_visitor", allowed)

            session.recognized_person_id = None
            session.active_destination_id = None
            session.active_host_name = None
            session.last_recognition = None
            session.last_resolution = None
            session.phase = SessionPhase.RECOGNIZING
            result = recognition.identify_current_visitor()
            session.last_recognition = result

            status = str(result.get("status") or "error")
            if status == "ok":
                person_id = str(result.get("person_id") or "")
                if person_id and person_id in registry.visitors:
                    session.recognized_person_id = person_id
                    session.phase = SessionPhase.AWAITING_HOST_CONFIRMATION
                else:
                    # Face was recognized, but there is no valid registry mapping.
                    session.recognized_person_id = None
                    session.phase = SessionPhase.AWAITING_FALLBACK_INPUT
            elif status in {"unknown", "no_face"}:
                session.recognized_person_id = None
                session.phase = SessionPhase.AWAITING_FALLBACK_INPUT
            else:
                session.mark_failed(str(result.get("error_code") or "recognition_failed"))

            return _json(
                {
                    "status": status,
                    "phase": session.phase.value,
                    "recognized_person_id": session.recognized_person_id,
                    "recognition": result,
                }
            )

        @tool
        def get_visitor_profile(person_id: str) -> str:
            """Look up a recognized visitor profile by person_id."""
            allowed = (SessionPhase.AWAITING_HOST_CONFIRMATION,)
            if not self._allowed(*allowed):
                return self._invalid_phase("get_visitor_profile", allowed)

            try:
                profile = registry.get_visitor_profile(person_id)
            except KeyError as exc:
                session.mark_failed(str(exc))
                return _json(
                    {"status": "error", "error_code": "visitor_not_found", "message": str(exc)}
                )

            session.active_destination_id = profile.destination_id
            session.active_host_name = profile.host_name
            destination = registry.destination_catalog.destinations[profile.destination_id]
            return _json(
                {
                    "status": "ok",
                    "profile": {
                        "person_id": profile.person_id,
                        "display_name": profile.display_name,
                        "host_name": profile.host_name,
                        "destination_id": profile.destination_id,
                        "destination_name": destination.name,
                        "confirmation_hint": profile.confirmation_hint,
                    },
                    "phase": session.phase.value,
                }
            )

        @tool
        def resolve_host_or_destination(user_text: str) -> str:
            """Resolve freeform human text into a host-mapped destination or direct destination."""
            allowed = (
                SessionPhase.AWAITING_HOST_CONFIRMATION,
                SessionPhase.AWAITING_FALLBACK_INPUT,
            )
            if not self._allowed(*allowed):
                return self._invalid_phase("resolve_host_or_destination", allowed)

            session.phase = SessionPhase.AWAITING_FALLBACK_INPUT
            result = registry.resolve_host_or_destination(user_text)
            session.last_resolution = result.to_dict()

            if result.status == "resolved":
                session.active_destination_id = result.destination_id
                session.active_host_name = result.host_name

            return _json({"status": "ok", "resolution": result.to_dict(), "phase": session.phase.value})

        @tool
        def navigate_to_destination(destination_id: str, spoken_intro: str = "") -> str:
            """Navigate the robot to a resolved destination_id, optionally speaking a short intro first."""
            allowed = (
                SessionPhase.AWAITING_HOST_CONFIRMATION,
                SessionPhase.AWAITING_FALLBACK_INPUT,
            )
            if not self._allowed(*allowed):
                return self._invalid_phase("navigate_to_destination", allowed)

            if destination_id not in registry.destination_catalog.destinations:
                session.mark_failed(f"destination_not_found:{destination_id}")
                return _json(
                    {"status": "error", "error_code": "destination_not_found", "message": destination_id}
                )

            destination = registry.destination_catalog.destinations[destination_id]
            warning_lines = self._generate_follow_warning_lines(destination.name)
            navigation.set_follow_warning_lines(warning_lines)
            self._emit_runtime_line(spoken_intro)
            session.phase = SessionPhase.ESCORTING
            session.active_destination_id = destination_id
            try:
                nav_result = navigation.navigate_to(destination_id, enable_follow_verification=True)
            except Exception as exc:
                session.mark_failed(str(exc))
                return _json(
                    {"status": "error", "error_code": "navigation_runtime_error", "message": str(exc)}
                )

            session.last_nav_result = nav_result.to_dict()
            details = nav_result.details if isinstance(nav_result.details, dict) else {}
            follow_summary = details.get("follow_verification")
            if isinstance(follow_summary, dict):
                session.last_follow_verification = dict(follow_summary)
            if nav_result.status == "succeeded":
                session.phase = SessionPhase.AT_DESTINATION
            else:
                session.mark_failed(nav_result.message)

            return _json(
                {
                    "status": "ok",
                    "phase": session.phase.value,
                    "spoken_intro_emitted": bool(str(spoken_intro).strip()),
                    "navigation": nav_result.to_dict(),
                }
            )

        @tool
        def return_to_arrival_pose(farewell: str = "") -> str:
            """Return the robot to the configured arrival pose, optionally speaking a farewell first."""
            allowed = (SessionPhase.AT_DESTINATION,)
            if not self._allowed(*allowed):
                return self._invalid_phase("return_to_arrival_pose", allowed)

            self._emit_runtime_line(farewell)

            if not registry.arrival_destination_id:
                session.mark_completed("arrival_pose_not_configured")
                return _json(
                    {
                        "status": "ok",
                        "phase": session.phase.value,
                        "message": "Arrival destination is not configured; session ended without return navigation.",
                        "farewell_emitted": bool(str(farewell).strip()),
                        "navigation": None,
                    }
                )

            arrival_destination_id = registry.arrival_destination_id
            destination = registry.destination_catalog.destinations.get(arrival_destination_id)

            session.phase = SessionPhase.RETURNING

            def _return_worker() -> None:
                try:
                    nav_result = navigation.navigate_to(arrival_destination_id, enable_follow_verification=False)
                    # Keep latest background return status for debugging/observability.
                    session.last_nav_result = nav_result.to_dict()
                except Exception as exc:
                    session.last_nav_result = {
                        "status": "failed",
                        "destination_id": arrival_destination_id,
                        "destination_name": getattr(destination, "name", arrival_destination_id),
                        "message": str(exc),
                        "details": {"background": True},
                    }

            threading.Thread(target=_return_worker, name="return_to_arrival_pose", daemon=True).start()
            session.mark_completed("return_to_arrival_started")

            return _json(
                {
                    "status": "ok",
                    "phase": session.phase.value,
                    "farewell_emitted": bool(str(farewell).strip()),
                    "navigation": {
                        "status": "started",
                        "destination_id": arrival_destination_id,
                        "destination_name": getattr(destination, "name", arrival_destination_id),
                        "message": "Return to arrival pose started in background.",
                        "details": {"background": True},
                    },
                }
            )

        @tool
        def get_session_context() -> str:
            """Return the current structured session state and active config pointers."""
            return _json(
                {
                    "status": "ok",
                    "session": session.to_dict(),
                    "arrival_destination_id": registry.arrival_destination_id,
                }
            )

        @tool
        def end_session(reason: str = "") -> str:
            """End the current visitor session."""
            session.mark_completed(reason.strip() or "ended_by_agent")
            return _json({"status": "ok", "phase": session.phase.value, "reason": session.final_message})

        return [
            identify_current_visitor,
            get_visitor_profile,
            resolve_host_or_destination,
            navigate_to_destination,
            return_to_arrival_pose,
            get_session_context,
            end_session,
        ]
