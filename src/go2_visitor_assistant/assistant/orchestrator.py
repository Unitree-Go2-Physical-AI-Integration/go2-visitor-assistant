from __future__ import annotations

from typing import Iterable

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from ..config import load_settings
from ..domain.models import AssistantSession, SessionPhase
from ..tools.navigation import NavigationRuntime
from ..tools.recognition_runtime import RecognitionRuntime
from ..tools.registry import DestinationCatalog, VisitorRegistry
from .runtime import ReceptionAgentRuntime
from .transport import TerminalTransport


def _message_text(message: BaseMessage) -> str:
    """Normalize a LangChain message payload into printable plain text."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _print_new_ai_messages(
    agent: ReceptionAgentRuntime,
    transport: TerminalTransport,
    messages: Iterable[BaseMessage],
    already_printed: int,
) -> int:
    """Print only AI messages that were added since the last render pass."""
    ai_messages = [message for message in messages if isinstance(message, AIMessage)]
    # ReAct-style traces can contain multiple AI messages in a single turn
    # (e.g., a planning utterance plus final response). Print only the last
    # user-facing message to avoid duplicate replies.
    new_messages = ai_messages[already_printed:]
    last_text = ""
    for message in new_messages:
        text = _message_text(message).strip()
        if text:
            last_text = text
    last_text = agent.consume_reply_for_output(last_text)
    if last_text:
        transport.print_assistant(last_text)
    return len(ai_messages)


def _startup_checks(settings) -> None:
    """Validate required runtime configuration and input files before startup."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required.")
    if not settings.gallery_path.is_file():
        raise FileNotFoundError(f"gallery_not_found:{settings.gallery_path}")
    if not settings.gallery_metadata_path.is_file():
        raise FileNotFoundError(f"gallery_metadata_not_found:{settings.gallery_metadata_path}")
    if not settings.visitor_registry_path.is_file():
        raise FileNotFoundError(f"visitor_registry_not_found:{settings.visitor_registry_path}")
    if not settings.nav_destinations_path.is_file():
        raise FileNotFoundError(f"nav_destinations_not_found:{settings.nav_destinations_path}")


def main() -> int:
    """Wire the assistant components together and run the main interaction loop."""
    settings = load_settings()
    _startup_checks(settings)

    destinations = DestinationCatalog(settings.nav_destinations_path)
    registry = VisitorRegistry(
        settings.visitor_registry_path,
        destination_catalog=destinations,
        gallery_metadata_path=settings.gallery_metadata_path,
    )
    session = AssistantSession()
    recognition = RecognitionRuntime(settings)
    transport = TerminalTransport()
    navigation = NavigationRuntime(
        settings,
        destinations,
        recognition=recognition,
        emit_assistant_message=transport.print_assistant,
        on_follow_update=lambda summary: setattr(session, "last_follow_verification", dict(summary)),
    )
    agent = ReceptionAgentRuntime(
        settings,
        session,
        registry,
        navigation,
        recognition,
        emit_assistant_message=transport.print_assistant,
    )

    transport.print_system("Reception is ready. Start speaking when a visitor is present. Press Ctrl+C to stop.")
    printed_ai_count = 0
    messages: list[BaseMessage] = []

    try:
        while True:
            user_text = transport.read_user(timeout_s=None)
            if user_text is None:
                break

            if session.phase in {SessionPhase.COMPLETED, SessionPhase.FAILED} or not messages:
                session.start_cycle()
                messages = []
                printed_ai_count = 0

            messages.append(HumanMessage(content=user_text))

            messages = agent.invoke(messages)
            printed_ai_count = _print_new_ai_messages(agent, transport, messages, printed_ai_count)

            if session.phase == SessionPhase.COMPLETED:
                transport.print_system("Cycle completed. Ready for the next visitor.")
            elif session.phase == SessionPhase.FAILED:
                transport.print_system(f"Cycle failed: {session.failure_reason or 'unknown error'}")
                transport.print_system("Ready for the next visitor.")

    except KeyboardInterrupt:
        pass
    finally:
        transport.shutdown()
        navigation.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
