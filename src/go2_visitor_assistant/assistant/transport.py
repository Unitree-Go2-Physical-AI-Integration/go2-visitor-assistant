from __future__ import annotations

import select
import sys


class TerminalTransport:
    """Provide a simple stdin/stdout transport for local text-based interaction."""

    def print_assistant(self, text: str) -> None:
        """Render assistant output to stdout with a consistent prefix."""
        cleaned = str(text).strip()
        if not cleaned:
            return
        print(f"assistant> {cleaned}", flush=True)

    def print_system(self, text: str) -> None:
        """Render system status output to stdout with a distinct prefix."""
        cleaned = str(text).strip()
        if not cleaned:
            return
        print(f"system> {cleaned}", flush=True)

    def read_user(self, prompt: str = "you> ", timeout_s: float | None = None) -> str | None:
        """Read one line of user input from stdin, optionally with a timeout."""
        sys.stdout.write(prompt)
        sys.stdout.flush()

        if timeout_s is None:
            line = sys.stdin.readline()
            return line.rstrip("\n") if line else None

        ready, _, _ = select.select([sys.stdin], [], [], max(0.0, float(timeout_s)))
        if not ready:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return None

        line = sys.stdin.readline()
        return line.rstrip("\n") if line else None

    def shutdown(self) -> None:
        """Release transport resources before process exit."""
        return None
