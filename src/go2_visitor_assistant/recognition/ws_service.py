from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from ..config import load_settings
from ..tools.recognition_runtime import LocalRecognitionRuntime


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def _ok(result: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "result": result}


def _error(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error_code": code, "message": message}
    if details:
        payload["details"] = details
    return payload


async def _send_or_stop(socket: Any, payload: dict[str, Any]) -> bool:
    try:
        await socket.send(_json(payload))
        return True
    except Exception as exc:
        # Peer closed normally before we could send (common when client-side timeout fires).
        if exc.__class__.__name__.startswith("ConnectionClosed"):
            return False
        raise


async def _dispatch(runtime: LocalRecognitionRuntime, request: dict[str, Any]) -> dict[str, Any]:
    op = str(request.get("op") or "").strip()
    handlers = {
        "identify_current_visitor": runtime.identify_current_visitor,
        "follow_check": runtime.follow_check,
    }
    handler = handlers.get(op)
    if handler is None:
        return _error("unsupported_op", f"unsupported op: {op or '<empty>'}")

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, handler)
        return _ok(result)
    except Exception as exc:
        return _error("recognition_runtime_error", str(exc))


async def _handle_client(socket: Any, runtime: LocalRecognitionRuntime) -> None:
    async for raw in socket:
        try:
            request = json.loads(raw)
        except Exception as exc:
            sent = await _send_or_stop(
                socket, _error("invalid_json", "request must be valid JSON", {"exception": str(exc)})
            )
            if not sent:
                return
            continue

        if not isinstance(request, dict):
            sent = await _send_or_stop(socket, _error("invalid_request", "request payload must be a JSON object"))
            if not sent:
                return
            continue

        response = await _dispatch(runtime, request)
        sent = await _send_or_stop(socket, response)
        if not sent:
            return


async def _serve(runtime: LocalRecognitionRuntime, host: str, port: int) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError(
            "websockets package is required for recognition_ws_service; "
            "install it in the Python runtime used for this service."
        ) from exc

    async with websockets.serve(
        lambda socket: _handle_client(socket, runtime),
        host=host,
        port=int(port),
        max_size=2_000_000,
        ping_interval=20.0,
        ping_timeout=20.0,
    ):
        print(f"Recognition service listening on ws://{host}:{port}", flush=True)
        await asyncio.Future()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run WebSocket recognition service for Go2 Visitor Assistant.")
    parser.add_argument("--host", default="", help="Bind host. Defaults to RECOGNITION_WS_HOST from .env.")
    parser.add_argument("--port", type=int, default=0, help="Bind port. Defaults to RECOGNITION_WS_PORT from .env.")
    return parser


def main() -> int:
    settings = load_settings()
    args = build_parser().parse_args()
    host = str(args.host or settings.recognition_ws_host or "127.0.0.1")
    port = int(args.port or settings.recognition_ws_port or 8765)

    runtime = LocalRecognitionRuntime(settings)
    try:
        asyncio.run(_serve(runtime, host, port))
    except KeyboardInterrupt:
        print("Recognition service stopped.", flush=True)
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
