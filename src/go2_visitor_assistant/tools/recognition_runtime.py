from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from ..config import AssistantSettings


def _base_error_result(error_code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "error",
        "person_id": None,
        "confidence": 0.0,
        "best_score": 0.0,
        "threshold": 0.0,
        "frames_processed": 0,
        "frames_with_face": 0,
        "vote_counts": {},
        "latency_ms": 0,
        "error_code": error_code,
        "details": {"message": message},
    }
    if details:
        payload["details"].update(details)
    return payload


def _follow_unavailable_result(reason: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "unavailable",
        "reason": reason,
        "enabled": True,
        "source": "realsense_back",
        "model_path": "",
        "person_count": 0,
        "best_confidence": 0.0,
        "saved_images": [],
    }
    if details:
        payload["details"] = details
    return payload


def _normalize_identify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "status": str(payload.get("status") or "error"),
        "person_id": payload.get("person_id"),
        "confidence": float(payload.get("confidence") or 0.0),
        "best_score": float(payload.get("best_score") or 0.0),
        "threshold": float(payload.get("threshold") or 0.0),
        "frames_processed": int(payload.get("frames_processed") or 0),
        "frames_with_face": int(payload.get("frames_with_face") or 0),
        "vote_counts": payload.get("vote_counts") if isinstance(payload.get("vote_counts"), dict) else {},
        "latency_ms": int(payload.get("latency_ms") or 0),
        "error_code": payload.get("error_code"),
    }
    details = payload.get("details")
    if isinstance(details, dict):
        normalized["details"] = details
    return normalized


def _normalize_follow_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "status": str(payload.get("status") or "unavailable"),
        "reason": str(payload.get("reason") or ""),
        "enabled": bool(payload.get("enabled", True)),
        "source": str(payload.get("source") or "realsense_back"),
        "model_path": str(payload.get("model_path") or ""),
        "person_count": int(payload.get("person_count") or 0),
        "best_confidence": float(payload.get("best_confidence") or 0.0),
    }
    if isinstance(payload.get("detections"), list):
        normalized["detections"] = payload["detections"]
    if payload.get("saved_image") is not None:
        normalized["saved_image"] = payload.get("saved_image")
    saved_images = payload.get("saved_images")
    if isinstance(saved_images, list):
        normalized["saved_images"] = [str(row) for row in saved_images]
    else:
        normalized["saved_images"] = []
    if payload.get("checked_at") is not None:
        normalized["checked_at"] = str(payload.get("checked_at"))
    if isinstance(payload.get("details"), dict):
        normalized["details"] = payload["details"]
    return normalized


class LocalRecognitionRuntime:
    def __init__(self, settings: AssistantSettings):
        self._settings = settings

        # Import lazily so the assistant runtime can run without recognition GPU deps.
        from ..recognition.embedder import FaceEmbedder
        from ..recognition.follow_verifier import BackCameraFollowerVerifier
        from ..recognition.gallery import FaceGallery, load_gallery
        from ..recognition.identify import identify_once
        from ..recognition.unitree_front_source import UnitreeFrontCameraConfig, UnitreeFrontCameraSource

        self._identify_once = identify_once
        self._follow_verifier = BackCameraFollowerVerifier(settings.follow_vision)
        self._gallery: FaceGallery = load_gallery(settings.gallery_path)
        self._embedder = FaceEmbedder(
            det_size=(
                int(settings.identify.detector.det_width),
                int(settings.identify.detector.det_height),
            )
        )
        self._unitree_front_source = None
        if str(settings.identify.capture_source).strip().lower() == "unitree_front":
            self._unitree_front_source = UnitreeFrontCameraSource(
                UnitreeFrontCameraConfig(
                    network_interface=str(settings.identify.unitree_front.network_interface),
                    video_timeout_s=float(settings.identify.unitree_front.video_timeout_s),
                    sport_timeout_s=float(settings.identify.unitree_front.sport_timeout_s),
                    sit_settle_s=float(settings.identify.unitree_front.sit_settle_s),
                    rise_settle_s=float(settings.identify.unitree_front.rise_settle_s),
                )
            )

    def identify_current_visitor(self) -> dict[str, Any]:
        save_dir: Path | None = self._settings.debug_save_burst_dir
        return self._identify_once(
            gallery_path=self._settings.gallery_path,
            threshold=float(self._settings.identify.threshold),
            burst_frames=int(self._settings.identify.burst_frames),
            capture_source=str(self._settings.identify.capture_source),
            color_width=int(self._settings.identify.camera.width),
            color_height=int(self._settings.identify.camera.height),
            color_fps=int(self._settings.identify.camera.fps),
            det_width=int(self._settings.identify.detector.det_width),
            det_height=int(self._settings.identify.detector.det_height),
            frame_timeout_ms=1500,
            warmup_frames=3,
            unitree_network_interface=str(self._settings.identify.unitree_front.network_interface),
            unitree_video_timeout_s=float(self._settings.identify.unitree_front.video_timeout_s),
            unitree_sport_timeout_s=float(self._settings.identify.unitree_front.sport_timeout_s),
            unitree_sit_settle_s=float(self._settings.identify.unitree_front.sit_settle_s),
            unitree_rise_settle_s=float(self._settings.identify.unitree_front.rise_settle_s),
            save_burst_dir=save_dir,
            preloaded_gallery=self._gallery,
            preloaded_embedder=self._embedder,
            preloaded_unitree_front_source=self._unitree_front_source,
        )

    def follow_check(self) -> dict[str, Any]:
        return self._follow_verifier.check()

    def close(self) -> None:
        try:
            self._follow_verifier.close()
        except Exception:
            pass


class RemoteRecognitionRuntime:
    def __init__(self, settings: AssistantSettings):
        self._url = f"ws://{settings.recognition_ws_host}:{settings.recognition_ws_port}"
        self._timeout_s = float(settings.recognition_ws_timeout_s)
        self._recv_grace_s = 10.0
        self._follow_open_timeout_s = min(self._timeout_s, 2.0)
        self._follow_recv_grace_s = 1.0

    async def _request_result(
        self,
        op: str,
        open_timeout_s: float,
        recv_grace_s: float,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        try:
            import websockets
        except ImportError as exc:
            return None, {
                "error_code": "websocket_dependency_missing",
                "message": "websockets package is required for remote recognition transport",
                "details": {"exception": str(exc)},
            }

        request = {"op": op}
        recv_timeout_s = max(float(open_timeout_s) + float(recv_grace_s), 3.0)
        try:
            async with websockets.connect(
                self._url,
                open_timeout=float(open_timeout_s),
                close_timeout=1.0,
                max_size=2_000_000,
            ) as socket:
                await socket.send(json.dumps(request, separators=(",", ":"), ensure_ascii=True))
                raw = await asyncio.wait_for(socket.recv(), timeout=recv_timeout_s)
        except asyncio.TimeoutError as exc:
            return None, {
                "error_code": "recognition_service_timeout",
                "message": f"recognition service did not respond within {recv_timeout_s:.1f}s",
                "details": {
                    "exception": str(exc),
                    "url": self._url,
                    "timeout_s": recv_timeout_s,
                    "open_timeout_s": float(open_timeout_s),
                    "recv_grace_s": float(recv_grace_s),
                    "op": op,
                },
            }
        except Exception as exc:
            return None, {
                "error_code": "recognition_service_unavailable",
                "message": f"failed to reach recognition service at {self._url}",
                "details": {"exception": str(exc), "url": self._url, "op": op},
            }

        try:
            payload = json.loads(raw)
        except Exception as exc:
            return None, {
                "error_code": "recognition_service_bad_json",
                "message": "recognition service returned invalid JSON",
                "details": {"exception": str(exc), "op": op},
            }

        if not isinstance(payload, dict):
            return None, {
                "error_code": "recognition_service_protocol_error",
                "message": "recognition service response must be a JSON object",
                "details": {"op": op},
            }

        if payload.get("ok") is not True:
            return None, {
                "error_code": str(payload.get("error_code") or "recognition_service_error"),
                "message": str(payload.get("message") or "recognition service returned error"),
                "details": {"service_payload": payload, "op": op},
            }

        result = payload.get("result")
        if not isinstance(result, dict):
            return None, {
                "error_code": "recognition_service_protocol_error",
                "message": "recognition service response missing result object",
                "details": {"service_payload": payload, "op": op},
            }
        return result, None

    async def _identify_async(self) -> dict[str, Any]:
        result, error = await self._request_result(
            "identify_current_visitor",
            open_timeout_s=self._timeout_s,
            recv_grace_s=self._recv_grace_s,
        )
        if error is not None:
            return _base_error_result(
                str(error.get("error_code") or "recognition_service_error"),
                str(error.get("message") or "recognition service error"),
                error.get("details") if isinstance(error.get("details"), dict) else None,
            )
        assert result is not None
        return _normalize_identify_payload(result)

    async def _follow_async(self) -> dict[str, Any]:
        result, error = await self._request_result(
            "follow_check",
            open_timeout_s=self._follow_open_timeout_s,
            recv_grace_s=self._follow_recv_grace_s,
        )
        if error is not None:
            details = error.get("details") if isinstance(error.get("details"), dict) else None
            return _follow_unavailable_result(str(error.get("error_code") or "recognition_service_error"), details)
        assert result is not None
        return _normalize_follow_payload(result)

    def identify_current_visitor(self) -> dict[str, Any]:
        return asyncio.run(self._identify_async())

    def follow_check(self) -> dict[str, Any]:
        return asyncio.run(self._follow_async())


class RecognitionRuntime:
    def __init__(self, settings: AssistantSettings):
        transport = str(settings.recognition_transport).lower()
        if transport == "local":
            self._runtime = LocalRecognitionRuntime(settings)
        else:
            self._runtime = RemoteRecognitionRuntime(settings)

    def identify_current_visitor(self) -> dict[str, Any]:
        return self._runtime.identify_current_visitor()

    def follow_check(self) -> dict[str, Any]:
        return self._runtime.follow_check()
