from __future__ import annotations

import datetime as dt
import uuid
from pathlib import Path
from typing import Any

import cv2

from ..config import FollowVisionConfig
from .realsense_source import (
    RealsenseColorSource,
    RealsenseFrameError,
    RealsenseImportError,
    RealsenseStreamConfig,
)


class FollowVisionError(RuntimeError):
    pass


class _RecentFrameStore:
    def __init__(self, save_dir: Path, max_images: int) -> None:
        self._save_dir = save_dir.expanduser().resolve()
        self._max_images = max(0, int(max_images))
        self._paths: list[Path] = []
        if self._max_images > 0:
            self._save_dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame: Any) -> str | None:
        if self._max_images <= 0:
            return None

        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._save_dir / f"follow_{timestamp}_{uuid.uuid4().hex[:8]}.jpg"
        if not cv2.imwrite(str(path), frame):
            return None

        all_paths = sorted(
            self._save_dir.glob("follow_*.jpg"),
            key=lambda p: p.stat().st_mtime,
        )
        while len(all_paths) > self._max_images:
            old_path = all_paths.pop(0)
            try:
                old_path.unlink(missing_ok=True)
            except Exception:
                pass
        self._paths = all_paths
        return str(path)

    def paths(self) -> list[str]:
        return [str(path) for path in self._paths]


class BackCameraFollowerVerifier:
    def __init__(self, config: FollowVisionConfig):
        self._cfg = config
        self._camera: RealsenseColorSource | None = None
        self._model: Any | None = None
        self._frame_store = _RecentFrameStore(config.save_dir, config.save_last_images)
        self._last_state: dict[str, Any] = self._base_state("unavailable", "not_started")

    def _base_state(self, status: str, reason: str = "") -> dict[str, Any]:
        return {
            "status": status,
            "reason": reason,
            "enabled": bool(self._cfg.enabled),
            "source": "realsense_back",
            "model_path": str(self._cfg.model_path),
            "person_count": 0,
            "best_confidence": 0.0,
            "saved_images": self._frame_store.paths(),
        }

    def _ensure_ready(self) -> None:
        if not self._cfg.enabled:
            raise FollowVisionError("follow_vision_disabled")

        if self._model is None:
            try:
                from ultralytics import YOLO
            except ModuleNotFoundError as exc:
                raise FollowVisionError(f"ultralytics_not_found:{exc}") from exc
            self._model = YOLO(str(self._cfg.model_path))

        if self._camera is None:
            self._camera = RealsenseColorSource(
                RealsenseStreamConfig(
                    width=max(1, int(self._cfg.camera.width)),
                    height=max(1, int(self._cfg.camera.height)),
                    fps=max(1, int(self._cfg.camera.fps)),
                )
            )
            self._camera.warmup(frames=3)

    def close(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    def check(self) -> dict[str, Any]:
        if not self._cfg.enabled:
            self._last_state = self._base_state("unavailable", "disabled")
            return dict(self._last_state)

        try:
            self._ensure_ready()
            if self._camera is None or self._model is None:
                raise FollowVisionError("follow_vision_not_ready")

            frame = self._camera.capture(timeout_ms=1500)
            results = self._model.predict(
                source=frame,
                classes=[0],
                conf=float(self._cfg.confidence),
                verbose=False,
            )
            detections: list[dict[str, Any]] = []
            annotated = frame.copy()
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    try:
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    except Exception:
                        continue
                    detections.append(
                        {
                            "confidence": conf,
                            "bbox_px": {
                                "x1": int(x1),
                                "y1": int(y1),
                                "x2": int(x2),
                                "y2": int(y2),
                            },
                        }
                    )
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(
                        annotated,
                        f"person {conf:.2f}",
                        (int(x1), max(0, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

            saved_path = self._frame_store.save(annotated)
            best_conf = max((float(row["confidence"]) for row in detections), default=0.0)
            status = "present" if detections else "missing"
            self._last_state = {
                "status": status,
                "reason": "",
                "enabled": True,
                "source": "realsense_back",
                "model_path": str(self._cfg.model_path),
                "person_count": len(detections),
                "best_confidence": best_conf,
                "detections": detections,
                "saved_image": saved_path,
                "saved_images": self._frame_store.paths(),
                "checked_at": dt.datetime.now().isoformat(timespec="seconds"),
            }
            return dict(self._last_state)
        except (FollowVisionError, RealsenseImportError, RealsenseFrameError) as exc:
            self._last_state = self._base_state("unavailable", str(exc))
            return dict(self._last_state)
        except Exception as exc:
            self._last_state = self._base_state("unavailable", str(exc))
            return dict(self._last_state)

