from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class GpuProviderUnavailableError(RuntimeError):
    def __init__(self, message: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class FaceEmbeddingResult:
    embedding: np.ndarray
    bbox: tuple[float, float, float, float]


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        raise ValueError("zero_norm_embedding")
    return (vec / norm).astype(np.float32)


def _area(bbox: Any) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class FaceEmbedder:
    def __init__(self, det_size: tuple[int, int] = (640, 640)):
        self._requested_provider = "CUDAExecutionProvider"
        self._diagnostics: dict[str, Any] = {}

        try:
            import onnxruntime as ort
        except Exception as exc:
            raise GpuProviderUnavailableError(
                f"onnxruntime_import_failed:{exc}",
                diagnostics={"requested_provider": self._requested_provider},
            ) from exc

        available = list(ort.get_available_providers())
        self._diagnostics["onnxruntime_available_providers"] = available
        self._diagnostics["requested_provider"] = self._requested_provider
        if self._requested_provider not in available:
            raise GpuProviderUnavailableError(
                "gpu_provider_unavailable",
                diagnostics=dict(self._diagnostics),
            )

        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:
            raise GpuProviderUnavailableError(
                f"insightface_import_failed:{exc}",
                diagnostics=dict(self._diagnostics),
            ) from exc

        try:
            self._app = FaceAnalysis(name="buffalo_l", providers=[self._requested_provider])
            self._app.prepare(ctx_id=0, det_size=det_size)
        except Exception as exc:
            raise GpuProviderUnavailableError(
                f"insightface_gpu_init_failed:{exc}",
                diagnostics=dict(self._diagnostics),
            ) from exc

        model_providers = self._collect_model_providers(self._app)
        self._diagnostics["insightface_model_providers"] = model_providers

        active_has_cuda = False
        for providers in model_providers.values():
            if isinstance(providers, list) and self._requested_provider in providers:
                active_has_cuda = True
                break
        if not active_has_cuda:
            raise GpuProviderUnavailableError(
                "gpu_provider_unavailable",
                diagnostics=dict(self._diagnostics),
            )

    @staticmethod
    def _collect_model_providers(app: Any) -> dict[str, list[str] | None]:
        details: dict[str, list[str] | None] = {}
        models = getattr(app, "models", {})
        if not isinstance(models, dict):
            return details

        for name, model in models.items():
            providers: list[str] | None = None
            session = getattr(model, "session", None)
            if session is None:
                session = getattr(model, "sess", None)
            if session is not None and hasattr(session, "get_providers"):
                try:
                    providers = list(session.get_providers())
                except Exception:
                    providers = None
            details[str(name)] = providers
        return details

    @property
    def diagnostics(self) -> dict[str, Any]:
        return dict(self._diagnostics)

    def extract_best(self, image_bgr: np.ndarray) -> FaceEmbeddingResult | None:
        faces = self._app.get(image_bgr)
        if not faces:
            return None

        face = max(faces, key=lambda f: _area(getattr(f, "bbox", [0, 0, 0, 0])))
        bbox = tuple(float(v) for v in face.bbox)
        embedding = _normalize(np.asarray(face.embedding, dtype=np.float32))
        return FaceEmbeddingResult(embedding=embedding, bbox=bbox)
