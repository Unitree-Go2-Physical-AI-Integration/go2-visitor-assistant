from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        raise ValueError("zero_norm_vector")
    return (vec / norm).astype(np.float32)


@dataclass(frozen=True)
class FaceGallery:
    person_ids: list[str]
    centroids: np.ndarray
    sample_counts: np.ndarray

    def __post_init__(self) -> None:
        if len(self.person_ids) == 0:
            raise ValueError("gallery_empty")
        if self.centroids.ndim != 2:
            raise ValueError("gallery_centroids_invalid")
        if self.centroids.shape[0] != len(self.person_ids):
            raise ValueError("gallery_rows_mismatch")
        if self.sample_counts.shape[0] != len(self.person_ids):
            raise ValueError("gallery_counts_mismatch")


def save_gallery(path: Path, gallery: FaceGallery, metadata: dict[str, Any]) -> tuple[Path, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        person_ids=np.asarray(gallery.person_ids),
        centroids=np.asarray(gallery.centroids, dtype=np.float32),
        sample_counts=np.asarray(gallery.sample_counts, dtype=np.int32),
    )
    meta_path = path.with_suffix(".json")
    payload = dict(metadata)
    payload.setdefault("created_at", time.time())
    payload.setdefault("gallery_file", str(path))
    payload.setdefault("people", gallery.person_ids)
    payload.setdefault("sample_counts", gallery.sample_counts.astype(int).tolist())
    payload.setdefault("embedding_dim", int(gallery.centroids.shape[1]))
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path, meta_path


def load_gallery(path: Path) -> FaceGallery:
    if not path.is_file():
        raise FileNotFoundError(f"gallery_not_found:{path}")
    with np.load(path, allow_pickle=False) as data:
        person_ids = [str(v) for v in data["person_ids"].tolist()]
        centroids = np.asarray(data["centroids"], dtype=np.float32)
        counts = np.asarray(data["sample_counts"], dtype=np.int32)

    for i in range(centroids.shape[0]):
        centroids[i] = normalize(centroids[i])

    return FaceGallery(person_ids=person_ids, centroids=centroids, sample_counts=counts)
