from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gallery import FaceGallery


@dataclass(frozen=True)
class MatchCandidate:
    person_id: str
    score: float


def match_embedding(embedding: np.ndarray, gallery: FaceGallery) -> MatchCandidate:
    if embedding.ndim != 1:
        raise ValueError("embedding_must_be_1d")
    scores = np.dot(gallery.centroids, embedding).astype(np.float32)
    idx = int(np.argmax(scores))
    return MatchCandidate(person_id=gallery.person_ids[idx], score=float(scores[idx]))
