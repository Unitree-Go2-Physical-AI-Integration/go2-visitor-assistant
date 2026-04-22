from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..config import DEFAULT_DET_HEIGHT, DEFAULT_DET_WIDTH, DEFAULT_UNKNOWN_THRESHOLD
from .embedder import FaceEmbedder, GpuProviderUnavailableError
from .gallery import FaceGallery, normalize, save_gallery

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_DEFAULT_BRIGHTNESS_DELTAS = (-20, 20)
_DEFAULT_CROP_SCALES = (0.92,)


def _print(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=True))
        return
    print(json.dumps(payload, indent=2, ensure_ascii=True))


def _collect_images(person_dir: Path) -> list[Path]:
    paths = [
        p
        for p in sorted(person_dir.iterdir())
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES and not p.name.startswith(".")
    ]
    return paths


def _parse_int_csv(raw: str, default: Sequence[int]) -> list[int]:
    text = (raw or "").strip()
    if not text:
        return list(default)
    values: list[int] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        values.append(int(token))
    return values if values else list(default)


def _parse_float_csv(raw: str, default: Sequence[float]) -> list[float]:
    text = (raw or "").strip()
    if not text:
        return list(default)
    values: list[float] = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        values.append(float(token))
    return values if values else list(default)


def _center_crop_resize(image: np.ndarray, crop_scale: float) -> np.ndarray | None:
    if crop_scale <= 0.0 or crop_scale >= 1.0:
        return None
    h, w = image.shape[:2]
    crop_h = max(1, int(h * crop_scale))
    crop_w = max(1, int(w * crop_scale))
    y1 = max(0, (h - crop_h) // 2)
    x1 = max(0, (w - crop_w) // 2)
    crop = image[y1 : y1 + crop_h, x1 : x1 + crop_w]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def _build_safe_augmentations(
    frame: np.ndarray,
    brightness_deltas: Sequence[int],
    crop_scales: Sequence[float],
) -> list[tuple[str, np.ndarray]]:
    variants: list[tuple[str, np.ndarray]] = [("orig", frame)]
    variants.append(("flip", cv2.flip(frame, 1)))

    for delta in brightness_deltas:
        delta_i = int(delta)
        if delta_i == 0:
            continue
        adjusted = cv2.convertScaleAbs(frame, alpha=1.0, beta=float(delta_i))
        variants.append((f"brightness_{delta_i:+d}", adjusted))

    for scale in crop_scales:
        if not (0.0 < float(scale) < 1.0):
            continue
        crop = _center_crop_resize(frame, float(scale))
        if crop is not None:
            variants.append((f"center_crop_{scale:.2f}", crop))

    return variants


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build ArcFace embedding gallery from image folders.")
    parser.add_argument("--images-dir", required=True, help="Root directory with one subfolder per person.")
    parser.add_argument("--gallery-out", required=True, help="Output .npz gallery path.")
    parser.add_argument("--det-width", type=int, default=DEFAULT_DET_WIDTH)
    parser.add_argument("--det-height", type=int, default=DEFAULT_DET_HEIGHT)
    parser.add_argument("--threshold", type=float, default=DEFAULT_UNKNOWN_THRESHOLD)
    parser.add_argument(
        "--augment-brightness-deltas",
        default=",".join(str(v) for v in _DEFAULT_BRIGHTNESS_DELTAS),
        help="Comma-separated brightness beta offsets, used for one-image augmentation (e.g. -20,20).",
    )
    parser.add_argument(
        "--augment-crop-scales",
        default=",".join(f"{v:.2f}" for v in _DEFAULT_CROP_SCALES),
        help="Comma-separated center-crop scales in (0,1), used for one-image augmentation (e.g. 0.92).",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON output.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    started = time.time()
    images_dir = Path(args.images_dir).expanduser().resolve()
    gallery_path = Path(args.gallery_out).expanduser().resolve()

    result = {
        "status": "error",
        "error_code": "unknown",
        "images_dir": str(images_dir),
        "gallery_path": str(gallery_path),
        "metadata_path": str(gallery_path.with_suffix(".json")),
        "people_enrolled": 0,
        "people_skipped": 0,
        "latency_ms": 0,
        "details": {},
    }
    try:
        brightness_deltas = _parse_int_csv(args.augment_brightness_deltas, _DEFAULT_BRIGHTNESS_DELTAS)
        crop_scales = _parse_float_csv(args.augment_crop_scales, _DEFAULT_CROP_SCALES)
    except ValueError as exc:
        result["error_code"] = "invalid_augmentation_config"
        result["details"] = {"message": str(exc)}
        result["latency_ms"] = int((time.time() - started) * 1000)
        _print(result, args.json)
        return 2

    if not images_dir.is_dir():
        result["error_code"] = "images_dir_not_found"
        result["latency_ms"] = int((time.time() - started) * 1000)
        _print(result, args.json)
        return 2

    person_dirs = [p for p in sorted(images_dir.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    if not person_dirs:
        result["error_code"] = "no_person_folders"
        result["latency_ms"] = int((time.time() - started) * 1000)
        _print(result, args.json)
        return 2

    try:
        embedder = FaceEmbedder(det_size=(int(args.det_width), int(args.det_height)))
    except GpuProviderUnavailableError as exc:
        result["error_code"] = "gpu_provider_unavailable"
        result["details"] = {
            "message": str(exc),
            "provider_diagnostics": exc.diagnostics,
        }
        result["latency_ms"] = int((time.time() - started) * 1000)
        _print(result, args.json)
        return 3

    person_ids: list[str] = []
    centroids: list[np.ndarray] = []
    sample_counts: list[int] = []
    skipped: dict[str, dict] = {}
    enrolled: dict[str, dict] = {}

    for person_dir in person_dirs:
        person_id = person_dir.name.strip()
        if not person_id:
            continue

        embeddings: list[np.ndarray] = []
        read_images = 0
        rejected_images = 0
        augmentations_attempted = 0
        augmentations_used = 0

        source_images = _collect_images(person_dir)
        if len(source_images) != 1:
            skipped[person_id] = {
                "reason": "expected_exactly_one_image",
                "image_count": len(source_images),
                "read_images": len(source_images),
                "rejected_images": len(source_images),
                "augmentations_attempted": 0,
                "augmentations_used": 0,
            }
            continue

        for image_path in source_images:
            read_images += 1
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                rejected_images += 1
                continue

            variants = _build_safe_augmentations(
                frame=frame,
                brightness_deltas=brightness_deltas,
                crop_scales=crop_scales,
            )
            found_any = False
            for variant_name, variant_frame in variants:
                is_augmented = variant_name != "orig"
                if is_augmented:
                    augmentations_attempted += 1

                extracted = embedder.extract_best(variant_frame)
                if extracted is None:
                    continue

                found_any = True
                if is_augmented:
                    augmentations_used += 1
                embeddings.append(extracted.embedding)

            if not found_any:
                rejected_images += 1

        if not embeddings:
            skipped[person_id] = {
                "reason": "no_face_embeddings",
                "read_images": read_images,
                "rejected_images": rejected_images,
                "augmentations_attempted": augmentations_attempted,
                "augmentations_used": augmentations_used,
            }
            continue

        stacked = np.vstack(embeddings)
        centroid = normalize(np.mean(stacked, axis=0).astype(np.float32))

        person_ids.append(person_id)
        centroids.append(centroid)
        sample_counts.append(int(stacked.shape[0]))
        enrolled[person_id] = {
            "used_images": int(stacked.shape[0]),
            "read_images": read_images,
            "rejected_images": rejected_images,
            "augmentations_attempted": augmentations_attempted,
            "augmentations_used": augmentations_used,
        }

    if not person_ids:
        result["error_code"] = "no_embeddings_extracted"
        result["details"] = {
            "skipped": skipped,
            "provider_diagnostics": embedder.diagnostics,
        }
        result["latency_ms"] = int((time.time() - started) * 1000)
        _print(result, args.json)
        return 4

    gallery = FaceGallery(
        person_ids=person_ids,
        centroids=np.vstack(centroids).astype(np.float32),
        sample_counts=np.asarray(sample_counts, dtype=np.int32),
    )

    metadata = {
        "model": "insightface:buffalo_l_arcface",
        "threshold_default": float(args.threshold),
        "one_image_augmentation": {
            "brightness_deltas": [int(v) for v in brightness_deltas],
            "crop_scales": [float(v) for v in crop_scales if 0.0 < float(v) < 1.0],
        },
        "provider_diagnostics": embedder.diagnostics,
        "enrolled": enrolled,
        "skipped": skipped,
    }
    saved_gallery, saved_meta = save_gallery(gallery_path, gallery, metadata)

    result = {
        "status": "ok",
        "error_code": None,
        "images_dir": str(images_dir),
        "gallery_path": str(saved_gallery),
        "metadata_path": str(saved_meta),
        "people_enrolled": len(person_ids),
        "people_skipped": len(skipped),
        "latency_ms": int((time.time() - started) * 1000),
        "details": {
            "enrolled": enrolled,
            "skipped": skipped,
            "provider_diagnostics": embedder.diagnostics,
        },
    }
    _print(result, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
