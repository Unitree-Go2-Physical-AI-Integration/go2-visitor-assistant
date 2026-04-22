from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

from ..config import load_identify_env_defaults
from .embedder import FaceEmbedder, GpuProviderUnavailableError
from .gallery import FaceGallery, load_gallery
from .matcher import match_embedding
from .realsense_source import RealsenseColorSource, RealsenseFrameError, RealsenseImportError, RealsenseStreamConfig
from .unitree_front_source import UnitreeFrontCameraConfig, UnitreeFrontCameraError, UnitreeFrontCameraSource


def _base_output(threshold: float) -> dict[str, Any]:
    return {
        "status": "error",
        "person_id": None,
        "confidence": 0.0,
        "best_score": 0.0,
        "threshold": float(threshold),
        "frames_processed": 0,
        "frames_with_face": 0,
        "vote_counts": {},
        "latency_ms": 0,
        "error_code": "unknown",
    }


def _print(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=True))
        return
    print(json.dumps(payload, indent=2, ensure_ascii=True))


def _choose_winner(votes: dict[str, int], mean_scores: dict[str, float]) -> tuple[str, float]:
    ranked = sorted(
        votes.keys(),
        key=lambda pid: (-int(votes[pid]), -float(mean_scores.get(pid, 0.0)), pid),
    )
    winner = ranked[0]
    return winner, float(mean_scores.get(winner, 0.0))


def _attach_frame_debug_details(
    out: dict[str, Any],
    save_burst_dir: Path | None,
    saved_frames: list[str],
    save_errors: list[str],
) -> None:
    if save_burst_dir is None:
        return

    frame_debug: dict[str, Any] = {
        "save_burst_dir": str(save_burst_dir),
        "saved_frames": list(saved_frames),
    }
    if save_errors:
        frame_debug["save_errors"] = list(save_errors)

    details = out.get("details")
    if isinstance(details, dict):
        details["frame_debug"] = frame_debug
        out["details"] = details
        return
    out["details"] = {"frame_debug": frame_debug}


def _emit_summary(out: dict[str, Any]) -> None:
    status = str(out.get("status", "error"))
    person_id = out.get("person_id")
    best_score = float(out.get("best_score", 0.0) or 0.0)
    threshold = float(out.get("threshold", 0.0) or 0.0)
    error_code = out.get("error_code")

    if status == "ok" and person_id:
        line = (
            f"=== IDENTIFY RESULT: OK | person={person_id} | "
            f"score={best_score:.3f} >= threshold={threshold:.3f} ==="
        )
    elif status == "unknown":
        line = (
            f"=== IDENTIFY RESULT: UNKNOWN | "
            f"best_score={best_score:.3f} < threshold={threshold:.3f} ==="
        )
    elif status == "no_face":
        line = "=== IDENTIFY RESULT: NO_FACE ==="
    else:
        line = f"=== IDENTIFY RESULT: ERROR | error_code={error_code} ==="

    print(line, file=sys.stderr, flush=True)


def _result_exit_code(result: dict[str, Any]) -> int:
    if result["status"] in {"ok", "unknown", "no_face"}:
        return 0

    error_code = str(result.get("error_code") or "")
    if error_code == "gallery_load_failed":
        return 2
    if error_code == "gpu_provider_unavailable":
        return 3
    if error_code in {"realsense_import_failed", "camera_stream_error"}:
        return 4
    if error_code == "camera_frame_unavailable":
        return 5
    return 1


def identify_once(
    gallery_path: Path,
    threshold: float,
    burst_frames: int,
    capture_source: str,
    color_width: int,
    color_height: int,
    color_fps: int,
    det_width: int,
    det_height: int,
    frame_timeout_ms: int,
    warmup_frames: int,
    unitree_network_interface: str,
    unitree_video_timeout_s: float,
    unitree_sport_timeout_s: float,
    unitree_sit_settle_s: float,
    unitree_rise_settle_s: float,
    save_burst_dir: Path | None = None,
    preloaded_gallery: FaceGallery | None = None,
    preloaded_embedder: FaceEmbedder | None = None,
    preloaded_unitree_front_source: UnitreeFrontCameraSource | None = None,
) -> dict[str, Any]:
    started = time.time()
    out = _base_output(threshold=threshold)
    saved_frames: list[str] = []
    save_errors: list[str] = []

    if save_burst_dir is not None:
        try:
            save_burst_dir = save_burst_dir.expanduser().resolve()
            save_burst_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            out["error_code"] = "save_burst_dir_create_failed"
            out["latency_ms"] = int((time.time() - started) * 1000)
            out["details"] = {
                "message": str(exc),
                "save_burst_dir": str(save_burst_dir),
            }
            return out

    try:
        gallery = preloaded_gallery if preloaded_gallery is not None else load_gallery(gallery_path.expanduser().resolve())
    except Exception as exc:
        out["error_code"] = "gallery_load_failed"
        out["latency_ms"] = int((time.time() - started) * 1000)
        out["details"] = {"message": str(exc), "gallery": str(gallery_path)}
        return out

    embedder = preloaded_embedder
    if embedder is None:
        try:
            embedder = FaceEmbedder(det_size=(int(det_width), int(det_height)))
        except GpuProviderUnavailableError as exc:
            out["error_code"] = "gpu_provider_unavailable"
            out["latency_ms"] = int((time.time() - started) * 1000)
            out["details"] = {
                "message": str(exc),
                "provider_diagnostics": exc.diagnostics,
            }
            return out

    frame_errors: list[str] = []
    votes: dict[str, int] = defaultdict(int)
    score_sums: dict[str, float] = defaultdict(float)
    score_counts: dict[str, int] = defaultdict(int)
    processed = 0
    frames_with_face = 0

    def process_frame(frame_idx: int, frame: Any) -> None:
        nonlocal processed, frames_with_face

        processed += 1
        if save_burst_dir is not None:
            frame_path = save_burst_dir / f"frame_{frame_idx + 1:02d}.jpg"
            if cv2.imwrite(str(frame_path), frame):
                saved_frames.append(str(frame_path))
            else:
                save_errors.append(f"failed_to_write:{frame_path}")

        extracted = embedder.extract_best(frame)
        if extracted is None:
            return

        frames_with_face += 1
        candidate = match_embedding(extracted.embedding, gallery)
        votes[candidate.person_id] += 1
        score_sums[candidate.person_id] += float(candidate.score)
        score_counts[candidate.person_id] += 1

    normalized_capture_source = str(capture_source or "realsense").strip().lower()

    if normalized_capture_source == "unitree_front":
        try:
            source = preloaded_unitree_front_source
            if source is None:
                source = UnitreeFrontCameraSource(
                    UnitreeFrontCameraConfig(
                        network_interface=unitree_network_interface,
                        video_timeout_s=float(unitree_video_timeout_s),
                        sport_timeout_s=float(unitree_sport_timeout_s),
                        sit_settle_s=float(unitree_sit_settle_s),
                        rise_settle_s=float(unitree_rise_settle_s),
                    )
                )
            frames = source.capture_burst(frames=max(1, int(burst_frames)))
            for frame_idx, frame in enumerate(frames):
                process_frame(frame_idx, frame)
        except UnitreeFrontCameraError as exc:
            out["error_code"] = "unitree_front_camera_error"
            out["details"] = {"message": str(exc)}
            _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
            out["latency_ms"] = int((time.time() - started) * 1000)
            return out
        except Exception as exc:
            out["error_code"] = "unitree_front_camera_error"
            out["details"] = {"message": str(exc)}
            _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
            out["latency_ms"] = int((time.time() - started) * 1000)
            return out
    else:
        stream_cfg = RealsenseStreamConfig(
            width=max(1, int(color_width)),
            height=max(1, int(color_height)),
            fps=max(1, int(color_fps)),
        )

        try:
            with RealsenseColorSource(stream_cfg) as camera:
                camera.warmup(frames=max(0, int(warmup_frames)))

                for frame_idx in range(max(1, int(burst_frames))):
                    try:
                        frame = camera.capture(timeout_ms=max(100, int(frame_timeout_ms)))
                    except RealsenseFrameError as exc:
                        frame_errors.append(str(exc))
                        continue

                    process_frame(frame_idx, frame)

        except RealsenseImportError as exc:
            out["error_code"] = "realsense_import_failed"
            out["details"] = {"message": str(exc)}
            _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
            out["latency_ms"] = int((time.time() - started) * 1000)
            return out
        except Exception as exc:
            out["error_code"] = "camera_stream_error"
            out["details"] = {"message": str(exc)}
            _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
            out["latency_ms"] = int((time.time() - started) * 1000)
            return out

    out["frames_processed"] = processed
    out["frames_with_face"] = frames_with_face
    out["vote_counts"] = {k: int(v) for k, v in sorted(votes.items())}

    if sum(votes.values()) == 0:
        if frame_errors and len(frame_errors) == max(1, int(burst_frames)):
            out["status"] = "error"
            out["error_code"] = "camera_frame_unavailable"
            out["details"] = {
                "frame_errors": frame_errors,
                "provider_diagnostics": getattr(embedder, "diagnostics", {}),
            }
            _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
            out["latency_ms"] = int((time.time() - started) * 1000)
            return out

        out["status"] = "no_face"
        out["error_code"] = None
        _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
        out["latency_ms"] = int((time.time() - started) * 1000)
        return out

    mean_scores = {
        pid: float(score_sums[pid] / max(1, score_counts[pid]))
        for pid in votes.keys()
    }
    winner, winner_score = _choose_winner(votes, mean_scores)

    out["best_score"] = float(winner_score)
    out["confidence"] = float(min(1.0, max(0.0, winner_score)))

    if winner_score < threshold:
        out["status"] = "unknown"
        out["person_id"] = None
        out["error_code"] = None
    else:
        out["status"] = "ok"
        out["person_id"] = winner
        out["error_code"] = None

    _attach_frame_debug_details(out, save_burst_dir, saved_frames, save_errors)
    out["latency_ms"] = int((time.time() - started) * 1000)
    return out


def build_parser() -> argparse.ArgumentParser:
    defaults = load_identify_env_defaults()
    parser = argparse.ArgumentParser(description="Identify a person from RealSense camera using ArcFace embeddings.")
    parser.add_argument("--gallery", required=True, help="Path to gallery .npz file.")
    parser.add_argument("--burst-frames", type=int, default=defaults.burst_frames)
    parser.add_argument("--capture-source", choices=("realsense", "unitree_front"), default=defaults.capture_source)
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--color-width", type=int, default=defaults.camera.width)
    parser.add_argument("--color-height", type=int, default=defaults.camera.height)
    parser.add_argument("--color-fps", type=int, default=defaults.camera.fps)
    parser.add_argument("--det-width", type=int, default=defaults.detector.det_width)
    parser.add_argument("--det-height", type=int, default=defaults.detector.det_height)
    parser.add_argument("--frame-timeout-ms", type=int, default=1500)
    parser.add_argument("--warmup-frames", type=int, default=3)
    parser.add_argument("--unitree-network-interface", default=defaults.unitree_front.network_interface)
    parser.add_argument("--unitree-video-timeout-s", type=float, default=defaults.unitree_front.video_timeout_s)
    parser.add_argument("--unitree-sport-timeout-s", type=float, default=defaults.unitree_front.sport_timeout_s)
    parser.add_argument("--unitree-sit-settle-s", type=float, default=defaults.unitree_front.sit_settle_s)
    parser.add_argument("--unitree-rise-settle-s", type=float, default=defaults.unitree_front.rise_settle_s)
    parser.add_argument(
        "--save-burst-dir",
        default="",
        help="Optional directory to save each captured burst frame as JPEG for debugging.",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON output.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    save_burst_dir = Path(args.save_burst_dir).expanduser() if str(args.save_burst_dir).strip() else None
    result = identify_once(
        gallery_path=Path(args.gallery).expanduser().resolve(),
        threshold=float(args.threshold),
        burst_frames=int(args.burst_frames),
        capture_source=str(args.capture_source),
        color_width=int(args.color_width),
        color_height=int(args.color_height),
        color_fps=int(args.color_fps),
        det_width=int(args.det_width),
        det_height=int(args.det_height),
        frame_timeout_ms=int(args.frame_timeout_ms),
        warmup_frames=int(args.warmup_frames),
        unitree_network_interface=str(args.unitree_network_interface),
        unitree_video_timeout_s=float(args.unitree_video_timeout_s),
        unitree_sport_timeout_s=float(args.unitree_sport_timeout_s),
        unitree_sit_settle_s=float(args.unitree_sit_settle_s),
        unitree_rise_settle_s=float(args.unitree_rise_settle_s),
        save_burst_dir=save_burst_dir,
    )
    _emit_summary(result)
    _print(result, args.json)
    return _result_exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
