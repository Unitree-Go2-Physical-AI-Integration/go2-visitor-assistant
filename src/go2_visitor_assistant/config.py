from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_UNKNOWN_THRESHOLD = 0.42
DEFAULT_BURST_FRAMES = 5
DEFAULT_COLOR_WIDTH = 640
DEFAULT_COLOR_HEIGHT = 480
DEFAULT_COLOR_FPS = 15
DEFAULT_DET_WIDTH = 640
DEFAULT_DET_HEIGHT = 640
DEFAULT_FACE_CAPTURE_SOURCE = "realsense"
DEFAULT_UNITREE_NETWORK_INTERFACE = "eth0"
DEFAULT_FOLLOW_SAVE_DIR = "debug/follow_verification"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CameraConfig:
    width: int = DEFAULT_COLOR_WIDTH
    height: int = DEFAULT_COLOR_HEIGHT
    fps: int = DEFAULT_COLOR_FPS


@dataclass(frozen=True)
class DetectorConfig:
    det_width: int = DEFAULT_DET_WIDTH
    det_height: int = DEFAULT_DET_HEIGHT


@dataclass(frozen=True)
class UnitreeFrontCameraSettings:
    network_interface: str = DEFAULT_UNITREE_NETWORK_INTERFACE
    video_timeout_s: float = 3.0
    sport_timeout_s: float = 10.0
    sit_settle_s: float = 3.0
    rise_settle_s: float = 3.0


@dataclass(frozen=True)
class IdentifyConfig:
    capture_source: str = DEFAULT_FACE_CAPTURE_SOURCE
    threshold: float = DEFAULT_UNKNOWN_THRESHOLD
    burst_frames: int = DEFAULT_BURST_FRAMES
    camera: CameraConfig = CameraConfig()
    detector: DetectorConfig = DetectorConfig()
    unitree_front: UnitreeFrontCameraSettings = UnitreeFrontCameraSettings()


@dataclass(frozen=True)
class FollowVisionConfig:
    enabled: bool = True
    model_path: str = "yolov8n.pt"
    confidence: float = 0.35
    check_interval_s: float = 1.0
    missing_timeout_s: float = 5.0
    warning_interval_s: float = 5.0
    save_dir: Path = Path(DEFAULT_FOLLOW_SAVE_DIR)
    save_last_images: int = 5
    camera: CameraConfig = CameraConfig()


@dataclass(frozen=True)
class AssistantSettings:
    openai_api_key: str
    openai_model: str
    rosbridge_host: str
    rosbridge_port: int
    nav_status_topic: str
    recognition_transport: str
    recognition_ws_host: str
    recognition_ws_port: int
    recognition_ws_timeout_s: float
    gallery_path: Path
    gallery_metadata_path: Path
    visitor_registry_path: Path
    nav_destinations_path: Path
    debug_save_burst_dir: Path | None
    arrival_confirm_timeout_s: float
    fallback_input_timeout_s: float
    post_arrival_timeout_s: float
    navigation_timeout_s: float
    identify: IdentifyConfig
    follow_vision: FollowVisionConfig


def _get_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip()


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return bool(default)
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return bool(default)


def _normalize_transport(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized in {"remote", "local"}:
        return normalized
    return "remote"


def _normalize_face_capture_source(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized in {"realsense", "unitree_front"}:
        return normalized
    return DEFAULT_FACE_CAPTURE_SOURCE


def load_identify_env_defaults() -> IdentifyConfig:
    return IdentifyConfig(
        capture_source=_normalize_face_capture_source(_get_str("FACE_CAPTURE_SOURCE", DEFAULT_FACE_CAPTURE_SOURCE)),
        threshold=_get_float("FACE_UNKNOWN_THRESHOLD", DEFAULT_UNKNOWN_THRESHOLD),
        burst_frames=max(1, _get_int("FACE_BURST_FRAMES", DEFAULT_BURST_FRAMES)),
        camera=CameraConfig(
            width=max(1, _get_int("REALSENSE_COLOR_WIDTH", DEFAULT_COLOR_WIDTH)),
            height=max(1, _get_int("REALSENSE_COLOR_HEIGHT", DEFAULT_COLOR_HEIGHT)),
            fps=max(1, _get_int("REALSENSE_COLOR_FPS", DEFAULT_COLOR_FPS)),
        ),
        detector=DetectorConfig(
            det_width=max(1, _get_int("FACE_DET_WIDTH", DEFAULT_DET_WIDTH)),
            det_height=max(1, _get_int("FACE_DET_HEIGHT", DEFAULT_DET_HEIGHT)),
        ),
        unitree_front=UnitreeFrontCameraSettings(
            network_interface=_get_str("UNITREE_NETWORK_INTERFACE", DEFAULT_UNITREE_NETWORK_INTERFACE),
            video_timeout_s=max(0.1, _get_float("UNITREE_FRONT_CAMERA_VIDEO_TIMEOUT_S", 3.0)),
            sport_timeout_s=max(0.1, _get_float("UNITREE_FRONT_CAMERA_SPORT_TIMEOUT_S", 10.0)),
            sit_settle_s=max(0.0, _get_float("UNITREE_SIT_SETTLE_S", 3.0)),
            rise_settle_s=max(0.0, _get_float("UNITREE_RISE_SETTLE_S", 3.0)),
        ),
    )


def load_settings() -> AssistantSettings:
    root = project_root()
    identify = load_identify_env_defaults()
    gallery_path = Path(
        _get_str(
            "FACE_GALLERY_PATH",
            str(root / "data" / "gallery" / "gallery_arcface.npz"),
        )
    ).expanduser()
    gallery_metadata_path = Path(
        _get_str(
            "FACE_GALLERY_METADATA_PATH",
            str(gallery_path.with_suffix(".json")),
        )
    ).expanduser()
    registry_path = Path(
        _get_str(
            "VISITOR_REGISTRY_PATH",
            str(root / "config" / "visitor_registry.yaml"),
        )
    ).expanduser()
    nav_path = Path(
        _get_str(
            "NAV_DESTINATIONS_PATH",
            str(root / "config" / "nav_destinations.yaml"),
        )
    ).expanduser()
    debug_dir_raw = _get_str("DEBUG_SAVE_BURST_DIR", "")
    debug_dir = Path(debug_dir_raw).expanduser() if debug_dir_raw else None
    follow_save_dir = Path(
        _get_str(
            "FOLLOW_SAVE_DIR",
            str(root / DEFAULT_FOLLOW_SAVE_DIR),
        )
    ).expanduser()
    follow_vision = FollowVisionConfig(
        enabled=_get_bool("FOLLOW_VERIFY_ENABLED", True),
        model_path=_get_str("FOLLOW_PERSON_MODEL_PATH", "yolov8n.pt"),
        confidence=max(0.01, min(0.99, _get_float("FOLLOW_PERSON_CONFIDENCE", 0.35))),
        check_interval_s=max(0.1, _get_float("FOLLOW_CHECK_INTERVAL_S", 1.0)),
        missing_timeout_s=max(0.1, _get_float("FOLLOW_MISSING_TIMEOUT_S", 5.0)),
        warning_interval_s=max(0.1, _get_float("FOLLOW_WARNING_INTERVAL_S", 5.0)),
        save_dir=follow_save_dir,
        save_last_images=max(0, _get_int("FOLLOW_SAVE_LAST_IMAGES", 5)),
        camera=CameraConfig(
            width=max(1, _get_int("FOLLOW_REALSENSE_COLOR_WIDTH", DEFAULT_COLOR_WIDTH)),
            height=max(1, _get_int("FOLLOW_REALSENSE_COLOR_HEIGHT", DEFAULT_COLOR_HEIGHT)),
            fps=max(1, _get_int("FOLLOW_REALSENSE_COLOR_FPS", DEFAULT_COLOR_FPS)),
        ),
    )

    return AssistantSettings(
        openai_api_key=_get_str("OPENAI_API_KEY"),
        openai_model=_get_str("OPENAI_MODEL", "gpt-4o-mini"),
        rosbridge_host=_get_str("ROSBRIDGE_HOST", "127.0.0.1"),
        rosbridge_port=max(1, _get_int("ROSBRIDGE_PORT", 9090)),
        nav_status_topic=_get_str("NAV_STATUS_TOPIC", "/navigate_to_pose/_action/status"),
        recognition_transport=_normalize_transport(_get_str("RECOGNITION_TRANSPORT", "remote")),
        recognition_ws_host=_get_str("RECOGNITION_WS_HOST", "127.0.0.1"),
        recognition_ws_port=max(1, _get_int("RECOGNITION_WS_PORT", 8765)),
        recognition_ws_timeout_s=max(1.0, _get_float("RECOGNITION_WS_TIMEOUT_S", 30.0)),
        gallery_path=gallery_path,
        gallery_metadata_path=gallery_metadata_path,
        visitor_registry_path=registry_path,
        nav_destinations_path=nav_path,
        debug_save_burst_dir=debug_dir,
        arrival_confirm_timeout_s=max(1.0, _get_float("ARRIVAL_CONFIRM_TIMEOUT_S", 20.0)),
        fallback_input_timeout_s=max(1.0, _get_float("FALLBACK_INPUT_TIMEOUT_S", 30.0)),
        post_arrival_timeout_s=max(1.0, _get_float("POST_ARRIVAL_TIMEOUT_S", 15.0)),
        navigation_timeout_s=max(5.0, _get_float("NAVIGATION_TIMEOUT_S", 180.0)),
        identify=identify,
        follow_vision=follow_vision,
    )
