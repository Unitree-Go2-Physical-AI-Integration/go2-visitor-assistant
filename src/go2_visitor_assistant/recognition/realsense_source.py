from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np


class RealsenseImportError(RuntimeError):
    pass


class RealsenseFrameError(RuntimeError):
    pass


@dataclass(frozen=True)
class RealsenseStreamConfig:
    width: int
    height: int
    fps: int


def _import_pyrealsense2() -> Any:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    search_paths = (
        f"/usr/local/lib/python{version}/pyrealsense2",
        f"/usr/local/lib/python{version}/dist-packages",
        f"/usr/local/lib/python{version}/site-packages",
        "/usr/local/lib/python3.8/pyrealsense2",
        "/usr/local/lib/python3.8/dist-packages",
        "/usr/local/lib/python3.8/site-packages",
        "/usr/lib/python3/dist-packages",
    )
    for path in search_paths:
        if path not in sys.path:
            sys.path.append(path)

    try:
        import pyrealsense2 as rs  # type: ignore
    except ModuleNotFoundError as exc:
        raise RealsenseImportError(f"pyrealsense2_not_found:{exc}") from exc

    return rs


class RealsenseColorSource:
    def __init__(self, config: RealsenseStreamConfig):
        self._cfg = config
        self._rs = _import_pyrealsense2()
        self._pipeline = self._rs.pipeline()
        rs_config = self._rs.config()
        rs_config.enable_stream(
            self._rs.stream.color,
            self._cfg.width,
            self._cfg.height,
            self._rs.format.bgr8,
            self._cfg.fps,
        )
        self._profile = self._pipeline.start(rs_config)
        self._configure_color_sensor()

    def _set_option_if_supported(self, sensor: Any, option: Any, value: float) -> None:
        try:
            if option is None:
                return
            if not sensor.supports(option):
                return
            rng = sensor.get_option_range(option)
            clamped = float(value)
            if rng is not None:
                clamped = max(float(rng.min), min(float(rng.max), clamped))
            sensor.set_option(option, clamped)
        except Exception:
            # Best-effort only; unsupported options vary by firmware/camera.
            pass

    def _find_color_sensor(self) -> Any | None:
        try:
            device = self._profile.get_device()
            sensors = list(device.query_sensors())
        except Exception:
            return None

        for sensor in sensors:
            try:
                if sensor.supports(self._rs.camera_info.name):
                    name = str(sensor.get_info(self._rs.camera_info.name)).strip().lower()
                    if "rgb" in name or "color" in name:
                        return sensor
            except Exception:
                continue

        for sensor in sensors:
            try:
                if sensor.supports(self._rs.option.enable_auto_exposure):
                    return sensor
            except Exception:
                continue
        return None

    def _option(self, name: str) -> Any | None:
        try:
            return getattr(self._rs.option, name)
        except Exception:
            return None

    def _configure_color_sensor(self) -> None:
        sensor = self._find_color_sensor()
        if sensor is None:
            return

        # Keep auto modes enabled, but bound them to avoid blown-out highlights.
        self._set_option_if_supported(sensor, self._option("enable_auto_exposure"), 1.0)
        self._set_option_if_supported(sensor, self._option("enable_auto_white_balance"), 1.0)
        self._set_option_if_supported(sensor, self._option("auto_exposure_priority"), 0.0)
        self._set_option_if_supported(sensor, self._option("backlight_compensation"), 0.0)
        self._set_option_if_supported(sensor, self._option("low_light_compensation"), 0.0)

        # Anti-flicker for office lighting in 50 Hz regions.
        self._set_option_if_supported(sensor, self._option("power_line_frequency"), 1.0)

        # Conservative caps keep AE from drifting into extreme overexposure.
        self._set_option_if_supported(sensor, self._option("auto_exposure_limit_toggle"), 1.0)
        self._set_option_if_supported(sensor, self._option("auto_exposure_limit"), 4000.0)
        self._set_option_if_supported(sensor, self._option("auto_gain_limit_toggle"), 1.0)
        self._set_option_if_supported(sensor, self._option("auto_gain_limit"), 32.0)

    def close(self) -> None:
        try:
            self._pipeline.stop()
        except Exception:
            pass

    def warmup(self, frames: int = 3) -> None:
        attempts = max(3, int(frames))
        success = 0
        last_error: str | None = None
        for _ in range(attempts):
            try:
                self.capture(timeout_ms=2200)
                success += 1
            except RealsenseFrameError as exc:
                last_error = str(exc)
                continue
        if success == 0 and last_error is not None:
            raise RealsenseFrameError(last_error)

    def capture(self, timeout_ms: int = 1500) -> np.ndarray:
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=max(100, int(timeout_ms)))
            color = frames.get_color_frame()
            if not color:
                raise RealsenseFrameError("missing_color_frame")
            frame = np.asanyarray(color.get_data())
            if frame is None or frame.size == 0:
                raise RealsenseFrameError("empty_color_frame")
            return frame
        except RealsenseFrameError:
            raise
        except Exception as exc:
            raise RealsenseFrameError(str(exc)) from exc

    def __enter__(self) -> "RealsenseColorSource":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
