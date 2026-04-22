from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


class UnitreeFrontCameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class UnitreeFrontCameraConfig:
    network_interface: str
    video_timeout_s: float = 3.0
    sport_timeout_s: float = 10.0
    sit_settle_s: float = 3.0
    rise_settle_s: float = 3.0


class UnitreeFrontCameraSource:
    def __init__(self, config: UnitreeFrontCameraConfig):
        self._cfg = config
        self._lock = threading.Lock()

        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize
            from unitree_sdk2py.go2.sport.sport_client import SportClient
            from unitree_sdk2py.go2.video.video_client import VideoClient
        except ModuleNotFoundError as exc:
            raise UnitreeFrontCameraError(f"unitree_sdk2py_not_found:{exc}") from exc

        network_interface = str(self._cfg.network_interface).strip()
        if not network_interface:
            raise UnitreeFrontCameraError("unitree_network_interface_required")

        ChannelFactoryInitialize(0, network_interface)

        self._sport_client: Any = SportClient()
        self._sport_client.SetTimeout(float(self._cfg.sport_timeout_s))
        self._sport_client.Init()

        self._video_client: Any = VideoClient()
        self._video_client.SetTimeout(float(self._cfg.video_timeout_s))
        self._video_client.Init()

    def sit(self) -> None:
        code = self._sport_client.Sit()
        if code != 0:
            raise UnitreeFrontCameraError(f"unitree_sit_failed:{code}")
        time.sleep(max(0.0, float(self._cfg.sit_settle_s)))

    def rise(self) -> None:
        code = self._sport_client.RiseSit()
        if code != 0:
            raise UnitreeFrontCameraError(f"unitree_rise_failed:{code}")
        time.sleep(max(0.0, float(self._cfg.rise_settle_s)))

    def capture(self) -> np.ndarray:
        code, data = self._video_client.GetImageSample()
        if code != 0 or not data:
            raise UnitreeFrontCameraError(f"unitree_front_capture_failed:{code}")

        raw = np.frombuffer(bytes(data), dtype=np.uint8)
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise UnitreeFrontCameraError("unitree_front_decode_failed")
        return frame

    def capture_burst(self, frames: int, delay_s: float = 0.0) -> list[np.ndarray]:
        with self._lock:
            captured: list[np.ndarray] = []
            self.sit()
            try:
                for idx in range(max(1, int(frames))):
                    if idx > 0 and delay_s > 0:
                        time.sleep(float(delay_s))
                    captured.append(self.capture())
                return captured
            finally:
                self.rise()
