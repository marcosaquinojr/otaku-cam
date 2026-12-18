"""Core geometry and per-frame tracking dataclasses for OtakuCam."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class HandInfo:
    """Normalized and pixel-space geometry for a single detected hand (21 landmarks)."""

    norm_points: np.ndarray        # shape (21, 3), normalized [0..1]
    pixel_points: np.ndarray       # shape (21, 2), float32 pixel coords
    palm_center: np.ndarray        # shape (2,), pixel coords
    palm_center_norm: np.ndarray   # shape (2,), normalized coords
    wrist: np.ndarray              # shape (2,), pixel coords
    palm_scale: float              # characteristic palm size in pixels
    palm_scale_norm: float         # characteristic palm size in normalized coords
    fingers: tuple[bool, bool, bool, bool, bool]  # (thumb, index, middle, ring, pinky)
    handedness: str = "Unknown"

    @property
    def thumb_extended(self) -> bool:
        return self.fingers[0]

    @property
    def index_extended(self) -> bool:
        return self.fingers[1]

    @property
    def middle_extended(self) -> bool:
        return self.fingers[2]

    @property
    def ring_extended(self) -> bool:
        return self.fingers[3]

    @property
    def pinky_extended(self) -> bool:
        return self.fingers[4]

    @property
    def four_finger_count(self) -> int:
        """Count of extended non-thumb fingers (index, middle, ring, pinky)."""
        return int(sum(self.fingers[1:]))

    @property
    def extended_count(self) -> int:
        return int(sum(self.fingers))


@dataclass(frozen=True)
class FaceInfo:
    """Pixel-space and normalized facial anchors from MediaPipe FaceLandmarker (478 pts)."""

    bbox_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    bbox_px: tuple[int, int, int, int]            # (x1, y1, x2, y2)
    center: np.ndarray                            # shape (2,), pixel coords
    forehead: np.ndarray                          # shape (2,), pixel coords
    nose_bridge: np.ndarray                       # shape (2,), pixel coords
    left_eye: np.ndarray                          # shape (2,), pixel coords (image-left)
    right_eye: np.ndarray                         # shape (2,), pixel coords (image-right)
    chin: np.ndarray                              # shape (2,), pixel coords
    eye_angle_rad: float                          # tilt angle between left_eye and right_eye
    width_px: float
    height_px: float


@dataclass
class FrameContext:
    """Everything an effect needs to inspect gestures and render onto the webcam frame."""

    raw_frame: np.ndarray
    now: float
    dt: float
    hands: list[HandInfo] = field(default_factory=list)
    face: FaceInfo | None = None
    background: np.ndarray | None = None
    _mask_provider: Callable[[], np.ndarray] | None = None
    _cached_mask: np.ndarray | None = None

    @property
    def height(self) -> int:
        return int(self.raw_frame.shape[0])

    @property
    def width(self) -> int:
        return int(self.raw_frame.shape[1])

    def get_person_mask(self) -> np.ndarray:
        """Lazily compute or return the [0..1] float32 person silhouette mask."""
        if self._cached_mask is None:
            if self._mask_provider is not None:
                self._cached_mask = self._mask_provider()
            else:
                self._cached_mask = np.ones((self.height, self.width), dtype=np.float32)
        return self._cached_mask
