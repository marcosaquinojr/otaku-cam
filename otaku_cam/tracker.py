"""MediaPipe Tasks wrapper for hands, face landmarks, and lazy person segmentation."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .models import FaceInfo, FrameContext, HandInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

PALM_INDICES = (0, 5, 9, 13, 17)
LEFT_EYE_INDICES = (33, 133, 159, 145)
RIGHT_EYE_INDICES = (362, 263, 386, 374)


def compute_finger_states(norm_pts: np.ndarray) -> tuple[bool, bool, bool, bool, bool]:
    """Return (thumb, index, middle, ring, pinky) extension booleans from (21, 3) landmarks."""
    xy = norm_pts[:, :2]
    wrist = xy[0]
    palm_scale = max(
        1e-4,
        float(np.linalg.norm(xy[9] - wrist)),
        float(np.linalg.norm(xy[5] - xy[17])),
    )

    # Thumb: compare tip distance from pinky MCP (17) and index MCP (5) vs IP joint (3).
    thumb_tip_to_pinky = float(np.linalg.norm(xy[4] - xy[17]))
    thumb_ip_to_pinky = float(np.linalg.norm(xy[3] - xy[17]))
    thumb_tip_to_index = float(np.linalg.norm(xy[4] - xy[5]))
    thumb_ext = (
        thumb_tip_to_pinky > thumb_ip_to_pinky + 0.14 * palm_scale
        and thumb_tip_to_index > 0.42 * palm_scale
    )

    states = [thumb_ext]
    for tip_idx, pip_idx, mcp_idx in ((8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)):
        d_tip = float(np.linalg.norm(xy[tip_idx] - wrist))
        d_pip = float(np.linalg.norm(xy[pip_idx] - wrist))
        d_mcp = float(np.linalg.norm(xy[mcp_idx] - wrist))
        # Also verify finger isn't folded back onto palm
        v1 = xy[pip_idx] - xy[mcp_idx]
        v2 = xy[tip_idx] - xy[pip_idx]
        cos_angle = float(np.dot(v1, v2)) / max(1e-6, float(np.linalg.norm(v1) * np.linalg.norm(v2)))
        is_ext = (d_tip >= 1.13 * d_pip) and (d_tip >= 1.25 * d_mcp) and (cos_angle > 0.15)
        states.append(is_ext)

    return (states[0], states[1], states[2], states[3], states[4])


def build_hand_info(landmarks, width: int, height: int, handedness: str = "Unknown") -> HandInfo:
    """Convert MediaPipe NormalizedLandmark list (21) into HandInfo."""
    norm_pts = np.array([[lm.x, lm.y, getattr(lm, "z", 0.0)] for lm in landmarks], dtype=np.float32)
    px_pts = np.column_stack((norm_pts[:, 0] * width, norm_pts[:, 1] * height)).astype(np.float32)

    palm_center = px_pts[list(PALM_INDICES)].mean(axis=0)
    palm_center_norm = norm_pts[list(PALM_INDICES), :2].mean(axis=0)
    wrist = px_pts[0]

    palm_scale = max(
        8.0,
        float(np.linalg.norm(px_pts[9] - px_pts[0])),
        float(np.linalg.norm(px_pts[5] - px_pts[17])),
    )
    palm_scale_norm = max(
        1e-3,
        float(np.linalg.norm(norm_pts[9, :2] - norm_pts[0, :2])),
        float(np.linalg.norm(norm_pts[5, :2] - norm_pts[17, :2])),
    )

    fingers = compute_finger_states(norm_pts)
    return HandInfo(
        norm_points=norm_pts,
        pixel_points=px_pts,
        palm_center=palm_center,
        palm_center_norm=palm_center_norm,
        wrist=wrist,
        palm_scale=palm_scale,
        palm_scale_norm=palm_scale_norm,
        fingers=fingers,
        handedness=handedness,
    )


def build_face_info(landmarks, width: int, height: int) -> FaceInfo:
    """Convert MediaPipe FaceLandmarker 468/478 landmarks into FaceInfo."""
    pts_norm = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
    pts_px = np.column_stack((pts_norm[:, 0] * width, pts_norm[:, 1] * height)).astype(np.float32)

    x1_n, y1_n = float(pts_norm[:, 0].min()), float(pts_norm[:, 1].min())
    x2_n, y2_n = float(pts_norm[:, 0].max()), float(pts_norm[:, 1].max())

    x1_p, y1_p = int(x1_n * width), int(y1_n * height)
    x2_p, y2_p = int(x2_n * width), int(y2_n * height)
    w_px = max(12.0, float(x2_p - x1_p))
    h_px = max(12.0, float(y2_p - y1_p))

    eye_a = pts_px[list(LEFT_EYE_INDICES)].mean(axis=0)
    eye_b = pts_px[list(RIGHT_EYE_INDICES)].mean(axis=0)
    # Sort by X so left_eye is always image-left (even after mirror flip)
    if eye_a[0] <= eye_b[0]:
        left_eye, right_eye = eye_a, eye_b
    else:
        left_eye, right_eye = eye_b, eye_a

    eye_angle = math.atan2(float(right_eye[1] - left_eye[1]), max(1.0, float(right_eye[0] - left_eye[0])))

    forehead = 0.45 * pts_px[10] + 0.55 * pts_px[151]
    nose_bridge = 0.5 * (pts_px[168] + pts_px[6])
    chin = pts_px[152]
    center = np.array([(x1_p + x2_p) * 0.5, (y1_p + y2_p) * 0.5], dtype=np.float32)

    return FaceInfo(
        bbox_norm=(x1_n, y1_n, x2_n, y2_n),
        bbox_px=(x1_p, y1_p, x2_p, y2_p),
        center=center,
        forehead=forehead,
        nose_bridge=nose_bridge,
        left_eye=left_eye,
        right_eye=right_eye,
        chin=chin,
        eye_angle_rad=eye_angle,
        width_px=w_px,
        height_px=h_px,
    )


class OtakuTracker:
    """Runs MediaPipe hand + face landmarking every frame and lazy selfie segmentation."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        hand_model = self.model_dir / "hand_landmarker.task"
        face_model = self.model_dir / "face_landmarker.task"
        seg_model = self.model_dir / "selfie_segmenter_landscape.tflite"

        for path in (hand_model, face_model, seg_model):
            if not path.is_file():
                raise FileNotFoundError(f"Modelo MediaPipe ausente: {path}")

        self._hand_detector = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.38,
                min_hand_presence_confidence=0.38,
                min_tracking_confidence=0.45,
            )
        )
        self._face_detector = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.40,
                min_face_presence_confidence=0.40,
                min_tracking_confidence=0.40,
            )
        )
        self._segmenter = mp_vision.ImageSegmenter.create_from_options(
            mp_vision.ImageSegmenterOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(seg_model)),
                running_mode=mp_vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False,
            )
        )

        self._t0 = time.monotonic()
        self._last_frame_time: float | None = None
        self._last_hand_ts = 0
        self._last_face_ts = 0
        self._last_seg_ts = 0

        self._cached_face: FaceInfo | None = None
        self._cached_face_time: float = -999.0

    def _next_ts(self, now: float, attr: str) -> int:
        raw_ms = max(1, int((now - self._t0) * 1000))
        prev = getattr(self, attr)
        ts = max(prev + 1, raw_ms)
        setattr(self, attr, ts)
        return ts

    def process(self, bgr_frame: np.ndarray, background: np.ndarray | None = None) -> FrameContext:
        """Detect hands and face on bgr_frame and wire a lazy segmentation callback."""
        now = time.monotonic()
        dt = 1.0 / 30.0 if self._last_frame_time is None else max(1e-3, min(0.25, now - self._last_frame_time))
        self._last_frame_time = now

        height, width = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        hand_ts = self._next_ts(now, "_last_hand_ts")
        face_ts = self._next_ts(now, "_last_face_ts")

        hand_res = self._hand_detector.detect_for_video(mp_image, hand_ts)
        face_res = self._face_detector.detect_for_video(mp_image, face_ts)

        hands: list[HandInfo] = []
        for idx, h_lms in enumerate(hand_res.hand_landmarks):
            label = "Unknown"
            if idx < len(hand_res.handedness) and hand_res.handedness[idx]:
                label = hand_res.handedness[idx][0].category_name or "Unknown"
            hands.append(build_hand_info(h_lms, width, height, handedness=label))
        # Sort left-to-right in image space for deterministic ordering
        hands.sort(key=lambda h: float(h.palm_center[0]))

        if face_res.face_landmarks:
            self._cached_face = build_face_info(face_res.face_landmarks[0], width, height)
            self._cached_face_time = now
            face = self._cached_face
        elif self._cached_face is not None and (now - self._cached_face_time) <= 1.25:
            # Keep last known face anchors briefly when hands cover the face (JoJo / Goku / Glasses)
            face = self._cached_face
        else:
            face = None

        def compute_mask() -> np.ndarray:
            seg_ts = self._next_ts(time.monotonic(), "_last_seg_ts")
            seg_res = self._segmenter.segment_for_video(mp_image, seg_ts)
            if not seg_res.confidence_masks:
                return np.zeros((height, width), dtype=np.float32)
            raw = np.squeeze(seg_res.confidence_masks[0].numpy_view()).astype(np.float32)
            resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
            blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=2.0, sigmaY=2.0)
            return np.clip((blurred - 0.14) / 0.70, 0.0, 1.0)

        return FrameContext(
            raw_frame=bgr_frame,
            now=now,
            dt=dt,
            hands=hands,
            face=face,
            background=background,
            _mask_provider=compute_mask,
        )

    def close(self) -> None:
        for obj in (self._hand_detector, self._face_detector, self._segmenter):
            try:
                obj.close()
            except Exception:
                pass
