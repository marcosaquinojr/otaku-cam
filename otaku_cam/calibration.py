"""Persistent gesture calibration, sensitivity presets, and custom user pose matching."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import FaceInfo, HandInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "calibration.json"

SENSITIVITY_PRESETS: tuple[tuple[str, float, float], ...] = (
    # (label, tolerance_multiplier, hold_frames_multiplier)
    ("ESTRITO (menos falsos positivos)", 0.84, 1.35),
    ("PADRAO (equilibrado)", 1.00, 1.00),
    ("SENSIVEL (dispara mais facil)", 1.20, 0.75),
)


def extract_pose_signature(hands: list[HandInfo], face: FaceInfo | None) -> list[float] | None:
    """
    Extract a compact, scale-invariant 14-D feature vector describing the user's current pose
    so user-recorded personal calibrations can match reliably.
    """
    if not hands:
        return None

    h1 = hands[0]
    pts1 = h1.pixel_points
    s1 = max(10.0, h1.palm_scale)

    # Finger extension vector (5)
    f1 = [1.0 if b else 0.0 for b in h1.fingers]
    # Key normalized distances on primary hand
    idx_mid_gap = float(np.linalg.norm(pts1[8] - pts1[12])) / s1
    thumb_idx_gap = float(np.linalg.norm(pts1[4] - pts1[8])) / s1
    spread = float(np.linalg.norm(pts1[8] - pts1[20])) / s1
    upright = float(h1.wrist[1] - pts1[12][1]) / s1

    # Face-relative offsets of primary index tip (if face available)
    if face is not None:
        rel_fx = float(pts1[8][0] - face.center[0]) / max(20.0, face.width_px)
        rel_fy = float(pts1[8][1] - face.center[1]) / max(20.0, face.height_px)
    else:
        rel_fx, rel_fy = 0.0, 0.5

    # Two-hand relationship
    hand_count = float(min(2, len(hands)))
    if len(hands) >= 2:
        h2 = hands[1]
        s_avg = 0.5 * (s1 + max(10.0, h2.palm_scale))
        two_hand_gap = min(4.0, float(np.linalg.norm(h1.palm_center - h2.palm_center)) / s_avg)
        f2_count = float(h2.extended_count) / 5.0
    else:
        two_hand_gap = 0.0
        f2_count = 0.0

    return [
        hand_count,
        *f1,
        min(3.0, idx_mid_gap),
        min(3.0, thumb_idx_gap),
        min(3.0, spread),
        float(np.clip(upright, -1.5, 1.5)),
        float(np.clip(rel_fx, -2.5, 2.5)),
        float(np.clip(rel_fy, -2.5, 2.5)),
        two_hand_gap,
        f2_count,
    ]


WEIGHTS = np.array(
    [
        2.4,                       # hand_count (1 vs 2 hands must match!)
        0.55, 1.15, 1.15, 0.95, 0.95,  # thumb, index, middle, ring, pinky
        1.10,                      # idx_mid_gap
        0.70,                      # thumb_idx_gap
        0.75,                      # spread
        0.90,                      # upright orientation
        1.05,                      # face rel X
        1.25,                      # face rel Y (forehead vs nose vs chest!)
        1.10,                      # two_hand_gap
        0.90,                      # second hand open ratio
    ],
    dtype=np.float32,
)


@dataclass
class CalibrationManager:
    """Manages sensitivity preset + recorded custom pose templates saved in calibration.json."""

    path: Path = DEFAULT_CALIBRATION_PATH
    preset_index: int = 1  # 0=Estrito, 1=Padrao, 2=Sensivel
    custom_poses: dict[str, list[float]] = field(default_factory=dict)

    # Live recording state
    awaiting_slot_selection: bool = False
    recording_meme_id: str | None = None
    recording_until: float = 0.0
    _recording_samples: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.load()

    @property
    def preset_label(self) -> str:
        return SENSITIVITY_PRESETS[self.preset_index][0]

    @property
    def tolerance(self) -> float:
        return SENSITIVITY_PRESETS[self.preset_index][1]

    @property
    def hold_multiplier(self) -> float:
        return SENSITIVITY_PRESETS[self.preset_index][2]

    def cycle_sensitivity(self, delta: int = 1) -> str:
        self.preset_index = (self.preset_index + delta) % len(SENSITIVITY_PRESETS)
        self.save()
        return self.preset_label

    def start_slot_selection(self) -> None:
        self.awaiting_slot_selection = not self.awaiting_slot_selection
        self.recording_meme_id = None
        self._recording_samples.clear()

    def begin_recording(self, meme_id: str, now: float, duration: float = 1.8) -> None:
        self.awaiting_slot_selection = False
        self.recording_meme_id = meme_id
        self.recording_until = now + duration
        self._recording_samples.clear()

    def clear_custom_poses(self) -> None:
        self.custom_poses.clear()
        self.awaiting_slot_selection = False
        self.recording_meme_id = None
        self._recording_samples.clear()
        self.save()

    def feed_recording(self, hands: list[HandInfo], face: FaceInfo | None, now: float) -> str | None:
        """Collect pose samples while recording; returns meme_id once saved."""
        if self.recording_meme_id is None:
            return None
        sig = extract_pose_signature(hands, face)
        if sig is not None:
            self._recording_samples.append(sig)
        if now >= self.recording_until:
            finished_id = self.recording_meme_id
            self.recording_meme_id = None
            if len(self._recording_samples) >= 5:
                median_vec = np.median(np.array(self._recording_samples, dtype=np.float32), axis=0)
                self.custom_poses[finished_id] = [round(float(v), 4) for v in median_vec]
                self.save()
                self._recording_samples.clear()
                return finished_id
            self._recording_samples.clear()
        return None

    def match_custom_poses(self, hands: list[HandInfo], face: FaceInfo | None) -> dict[str, float]:
        """Return similarity score [0..1] for each user-calibrated pose."""
        if not self.custom_poses or not hands:
            return {}
        sig = extract_pose_signature(hands, face)
        if sig is None:
            return {}
        vec = np.array(sig, dtype=np.float32)
        scores: dict[str, float] = {}
        tol = self.tolerance
        for meme_id, ref_list in self.custom_poses.items():
            if len(ref_list) != len(sig):
                continue
            ref = np.array(ref_list, dtype=np.float32)
            # Require matching hand count (1 vs 2)
            if abs(float(vec[0] - ref[0])) > 0.4:
                scores[meme_id] = 0.0
                continue
            diff = np.abs(vec - ref) * WEIGHTS
            mae = float(np.mean(diff))
            # Convert weighted distance into [0..1] confidence
            sim = float(np.clip(1.18 - mae / (0.62 * tol), 0.0, 1.0))
            scores[meme_id] = sim
        return scores

    def load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            idx = int(data.get("preset_index", 1))
            if 0 <= idx < len(SENSITIVITY_PRESETS):
                self.preset_index = idx
            poses = data.get("custom_poses", {})
            if isinstance(poses, dict):
                self.custom_poses = {k: list(v) for k, v in poses.items() if isinstance(v, list)}
        except Exception:
            pass

    def save(self) -> None:
        try:
            payload = {
                "preset_index": self.preset_index,
                "custom_poses": self.custom_poses,
            }
            self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
