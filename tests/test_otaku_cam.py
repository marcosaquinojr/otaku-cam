"""Automated tests for gesture detectors, anti-collision rules, SFX synthesis, and visual rendering."""

from __future__ import annotations

import time
import unittest
from pathlib import Path
import tempfile

import numpy as np

from otaku_cam.audio import SfxPlayer, ensure_music_assets, ensure_sfx_assets
from otaku_cam.calibration import CalibrationManager
from otaku_cam.calibrator_ui import draw_calibrator_panel
from otaku_cam.effects import OtakuEffectsEngine
from otaku_cam.gestures import (
    ACTIVATION_FRAMES,
    GestureDirector,
    detect_absolute_cinema,
    detect_anime_glasses,
    detect_domain_expansion,
    detect_goku_forehead,
    detect_jojo_menacing,
    detect_kage_bunshin,
    detect_rasengan,
)
from otaku_cam.models import FaceInfo, FrameContext, HandInfo

W, H = 960, 540


def make_face(cx: float = 480.0, cy: float = 240.0, fw: float = 170.0, fh: float = 210.0) -> FaceInfo:
    x1, y1 = int(cx - fw * 0.5), int(cy - fh * 0.5)
    x2, y2 = int(cx + fw * 0.5), int(cy + fh * 0.5)
    return FaceInfo(
        bbox_norm=(x1 / W, y1 / H, x2 / W, y2 / H),
        bbox_px=(x1, y1, x2, y2),
        center=np.array([cx, cy], dtype=np.float32),
        forehead=np.array([cx, cy - fh * 0.34], dtype=np.float32),
        nose_bridge=np.array([cx, cy - fh * 0.10], dtype=np.float32),
        left_eye=np.array([cx - fw * 0.21, cy - fh * 0.12], dtype=np.float32),
        right_eye=np.array([cx + fw * 0.21, cy - fh * 0.12], dtype=np.float32),
        chin=np.array([cx, cy + fh * 0.48], dtype=np.float32),
        eye_angle_rad=0.0,
        width_px=fw,
        height_px=fh,
    )


def make_hand(
    palm_xy: tuple[float, float],
    fingers: tuple[bool, bool, bool, bool, bool],
    scale: float = 90.0,
    angle_deg: float = -90.0,  # -90 = upright (fingers pointing up)
    crossed_index_middle: bool = False,
    tip_spread: float = 0.45,
) -> HandInfo:
    """Build a synthetic 21-point HandInfo with controllable pose and finger states."""
    cx, cy = palm_xy
    rad = np.deg2rad(angle_deg)
    fwd = np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)
    lat = np.array([-fwd[1], fwd[0]], dtype=np.float32)

    pts = np.zeros((21, 2), dtype=np.float32)
    wrist = np.array([cx, cy], dtype=np.float32) - fwd * (scale * 0.55)
    pts[0] = wrist

    # Thumb (1..4)
    for j, r in enumerate((0.25, 0.48, 0.72, 0.98 if fingers[0] else 0.52), start=1):
        pts[j] = wrist + (-lat * 0.65 + fwd * 0.45) * (scale * r)

    # Four fingers: index(5..8), middle(9..12), ring(13..16), pinky(17..20)
    offsets = (-1.5, -0.5, 0.5, 1.5)
    for f_idx, (base_i, lat_mul) in enumerate(zip((5, 9, 13, 17), offsets), start=1):
        is_ext = fingers[f_idx]
        mcp = np.array([cx, cy], dtype=np.float32) + fwd * (scale * 0.35) + lat * (scale * 0.22 * lat_mul)
        pts[base_i] = mcp
        if is_ext:
            pts[base_i + 1] = mcp + fwd * (scale * 0.42) + lat * (scale * tip_spread * 0.12 * lat_mul)
            pts[base_i + 2] = mcp + fwd * (scale * 0.72) + lat * (scale * tip_spread * 0.20 * lat_mul)
            pts[base_i + 3] = mcp + fwd * (scale * 0.98) + lat * (scale * tip_spread * 0.28 * lat_mul)
        else:
            pts[base_i + 1] = mcp + fwd * (scale * 0.18)
            pts[base_i + 2] = mcp + fwd * (scale * 0.05)
            pts[base_i + 3] = mcp - fwd * (scale * 0.08)

    if crossed_index_middle:
        # Swap lateral offset of index tip (8) and middle tip (12) so they cross
        mid_tip = 0.5 * (pts[8] + pts[12])
        pts[8] = mid_tip + lat * (scale * 0.08)
        pts[12] = mid_tip - lat * (scale * 0.08)

    norm_pts = np.column_stack((pts[:, 0] / W, pts[:, 1] / H, np.zeros(21, dtype=np.float32))).astype(np.float32)
    palm_c = pts[[0, 5, 9, 13, 17]].mean(axis=0)
    return HandInfo(
        norm_points=norm_pts,
        pixel_points=pts,
        palm_center=palm_c,
        palm_center_norm=np.array([palm_c[0] / W, palm_c[1] / H], dtype=np.float32),
        wrist=wrist,
        palm_scale=scale,
        palm_scale_norm=scale / W,
        fingers=fingers,
    )


class OtakuCamTestSuite(unittest.TestCase):
    def test_each_gesture_recognizes_cleanly_without_false_collisions(self) -> None:
        face = make_face()

        # 1. Goku forehead teleport: index+middle tips on forehead
        fh_x, fh_y = float(face.forehead[0]), float(face.forehead[1])
        goku_hand = make_hand((fh_x, fh_y + 115.0), (False, True, True, False, False), scale=88.0, tip_spread=0.05)
        self.assertIsNotNone(detect_goku_forehead([goku_hand], face))
        self.assertIsNone(detect_domain_expansion([goku_hand], face))

        # 2. Gojo Domain Expansion: upright crossed index+middle in front of chest (below nose bridge)
        gojo_hand = make_hand((480.0, 410.0), (False, True, True, False, False), scale=95.0, crossed_index_middle=True)
        self.assertIsNotNone(detect_domain_expansion([gojo_hand], face))
        self.assertIsNone(detect_goku_forehead([gojo_hand], face))

        # Normal wide Peace/V sign should NOT trigger Gojo Domain Expansion!
        peace_hand = make_hand((480.0, 410.0), (False, True, True, False, False), scale=95.0, tip_spread=1.9)
        self.assertIsNone(detect_domain_expansion([peace_hand], face))

        # 3. Anime Glasses: single index finger tip at nose bridge
        nb_x, nb_y = float(face.nose_bridge[0]), float(face.nose_bridge[1])
        glasses_hand = make_hand((nb_x, nb_y + 120.0), (False, True, False, False, False), scale=90.0)
        self.assertIsNotNone(detect_anime_glasses([glasses_hand], face))

        # 4. Kage Bunshin: two hands crossing index+middle (+)
        kb_left = make_hand((450.0, 380.0), (False, True, True, False, False), scale=88.0, angle_deg=-85.0, tip_spread=0.1)
        kb_right = make_hand((520.0, 330.0), (False, True, True, False, False), scale=88.0, angle_deg=-175.0, tip_spread=0.1)
        self.assertIsNotNone(detect_kage_bunshin([kb_left, kb_right]))

        # 5. Absolute Cinema: two open hands raised flanking face
        ac_left = make_hand((250.0, 270.0), (True, True, True, True, True), scale=92.0, angle_deg=-90.0)
        ac_right = make_hand((710.0, 270.0), (True, True, True, True, True), scale=92.0, angle_deg=-90.0)
        self.assertIsNotNone(detect_absolute_cinema([ac_left, ac_right], face, W))

        # 6. JoJo Menacing: splayed open hand framing face (within 0.74 * face_w)
        jojo_hand = make_hand((460.0, 248.0), (True, True, True, True, True), scale=96.0, angle_deg=-65.0, tip_spread=1.4)
        self.assertIsNotNone(detect_jojo_menacing([jojo_hand], face))

        # 2-finger gesture near nose bridge must NOT trigger anime_glasses (which requires 1 finger only!)
        two_finger_bridge = make_hand((nb_x, nb_y + 120.0), (False, True, True, False, False), scale=90.0, tip_spread=0.2)
        self.assertIsNone(detect_anime_glasses([two_finger_bridge], face))

        # 7. Rasengan: single vertical "hi" wave must NOT trigger Rasengan, while horizontal palm below chin DOES!
        hi_wave = make_hand((240.0, 280.0), (True, True, True, True, True), scale=92.0, angle_deg=-90.0)
        self.assertIsNone(detect_rasengan([hi_wave], face, already_active=False))

        cupped_rasengan = make_hand((240.0, 420.0), (True, True, True, True, True), scale=92.0, angle_deg=0.0)
        self.assertIsNotNone(detect_rasengan([cupped_rasengan], face, already_active=False))

    def test_director_hysteresis_and_goku_toggle(self) -> None:
        director = GestureDirector()
        face = make_face()
        raw = np.zeros((H, W, 3), dtype=np.uint8)
        gojo_hand = make_hand((480.0, 410.0), (False, True, True, False, False), scale=95.0, crossed_index_middle=True)

        sfx_triggered = None
        for i in range(ACTIVATION_FRAMES["domain_expansion"]):
            ctx = FrameContext(raw_frame=raw, now=10.0 + i * 0.033, dt=0.033, hands=[gojo_hand], face=face)
            active, _, sfx = director.update(ctx)
            if sfx:
                sfx_triggered = sfx
        self.assertEqual(active, "domain_expansion")
        self.assertEqual(sfx_triggered, "domain_expansion")

        # Goku manual toggle vanishes and reappears cleanly
        director.trigger_manual("goku_teleport", now=20.0)
        self.assertTrue(director.goku_vanished)
        director.trigger_manual("goku_teleport", now=22.0)
        self.assertFalse(director.goku_vanished)

    def test_sfx_and_music_synthesis_with_independent_toggles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sfx_dir = Path(tmp) / "sfx"
            mus_dir = Path(tmp) / "music"
            paths = ensure_sfx_assets(sfx_dir)
            m_paths = ensure_music_assets(mus_dir)
            self.assertEqual(len(paths), 7)
            self.assertEqual(len(m_paths), 7)
            for p in (*paths.values(), *m_paths.values()):
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 4000)

            player = SfxPlayer(sfx_dir=sfx_dir, music_dir=mus_dir, muted=False, music_muted=False, enabled=False)
            self.assertFalse(player.muted)
            self.assertFalse(player.music_muted)
            self.assertTrue(player.toggle_mute())
            self.assertFalse(player.music_muted)
            self.assertTrue(player.toggle_music())
            self.assertFalse(player.toggle_music())

    def test_custom_pose_calibration_and_calibrator_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal = CalibrationManager(path=Path(tmp) / "cal.json")
            director = GestureDirector(calibration=cal)
            face = make_face()
            custom_hand = make_hand((300.0, 310.0), (True, False, False, False, True), scale=90.0)
            raw = np.zeros((H, W, 3), dtype=np.uint8)

            cal.begin_recording("jojo_menacing", now=1.0, duration=1.0)
            for step in range(8):
                cal.feed_recording([custom_hand], face, now=1.0 + step * 0.2)
            self.assertIn("jojo_menacing", cal.custom_poses)

            ctx = FrameContext(raw_frame=raw, now=5.0, dt=0.033, hands=[custom_hand], face=face)
            director.update(ctx)
            self.assertTrue(director.last_telemetry["jojo_menacing"].matched)
            self.assertTrue(director.last_telemetry["jojo_menacing"].is_custom)

            preview = draw_calibrator_panel(raw.copy(), ctx, director)
            self.assertEqual(preview.shape, (H, W + 390, 3))

    def test_all_effects_render_fast_with_face_and_hands(self) -> None:
        engine = OtakuEffectsEngine()
        engine.warmup(H, W)
        director = GestureDirector()
        face = make_face()
        hand = make_hand((360.0, 350.0), (True, True, True, True, True), scale=95.0, angle_deg=0.0)
        raw = np.full((H, W, 3), (70, 95, 120), dtype=np.uint8)
        mask = np.zeros((H, W), dtype=np.float32)
        mask[110:530, 310:650] = 1.0

        t0 = time.perf_counter()
        rendered_count = 0
        for idx, meme_id in enumerate(
            ("domain_expansion", "anime_glasses", "kage_bunshin", "rasengan", "jojo_menacing", "absolute_cinema", "goku_teleport")
        ):
            now = 50.0 + idx * 2.0
            director.trigger_manual(meme_id, now)
            for step in range(3):
                ctx = FrameContext(
                    raw_frame=raw,
                    now=now + step * 0.15,
                    dt=0.033,
                    hands=[hand],
                    face=face,
                    _mask_provider=lambda: mask,
                )
                out = engine.render(ctx, director, director.active_meme, director.last_match)
                self.assertEqual(out.shape, (H, W, 3))
                self.assertEqual(out.dtype, np.uint8)
                rendered_count += 1

        avg_ms = ((time.perf_counter() - t0) * 1000.0) / rendered_count
        print(f"\n[Benchmark] Média de renderização dos efeitos (960x540): {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS teóricos)")
        self.assertLess(avg_ms, 45.0)


if __name__ == "__main__":
    unittest.main()
