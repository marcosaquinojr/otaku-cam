"""All 6+1 otaku visual effects rendered in real time onto the clean webcam output."""

from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np

from ..gestures import GestureDirector, GestureMatch
from ..models import FaceInfo, FrameContext
from .utils import alpha_blit, estimate_inpainted_background, render_text_sprite


class OtakuEffectsEngine:
    """Stateful visual renderer for all OtakuCam memes."""

    def __init__(self) -> None:
        # Ring buffer of (bgr_frame, person_mask) for time-delayed Kage Bunshin clones
        self._clone_history: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=14)

        # Smoothed Rasengan tracking state
        self._rasengan_pos: np.ndarray | None = None
        self._rasengan_scale: float = 90.0

        # Cached fallback anchors & auto-inpainted background for Goku teleport
        self._last_face: FaceInfo | None = None
        self._auto_bg: np.ndarray | None = None
        self._last_mask_for_teleport: np.ndarray | None = None

        # Precomputed caches keyed by (height, width)
        self._void_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._vignette_cache: dict[tuple[int, int], np.ndarray] = {}
        self._jojo_lut: np.ndarray = self._build_jojo_lut()

    @staticmethod
    def _build_jojo_lut() -> np.ndarray:
        """Precompute 256x3 BGR float32 Araki color-shift LUT indexed by 8-bit luma."""
        x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        sc = np.clip((x - 0.45) * 1.45 + 0.48, 0.0, 1.0)[:, None]
        shadow_bgr = np.array([0.46, 0.10, 0.36], dtype=np.float32)
        mid_bgr = np.array([0.58, 0.35, 0.78], dtype=np.float32)
        high_bgr = np.array([0.74, 0.96, 1.00], dtype=np.float32)
        lut = np.where(
            sc < 0.5,
            shadow_bgr + (mid_bgr - shadow_bgr) * (sc * 2.0),
            mid_bgr + (high_bgr - mid_bgr) * ((sc - 0.5) * 2.0),
        )
        return (lut * 255.0).astype(np.float32)

    def warmup(self, height: int = 540, width: int = 960) -> None:
        """Preload CJK font sprites and spatial caches at startup to avoid any first-trigger hitch."""
        self._get_void_fields(height, width)
        self._get_cinema_vignette(height, width)
        render_text_sprite("領域展開", max(22, int(height * 0.048)), fill_rgba=(235, 245, 255, 255), stroke_rgba=(15, 10, 35, 255), stroke_width=3, glow_rgba=(130, 190, 255, 210), glow_radius=9, serif=True)
        render_text_sprite("「無量空処」", max(32, int(height * 0.076)), fill_rgba=(255, 255, 255, 255), stroke_rgba=(20, 12, 48, 255), stroke_width=4, glow_rgba=(165, 120, 255, 235), glow_radius=12, serif=True)
        render_text_sprite("影分身の術", max(28, int(height * 0.068)), fill_rgba=(255, 165, 35, 255), stroke_rgba=(20, 15, 12, 255), stroke_width=4, glow_rgba=(255, 110, 0, 180), glow_radius=8, serif=False)
        render_text_sprite("ゴ", max(44, int(height * 0.115)), fill_rgba=(185, 35, 225, 255), stroke_rgba=(12, 5, 18, 255), stroke_width=5, glow_rgba=(245, 195, 255, 185), glow_radius=6, serif=False)
        render_text_sprite("◀ To Be Continued", max(18, int(height * 0.042)), fill_rgba=(245, 228, 188, 255), stroke_rgba=(32, 20, 12, 255), stroke_width=3, serif=True)
        render_text_sprite("ABSOLUTE CINEMA", max(28, int(height * 0.068)), fill_rgba=(246, 244, 238, 255), stroke_rgba=(0, 0, 0, 255), stroke_width=4, glow_rgba=(255, 255, 255, 95), glow_radius=6, serif=True)

    def clear_auto_background(self) -> None:
        self._auto_bg = None

    def render(
        self,
        ctx: FrameContext,
        director: GestureDirector,
        active_meme: str | None,
        match: GestureMatch | None,
    ) -> np.ndarray:
        """Render active anime/meme effect onto a fresh BGR output frame."""
        if ctx.face is not None:
            self._last_face = ctx.face

        # 1. Goku Shunkan Ido (instant teleport vanish / reappear + transition streaks)
        teleport_age = ctx.now - director.goku_transition_at
        if director.goku_vanished or (0.0 <= teleport_age <= 0.36):
            return self._render_goku_teleport(ctx, director.goku_vanished, teleport_age)

        if active_meme != "rasengan":
            self._rasengan_pos = None

        if active_meme != "kage_bunshin":
            self._clone_history.clear()

        if active_meme is None:
            return ctx.raw_frame.copy()

        age = max(0.0, ctx.now - director.active_since)

        if active_meme == "domain_expansion":
            return self._render_domain_expansion(ctx, age, match)
        if active_meme == "anime_glasses":
            return self._render_anime_glasses(ctx, age)
        if active_meme == "kage_bunshin":
            return self._render_kage_bunshin(ctx, age)
        if active_meme == "rasengan":
            return self._render_rasengan(ctx, age, match)
        if active_meme == "jojo_menacing":
            return self._render_jojo_menacing(ctx, age)
        if active_meme == "absolute_cinema":
            return self._render_absolute_cinema(ctx, age)

        return ctx.raw_frame.copy()

    # ------------------------------------------------------------------
    # 1. Jujutsu Kaisen — Expansão de Domínio: Muryokusho (Unlimited Void)
    # ------------------------------------------------------------------
    def _get_void_fields(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._void_cache.get((h, w))
        if cached is not None:
            return cached
        rng = np.random.default_rng(108)
        # Compute polar fields at half resolution for ultra-fast per-frame trig
        hh, hw = max(32, h // 2), max(32, w // 2)
        yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
        cx, cy = hw * 0.5, hh * 0.42
        scale = max(hw, hh) * 0.5
        dx = (xx - cx) / scale
        dy = (yy - cy) / scale
        radius = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)

        stars = np.zeros((h, w, 3), dtype=np.float32)
        num_stars = 420
        sx = rng.integers(0, w, size=num_stars)
        sy = rng.integers(0, h, size=num_stars)
        sb = rng.uniform(130.0, 255.0, size=num_stars)
        for x0, y0, br in zip(sx, sy, sb):
            cv2.circle(stars, (int(x0), int(y0)), 1 if br < 210 else 2, (float(br), float(br * 0.92), float(br * 0.85)), -1, cv2.LINE_AA)

        self._void_cache[(h, w)] = (radius, theta, stars)
        return radius, theta, stars

    def _render_domain_expansion(self, ctx: FrameContext, age: float, match: GestureMatch | None) -> np.ndarray:
        frame = ctx.raw_frame
        h, w = frame.shape[:2]
        mask = ctx.get_person_mask()
        radius, theta, stars = self._get_void_fields(h, w)

        # Initial cursed-energy negative inversion flash (0.0 .. 0.22s)
        if age < 0.22:
            t_flash = age / 0.22
            inv = 255 - frame
            tint = np.empty_like(frame)
            tint[:, :, 0] = inv[:, :, 0]
            tint[:, :, 1] = (inv[:, :, 1].astype(np.float32) * 0.65).astype(np.uint8)
            tint[:, :, 2] = np.clip(inv[:, :, 2].astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
            return cv2.addWeighted(tint, 1.0 - 0.55 * t_flash, frame, 0.55 * t_flash, 0.0)

        # Build Unlimited Void cosmic nebula & black hole at half-res, then upscale over full-res stars
        expand = min(1.0, (age - 0.18) / 0.45)
        bh_r = 0.27 * expand
        ring_band = np.exp(-((radius - bh_r) ** 2) / max(1e-4, 0.0026 * expand))
        outer_nebula = np.exp(-((radius - bh_r * 1.45) ** 2) / 0.035) * (0.55 + 0.45 * np.sin(7.0 * theta - age * 4.5))
        streaks = (np.maximum(0.0, np.sin(26.0 * theta + age * 2.2)) ** 6) * np.exp(-((radius - 0.58) ** 2) / 0.16)
        horizon_low = np.clip((radius - bh_r * 0.86) / max(1e-3, bh_r * 0.16), 0.0, 1.0)

        neb_low = np.empty((radius.shape[0], radius.shape[1], 3), dtype=np.float32)
        neb_low[:, :, 0] = (ring_band * 255.0 + outer_nebula * 235.0 + streaks * 230.0) * horizon_low
        neb_low[:, :, 1] = (ring_band * 245.0 + outer_nebula * 115.0 + streaks * 215.0) * horizon_low
        neb_low[:, :, 2] = (ring_band * 255.0 + outer_nebula * 210.0 + streaks * 255.0) * horizon_low

        neb_full = cv2.resize(neb_low, (w, h), interpolation=cv2.INTER_LINEAR)
        horizon_full = cv2.resize(horizon_low, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
        void_bg = np.clip(stars * horizon_full + neb_full, 0.0, 255.0)

        # Cursed-energy rim aura around person silhouette
        m3 = mask[:, :, None]
        dilated = cv2.GaussianBlur(mask, (0, 0), sigmaX=9.0, sigmaY=9.0)[:, :, None]
        aura = np.clip((dilated - m3 * 0.82) * 2.4, 0.0, 1.0)

        # Cool cosmic grade on person
        person = frame.astype(np.float32)
        person[:, :, 0] = np.clip(person[:, :, 0] * 1.12 + 16.0, 0, 255)
        person[:, :, 1] = np.clip(person[:, :, 1] * 0.98 + 6.0, 0, 255)
        person[:, :, 2] = np.clip(person[:, :, 2] * 0.95 + 10.0, 0, 255)

        comp = void_bg * (1.0 - m3) + person * m3
        # Add cyan-violet cursed aura
        comp[:, :, 0] += aura[:, :, 0] * 255.0
        comp[:, :, 1] += aura[:, :, 0] * 175.0
        comp[:, :, 2] += aura[:, :, 0] * 215.0
        out = np.clip(comp, 0, 255).astype(np.uint8)

        # Subtle cinema bars + glowing Japanese Domain Expansion typography
        bar_h = int(h * 0.065 * expand)
        if bar_h > 2:
            out[:bar_h, :] = (out[:bar_h, :] * 0.18).astype(np.uint8)
            out[h - bar_h :, :] = (out[h - bar_h :, :] * 0.18).astype(np.uint8)

        title_alpha = float(np.clip((age - 0.25) / 0.30, 0.0, 1.0))
        top_spr = render_text_sprite(
            "領域展開",
            max(22, int(h * 0.048)),
            fill_rgba=(235, 245, 255, 255),
            stroke_rgba=(15, 10, 35, 255),
            stroke_width=3,
            glow_rgba=(130, 190, 255, 210),
            glow_radius=9,
            serif=True,
        )
        main_spr = render_text_sprite(
            "「無量空処」",
            max(32, int(h * 0.076)),
            fill_rgba=(255, 255, 255, 255),
            stroke_rgba=(20, 12, 48, 255),
            stroke_width=4,
            glow_rgba=(165, 120, 255, 235),
            glow_radius=12,
            serif=True,
        )
        alpha_blit(out, top_spr, (w * 0.5, h * 0.80), opacity=title_alpha)
        alpha_blit(out, main_spr, (w * 0.5, h * 0.89), opacity=title_alpha)
        return out

    # ------------------------------------------------------------------
    # 2. Óculos de Anime Brilhando (Gendo / Conan / Aizen mastermind gleam)
    # ------------------------------------------------------------------
    def _render_anime_glasses(self, ctx: FrameContext, age: float) -> np.ndarray:
        out = ctx.raw_frame.copy()
        face = ctx.face or self._last_face
        if face is None:
            return out

        h, w = out.shape[:2]
        # Dramatic anime mastermind vignette darkening around face/eyes
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        mid_eyes = 0.5 * (face.left_eye + face.right_eye)
        dist_norm = np.sqrt(((xx - mid_eyes[0]) / (w * 0.55)) ** 2 + ((yy - mid_eyes[1]) / (h * 0.55)) ** 2)
        vignette = np.clip(1.0 - 0.48 * np.clip(dist_norm, 0.0, 1.3), 0.38, 1.0)[:, :, None]
        # Slight cool blue anime shadow grade
        graded = out.astype(np.float32) * vignette
        graded[:, :, 0] = np.clip(graded[:, :, 0] * 1.08 + 8.0, 0, 255)
        out = graded.astype(np.uint8)

        eye_vec = face.right_eye - face.left_eye
        eye_dist = max(24.0, float(np.linalg.norm(eye_vec)))
        angle_deg = -math.degrees(face.eye_angle_rad)

        # Build high-res BGRA glasses sprite in canonical upright space, then rotate/blit
        spr_w = max(120, int(eye_dist * 2.6))
        spr_h = max(56, int(eye_dist * 0.95))
        spr = np.zeros((spr_h, spr_w, 4), dtype=np.uint8)

        cy = int(spr_h * 0.50)
        half_span = int(eye_dist * 0.52)
        lx = spr_w // 2 - half_span
        rx = spr_w // 2 + half_span
        lens_rx = int(eye_dist * 0.37)
        lens_ry = int(eye_dist * 0.23)

        # Draw glowing opaque white rectangular/semi-rounded anime lenses
        sheen_pos = (age * 2.4) % 1.8  # sweeps across lenses
        for cx_lens in (lx, rx):
            pts = np.array(
                [
                    [cx_lens - lens_rx, cy - int(lens_ry * 0.88)],
                    [cx_lens + lens_rx, cy - int(lens_ry * 0.88)],
                    [cx_lens + int(lens_rx * 0.88), cy + lens_ry],
                    [cx_lens - int(lens_rx * 0.88), cy + lens_ry],
                ],
                dtype=np.int32,
            )
            # Pure glowing white lens fill
            cv2.fillConvexPoly(spr, pts, (255, 252, 245, 246), lineType=cv2.LINE_AA)

            # Diagonal bright cyan-white sheen band across lens
            if sheen_pos <= 1.15:
                sx = int((cx_lens - lens_rx * 1.2) + sheen_pos * (lens_rx * 2.4))
                band = np.array(
                    [
                        [sx - 10, cy - lens_ry],
                        [sx + 8, cy - lens_ry],
                        [sx - 12, cy + lens_ry],
                        [sx - 30, cy + lens_ry],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(spr, band, (255, 255, 255, 255), lineType=cv2.LINE_AA)

            # Dark sleek metallic rim
            cv2.polylines(spr, [pts], isClosed=True, color=(25, 25, 32, 255), thickness=max(2, int(eye_dist * 0.035)), lineType=cv2.LINE_AA)

        # Bridge between lenses
        cv2.line(
            spr,
            (lx + lens_rx - 2, cy - int(lens_ry * 0.25)),
            (rx - lens_rx + 2, cy - int(lens_ry * 0.25)),
            (30, 30, 38, 255),
            thickness=max(2, int(eye_dist * 0.04)),
            lineType=cv2.LINE_AA,
        )

        # Soft outer bloom around lenses
        glow = cv2.GaussianBlur(spr[:, :, 3], (0, 0), sigmaX=7.0)
        bloom_spr = np.zeros_like(spr)
        bloom_spr[:, :, 0] = 255
        bloom_spr[:, :, 1] = 245
        bloom_spr[:, :, 2] = 225
        bloom_spr[:, :, 3] = np.clip(glow.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)

        alpha_blit(out, bloom_spr, (float(mid_eyes[0]), float(mid_eyes[1])), angle_deg=angle_deg, opacity=0.85)
        alpha_blit(out, spr, (float(mid_eyes[0]), float(mid_eyes[1])), angle_deg=angle_deg, opacity=0.98)

        # Sharp 4-point anime star flare '*SHING*' on outer corner of right lens
        flare_pulse = max(0.0, math.sin(min(1.0, age / 0.55) * math.pi))
        if flare_pulse > 0.05:
            fx = float(face.right_eye[0] + lens_rx * 0.65)
            fy = float(face.right_eye[1] - lens_ry * 0.55)
            arm = int(eye_dist * (0.32 + 0.38 * flare_pulse))
            cv2.line(out, (int(fx - arm), int(fy)), (int(fx + arm), int(fy)), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(out, (int(fx), int(fy - arm)), (int(fx), int(fy + arm)), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(out, (int(fx), int(fy)), max(3, int(arm * 0.18)), (255, 255, 255), -1, cv2.LINE_AA)

        return out

    # ------------------------------------------------------------------
    # 3A. Naruto — Kage Bunshin no Jutsu (live delayed shadow clones + smoke)
    # ------------------------------------------------------------------
    def _render_kage_bunshin(self, ctx: FrameContext, age: float) -> np.ndarray:
        frame = ctx.raw_frame
        h, w = frame.shape[:2]
        mask = ctx.get_person_mask()
        self._clone_history.append((frame.copy(), mask.copy()))

        out = frame.copy()
        hist = list(self._clone_history)

        # Back row & mid row clones: (history_delay, x_shift_ratio, y_shift_ratio, scale)
        clone_specs = (
            (12, -0.34, -0.04, 0.78),
            (10, +0.34, -0.04, 0.78),
            (6, -0.20, -0.01, 0.89),
            (4, +0.20, -0.01, 0.89),
        )

        entry = min(1.0, age / 0.24)
        for delay, dx_ratio, dy_ratio, scale in clone_specs:
            src_idx = max(0, len(hist) - 1 - delay)
            c_frame, c_mask = hist[src_idx]
            cw, ch = max(16, int(w * scale)), max(16, int(h * scale))
            s_frame = cv2.resize(c_frame, (cw, ch), interpolation=cv2.INTER_LINEAR)
            s_mask = cv2.resize(c_mask, (cw, ch), interpolation=cv2.INTER_LINEAR)

            # Anchor bottom of clone near bottom of frame, shifted horizontally
            x1 = int(round((w - cw) * 0.5 + dx_ratio * w * entry))
            y1 = int(round((h - ch) + dy_ratio * h))
            x2, y2 = x1 + cw, y1 + ch

            lx, ty = max(0, x1), max(0, y1)
            rx, by = min(w, x2), min(h, y2)
            if lx >= rx or ty >= by:
                continue

            sub_f = s_frame[ty - y1 : by - y1, lx - x1 : rx - x1].astype(np.float32)
            sub_m = s_mask[ty - y1 : by - y1, lx - x1 : rx - x1, None] * 0.96
            roi = out[ty:by, lx:rx]
            roi[:] = np.clip(sub_f * sub_m + roi.astype(np.float32) * (1.0 - sub_m), 0, 255).astype(np.uint8)

        # Composite the real live user at 1.0x in the front center!
        m_front = mask[:, :, None]
        out = np.clip(frame.astype(np.float32) * m_front + out.astype(np.float32) * (1.0 - m_front), 0, 255).astype(np.uint8)

        # Ninja smoke puffs on entry (0.0 .. 0.65s)
        if age < 0.65:
            smoke_t = age / 0.65
            smoke_alpha = (1.0 - smoke_t) ** 1.5 * 0.88
            smoke_layer = out.copy()
            puff_centers = (
                (0.18, 0.66, 0.13),
                (0.30, 0.72, 0.15),
                (0.70, 0.72, 0.15),
                (0.82, 0.66, 0.13),
                (0.24, 0.56, 0.11),
                (0.76, 0.56, 0.11),
            )
            for px, py, pr in puff_centers:
                cx = int(px * w)
                cy = int((py - 0.08 * smoke_t) * h)
                rad = int(pr * h * (0.65 + 0.75 * smoke_t))
                cv2.circle(smoke_layer, (cx, cy), rad, (238, 238, 242), -1, cv2.LINE_AA)
                cv2.circle(smoke_layer, (cx - rad // 2, cy + rad // 4), int(rad * 0.72), (215, 218, 225), -1, cv2.LINE_AA)
                cv2.circle(smoke_layer, (cx + rad // 2, cy + rad // 5), int(rad * 0.68), (248, 248, 252), -1, cv2.LINE_AA)
            smoke_layer = cv2.GaussianBlur(smoke_layer, (0, 0), sigmaX=7.0)
            out = cv2.addWeighted(smoke_layer, smoke_alpha, out, 1.0 - smoke_alpha, 0.0)

        # Bold Naruto Kanji Banner
        kanji = render_text_sprite(
            "影分身の術",
            max(28, int(h * 0.068)),
            fill_rgba=(255, 165, 35, 255),
            stroke_rgba=(20, 15, 12, 255),
            stroke_width=4,
            glow_rgba=(255, 110, 0, 180),
            glow_radius=8,
            serif=False,
        )
        alpha_blit(out, kanji, (w * 0.5, h * 0.90), opacity=min(1.0, age / 0.2))
        return out

    # ------------------------------------------------------------------
    # 3B. Naruto — Rasengan (live palm-tracked 3D swirling chakra sphere)
    # ------------------------------------------------------------------
    def _render_rasengan(self, ctx: FrameContext, age: float, match: GestureMatch | None) -> np.ndarray:
        out = ctx.raw_frame.copy()
        h, w = out.shape[:2]

        # Always prefer live hand tracking when any hand is visible (works even via hotkey 4!)
        if ctx.hands:
            chosen = max(ctx.hands, key=lambda hnd: float(hnd.palm_center[1]))
            tips_mean = chosen.pixel_points[[4, 8, 12, 16, 20]].mean(axis=0)
            target_pos = (
                0.52 * chosen.palm_center
                + 0.48 * tips_mean
                + np.array([0.0, -0.18 * chosen.palm_scale], dtype=np.float32)
            )
            target_scale = chosen.palm_scale
        elif match is not None and match.anchor_px is not None:
            target_pos = match.anchor_px
            target_scale = match.scale_px
        elif self._rasengan_pos is not None:
            target_pos = self._rasengan_pos
            target_scale = self._rasengan_scale
        else:
            target_pos = np.array([w * 0.5, h * 0.58], dtype=np.float32)
            target_scale = 95.0

        if self._rasengan_pos is None:
            self._rasengan_pos = target_pos.astype(np.float32)
            self._rasengan_scale = float(target_scale)
        else:
            self._rasengan_pos = 0.68 * target_pos + 0.32 * self._rasengan_pos
            self._rasengan_scale = 0.72 * float(target_scale) + 0.28 * self._rasengan_scale

        grow = min(1.0, age / 0.22)
        # Subtle breathing chakra pulse
        pulse = 1.0 + 0.035 * math.sin(age * 16.0)
        orb_r = int(np.clip(self._rasengan_scale * 0.90 * grow * pulse, 26, min(w, h) * 0.44))
        patch_r = int(orb_r * 1.65)
        if patch_r < 8:
            return out

        cx, cy = int(round(self._rasengan_pos[0])), int(round(self._rasengan_pos[1]))
        x1, y1 = cx - patch_r, cy - patch_r
        x2, y2 = cx + patch_r, cy + patch_r
        lx, ty = max(0, x1), max(0, y1)
        rx, by = min(w, x2), min(h, y2)
        if lx >= rx or ty >= by:
            return out

        yy, xx = np.mgrid[ty:by, lx:rx].astype(np.float32)
        dx = (xx - cx) / max(1.0, float(orb_r))
        dy = (yy - cy) / max(1.0, float(orb_r))
        r2 = dx * dx + dy * dy
        r = np.sqrt(r2)
        theta = np.arctan2(dy, dx)

        # Keep t bounded so float32 trig NEVER loses precision regardless of system uptime!
        t = float(age % 62.831853)

        # 3D spherical projection inside r <= 1.0 for authentic curved Rasengan chakra filaments
        inside = np.clip(1.0 - r2, 0.0, 1.0)
        z_sphere = np.sqrt(inside)
        s1 = np.sin(15.0 * z_sphere - 22.0 * t + 3.0 * theta + 5.0 * r)
        s2 = np.sin(21.0 * r - 29.0 * t - 4.0 * theta)
        s3 = np.cos(12.0 * dy - 25.0 * t + 9.0 * dx)
        swirl = 0.42 * (s1 * 0.5 + 0.5) + 0.36 * (s2 * 0.5 + 0.5) + 0.22 * (s3 * 0.5 + 0.5)

        sphere_mask = (r < 1.0).astype(np.float32)
        sphere_env = (z_sphere ** 0.45) * sphere_mask
        # Crisp glowing spherical rim (Fresnel chakra shell)
        shell_ring = np.exp(-((r - 0.90) ** 2) / 0.012) * 0.88
        # Blazing dense white-cyan chakra core
        core = np.exp(-r2 / 0.095)
        # Smoothly windowed circular outer bloom (reaches exact 0.0 before patch_r -> ZERO square box!)
        radial_window = np.clip(1.0 - r / 1.62, 0.0, 1.0) ** 2
        outer_glow = np.exp(-r2 / 0.85) * 0.58 * radial_window

        energy_b = outer_glow * 235.0 + sphere_env * (145.0 + 115.0 * swirl) + shell_ring * 255.0 + core * 255.0
        energy_g = outer_glow * 160.0 + sphere_env * (115.0 + 135.0 * swirl) + shell_ring * 235.0 + core * 255.0
        energy_r = outer_glow * 30.0 + sphere_env * (20.0 + 105.0 * (swirl ** 2)) + shell_ring * 155.0 + core * 255.0

        roi = out[ty:by, lx:rx].astype(np.float32)
        roi[:, :, 0] += energy_b
        roi[:, :, 1] += energy_g
        roi[:, :, 2] += energy_r
        out[ty:by, lx:rx] = np.clip(roi, 0, 255).astype(np.uint8)

        # Smoothly wrapped (< 360 deg) whipping wind chakra arcs orbiting the sphere
        overlay = out.copy()
        for idx in range(3):
            start_deg = float((age * 380.0 + idx * 120.0) % 360.0)
            tilt_deg = float((idx * 58.0 + age * 92.0) % 360.0)
            arc_rx = max(4, int(orb_r * (1.08 + 0.09 * idx)))
            arc_ry = max(3, int(orb_r * (0.44 + 0.11 * idx)))
            cv2.ellipse(
                overlay,
                (cx, cy),
                (arc_rx, arc_ry),
                angle=tilt_deg,
                startAngle=start_deg,
                endAngle=start_deg + 95.0,
                color=(255, 242, 200),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        out = cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0)
        return out

    # ------------------------------------------------------------------
    # 4. JoJo's Bizarre Adventure — "ゴゴゴゴ" Menacing + Araki Palette + Ink
    # ------------------------------------------------------------------
    def _render_jojo_menacing(self, ctx: FrameContext, age: float) -> np.ndarray:
        frame = ctx.raw_frame
        h, w = frame.shape[:2]

        # 1. Araki dramatic color shift via fast precomputed 256-entry LUT
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lut_mapped = self._jojo_lut[gray]
        graded = 0.58 * lut_mapped + 0.42 * frame.astype(np.float32)

        # 2. Bold manga ink outlines
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 55, 135)
        edges = cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)
        out = np.clip(graded, 0, 255).astype(np.uint8)
        out[edges > 0] = (out[edges > 0] // 6)

        # 3. Radial manga action speedlines around edges
        cx, cy = (int(ctx.face.center[0]), int(ctx.face.center[1])) if ctx.face is not None else (w // 2, h // 2)
        num_lines = 44
        phase_shift = int(ctx.now * 12.0)
        for i in range(num_lines):
            ang = (2.0 * math.pi * i) / num_lines + 0.02 * ((i + phase_shift) % 3)
            r_outer = max(w, h) * 0.95
            r_inner = min(w, h) * (0.42 + 0.08 * ((i * 7 + phase_shift) % 5) / 5.0)
            p1 = (int(cx + math.cos(ang) * r_inner), int(cy + math.sin(ang) * r_inner))
            p2 = (int(cx + math.cos(ang) * r_outer), int(cy + math.sin(ang) * r_outer))
            color = (245, 230, 255) if i % 3 == 0 else (35, 10, 45)
            cv2.line(out, p1, p2, color, 2 if i % 4 == 0 else 1, cv2.LINE_AA)

        # 4. Vibrating floating purple katakana "ゴ" (Menacing)
        go_spr = render_text_sprite(
            "ゴ",
            max(44, int(h * 0.115)),
            fill_rgba=(185, 35, 225, 255),
            stroke_rgba=(12, 5, 18, 255),
            stroke_width=5,
            glow_rgba=(245, 195, 255, 185),
            glow_radius=6,
            serif=False,
        )
        t = float(age % 62.831853)
        anchors = (
            (0.14, 0.28, 0.95, -10.0),
            (0.23, 0.16, 0.78, -6.0),
            (0.84, 0.24, 1.02, +9.0),
            (0.75, 0.42, 0.85, +6.0),
            (0.88, 0.56, 0.74, +12.0),
        )
        for idx, (ax, ay, sc_f, tilt) in enumerate(anchors):
            jx = math.sin(t * 43.0 + idx * 2.1) * 4.0
            jy = math.cos(t * 39.0 + idx * 1.7) * 4.0 - ((age * 18.0 + idx * 9.0) % 26.0)
            alpha_blit(
                out,
                go_spr,
                (ax * w + jx, ay * h + jy),
                scale=sc_f,
                angle_deg=tilt,
                opacity=min(1.0, age / 0.15),
            )

        # 5. Classic "To Be Continued ->" badge bottom-left
        tbc = render_text_sprite(
            "◀ To Be Continued",
            max(18, int(h * 0.042)),
            fill_rgba=(245, 228, 188, 255),
            stroke_rgba=(32, 20, 12, 255),
            stroke_width=3,
            serif=True,
        )
        alpha_blit(out, tbc, (w * 0.19, h * 0.91), opacity=min(1.0, age / 0.2))
        return out

    # ------------------------------------------------------------------
    # 5. Absolute Cinema (Scorsese high-contrast 35mm B&W + letterbox)
    # ------------------------------------------------------------------
    def _get_cinema_vignette(self, h: int, w: int) -> np.ndarray:
        cached = self._vignette_cache.get((h, w))
        if cached is not None:
            return cached
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w * 0.5) / (w * 0.62)) ** 2 + ((yy - h * 0.5) / (h * 0.62)) ** 2
        vig = np.clip(1.06 - 0.42 * r2, 0.28, 1.0)
        self._vignette_cache[(h, w)] = vig
        return vig

    def _render_absolute_cinema(self, ctx: FrameContext, age: float) -> np.ndarray:
        frame = ctx.raw_frame
        h, w = frame.shape[:2]
        ease = min(1.0, age / 0.22)

        # High-contrast silver halide B&W conversion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        curved = 1.0 / (1.0 + np.exp(-8.2 * (gray - 0.47)))
        vignette = self._get_cinema_vignette(h, w)

        # Light 35mm film grain
        rng = np.random.default_rng(int(ctx.now * 30.0) % 10000)
        grain = cv2.resize(
            rng.normal(0.0, 0.022, (max(16, h // 3), max(16, w // 3))).astype(np.float32),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        mono = np.clip((curved * vignette + grain) * 255.0, 0, 255).astype(np.uint8)
        bw_bgr = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

        out = cv2.addWeighted(bw_bgr, ease, frame, 1.0 - ease, 0.0)

        # 2.39:1 Cinema Letterbox bars
        bar_h = int(h * 0.115 * ease)
        if bar_h > 0:
            out[:bar_h, :] = 0
            out[h - bar_h :, :] = 0

        caption = render_text_sprite(
            "ABSOLUTE CINEMA",
            max(28, int(h * 0.068)),
            fill_rgba=(246, 244, 238, 255),
            stroke_rgba=(0, 0, 0, 255),
            stroke_width=4,
            glow_rgba=(255, 255, 255, 95),
            glow_radius=6,
            serif=True,
        )
        alpha_blit(out, caption, (w * 0.5, h * 0.81), opacity=ease)
        return out

    # ------------------------------------------------------------------
    # 6. Dragon Ball Z — Teletransporte do Goku (Shunkan Ido)
    # ------------------------------------------------------------------
    def _render_goku_teleport(self, ctx: FrameContext, vanished: bool, transition_age: float) -> np.ndarray:
        frame = ctx.raw_frame
        h, w = frame.shape[:2]

        # Prepare background plate (use user-captured plate if available, else instant Telea inpainting)
        if ctx.background is not None:
            bg = ctx.background
        else:
            if self._auto_bg is None:
                mask = ctx.get_person_mask()
                self._last_mask_for_teleport = mask
                self._auto_bg = estimate_inpainted_background(frame, mask)
            bg = self._auto_bg

        # Steady-state vanished: pure empty room!
        if vanished and transition_age > 0.34:
            return bg.copy()

        # Transition animation (0.0 .. 0.34s): DBZ vertical speed-streak lines across silhouette!
        mask = ctx.get_person_mask()
        self._last_mask_for_teleport = mask
        prog = float(np.clip(transition_age / 0.34, 0.0, 1.0))
        person_alpha = (1.0 - prog) if vanished else prog

        m3 = mask[:, :, None] * person_alpha
        out = np.clip(frame.astype(np.float32) * m3 + bg.astype(np.float32) * (1.0 - m3), 0, 255).astype(np.uint8)

        # Find person bounding box to draw classic DBZ vertical Shunkan Ido streaks
        ys, xs = np.where(mask > 0.28)
        if xs.size > 20:
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
        else:
            x_min, x_max = int(w * 0.32), int(w * 0.68)
            y_min, y_max = int(h * 0.15), int(h * 0.95)

        rng = np.random.default_rng(int(transition_age * 60.0) + 17)
        streak_intensity = math.sin(prog * math.pi)
        num_streaks = int(34 * streak_intensity) + 6
        for i in range(num_streaks):
            sx = int(rng.integers(max(0, x_min - 12), min(w - 1, x_max + 12)))
            span_h = int((y_max - y_min) * rng.uniform(0.28, 0.95))
            sy1 = int(rng.integers(max(0, y_min - 15), max(1, min(h - 2, y_max - span_h // 3))))
            sy2 = min(h - 1, sy1 + span_h)
            color = (15, 15, 18) if (i % 3 != 0) else (250, 252, 255)
            thick = 2 if (i % 4 == 0) else 1
            cv2.line(out, (sx, sy1), (sx, sy2), color, thick, cv2.LINE_AA)

        return out
