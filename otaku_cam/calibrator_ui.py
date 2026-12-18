"""Dedicated side-panel Calibrator UI — renders OUTSIDE the camera frame so nothing blocks the video."""

from __future__ import annotations

import cv2
import numpy as np

from .gestures import GestureDirector
from .models import FrameContext

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

FINGER_TIPS = (4, 8, 12, 16, 20)
FINGER_SHORT = ("P", "I", "M", "A", "m")
SIDEBAR_WIDTH = 390

CALIBRATOR_ROWS: tuple[tuple[str, str], ...] = (
    ("domain_expansion", "1 Dominio JJK"),
    ("anime_glasses", "2 Oculos Anime"),
    ("kage_bunshin", "3 Kage Bunshin"),
    ("jojo_menacing", "5 JoJo Menacing"),
    ("absolute_cinema", "6 Abs. Cinema"),
    ("goku_teleport", "7 Goku Teleport"),
)


def draw_target_zones_and_hands(camera_view: np.ndarray, ctx: FrameContext, show_zones: bool = True) -> None:
    """Draw lightweight hand skeleton & thin target guides on the camera view (toggleable with D)."""
    h, w = camera_view.shape[:2]

    if show_zones and ctx.face is not None:
        f = ctx.face
        eye_y = int(min(f.left_eye[1], f.right_eye[1]))

        # Thin subtle forehead guide (Goku #7)
        fh_x1 = int(f.forehead[0] - 0.42 * f.width_px)
        fh_x2 = int(f.forehead[0] + 0.42 * f.width_px)
        fh_y1 = max(4, int(f.bbox_px[1] - 0.25 * f.height_px))
        fh_y2 = int(eye_y + 0.03 * f.height_px)
        cv2.rectangle(camera_view, (fh_x1, fh_y1), (fh_x2, fh_y2), (255, 220, 60), 1, cv2.LINE_AA)
        cv2.putText(camera_view, "7:TESTA", (fh_x1 + 4, max(14, fh_y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 220, 60), 1, cv2.LINE_AA)

        # Nose bridge dot + ring (Glasses #2)
        nb = (int(f.nose_bridge[0]), int(f.nose_bridge[1]))
        nb_r = max(10, int(0.18 * f.width_px))
        cv2.circle(camera_view, nb, nb_r, (255, 110, 255), 1, cv2.LINE_AA)
        cv2.circle(camera_view, nb, 3, (255, 110, 255), -1, cv2.LINE_AA)

    for idx, hand in enumerate(ctx.hands):
        pts = hand.pixel_points.astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(camera_view, tuple(pts[a]), tuple(pts[b]), (235, 195, 40), 2, cv2.LINE_AA)

        for p_idx, p in enumerate(pts):
            if p_idx in FINGER_TIPS:
                f_pos = FINGER_TIPS.index(p_idx)
                is_ext = hand.fingers[f_pos]
                col = (60, 255, 100) if is_ext else (65, 65, 220)
                cv2.circle(camera_view, tuple(p), 5, col, -1, cv2.LINE_AA)
                cv2.circle(camera_view, tuple(p), 5, (15, 15, 20), 1, cv2.LINE_AA)
            else:
                cv2.circle(camera_view, tuple(p), 3, (200, 230, 240), -1, cv2.LINE_AA)

        wx = int(np.clip(pts[0][0] - 58, 6, w - 138))
        wy = int(np.clip(pts[0][1] + 20, 20, h - 12))
        cv2.rectangle(camera_view, (wx - 3, wy - 13), (wx + 130, wy + 5), (18, 20, 28), -1)
        cv2.putText(camera_view, f"M{idx + 1}:", (wx, wy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 210, 225), 1, cv2.LINE_AA)
        for f_i, (short, is_ext) in enumerate(zip(FINGER_SHORT, hand.fingers)):
            fx = wx + 26 + f_i * 20
            col = (70, 255, 120) if is_ext else (95, 100, 115)
            cv2.putText(camera_view, short, (fx, wy), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)


def build_calibrator_sidebar(
    height: int,
    ctx: FrameContext,
    director: GestureDirector,
    sfx_muted: bool = False,
    music_muted: bool = False,
    show_markers: bool = True,
) -> np.ndarray:
    """Build a dedicated (height x SIDEBAR_WIDTH x 3) right-hand sidebar canvas (zero camera overlap!)."""
    cal = director.calibration
    panel = np.full((height, SIDEBAR_WIDTH, 3), (18, 20, 28), dtype=np.uint8)

    # Left vertical separator line
    sep_col = (0, 195, 255) if not director.practice_mode else (80, 235, 255)
    cv2.line(panel, (0, 0), (0, height), sep_col, 2)

    # Header section
    cv2.putText(
        panel,
        "CALIBRADOR AO VIVO  [K: fechar]",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (90, 225, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"Sensibilidade [- / =]: {cal.preset_label}",
        (14, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (220, 228, 238),
        1,
        cv2.LINE_AA,
    )

    prac_txt = "MODO TREINO [P]: ON (nao vai pro Teams!)" if director.practice_mode else "Modo Treino [P]: OFF (valendo ao vivo)"
    prac_col = (70, 230, 255) if director.practice_mode else (155, 175, 192)
    cv2.putText(panel, prac_txt, (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.37, prac_col, 1, cv2.LINE_AA)

    sfx_col = (110, 115, 130) if sfx_muted else (110, 245, 150)
    mus_col = (110, 115, 130) if music_muted else (110, 245, 150)
    mrk_col = (110, 245, 150) if show_markers else (110, 115, 130)
    cv2.putText(panel, f"SFX [M]: {'OFF' if sfx_muted else 'ON'}", (14, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.37, sfx_col, 1, cv2.LINE_AA)
    cv2.putText(panel, f"MUSICA [N]: {'OFF' if music_muted else 'ON'}", (126, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.37, mus_col, 1, cv2.LINE_AA)
    cv2.putText(panel, f"GUIAS [D]: {'ON' if show_markers else 'OFF'}", (268, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.37, mrk_col, 1, cv2.LINE_AA)

    cv2.line(panel, (12, 94), (SIDEBAR_WIDTH - 12, 94), (45, 52, 66), 1)

    # Recording status banner if G pressed
    if cal.awaiting_slot_selection:
        cv2.rectangle(panel, (12, 100), (SIDEBAR_WIDTH - 12, 128), (35, 95, 145), -1)
        cv2.putText(
            panel,
            "APERTE 1..7 p/ escolher qual gesto gravar!",
            (18, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (120, 245, 255),
            1,
            cv2.LINE_AA,
        )
        rows_top = 138
    elif cal.recording_meme_id is not None:
        rem = max(0.0, cal.recording_until - ctx.now)
        cv2.rectangle(panel, (12, 100), (SIDEBAR_WIDTH - 12, 128), (35, 35, 155), -1)
        cv2.putText(
            panel,
            f"GRAVANDO {cal.recording_meme_id.upper()}... ({rem:0.1f}s)",
            (18, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (255, 245, 130),
            1,
            cv2.LINE_AA,
        )
        rows_top = 138
    else:
        rows_top = 108

    # Live detected hands summary
    if ctx.hands:
        h_parts = []
        for idx, hnd in enumerate(ctx.hands):
            f_str = "".join(s if b else "." for s, b in zip(FINGER_SHORT, hnd.fingers))
            h_parts.append(f"M{idx + 1}[{f_str}]")
        hands_line = "Maos: " + "  ".join(h_parts)
    else:
        hands_line = "Maos: nenhuma detectada no quadro"
    cv2.putText(panel, hands_line, (14, rows_top + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (205, 220, 235), 1, cv2.LINE_AA)
    rows_top += 24

    # 7 Gesture live telemetry bars
    bar_x = 142
    bar_w = SIDEBAR_WIDTH - bar_x - 16
    row_step = max(44, min(50, (height - rows_top - 48) // 7))

    for idx, (meme_id, label) in enumerate(CALIBRATOR_ROWS):
        ry = rows_top + idx * row_step

        tel = director.last_telemetry.get(meme_id)
        score = tel.score if tel is not None else 0.0
        matched = tel.matched if tel is not None else False
        hint = tel.hint if tel is not None else "-"
        has_custom = meme_id in cal.custom_poses

        is_active = (director.active_meme == meme_id) or (meme_id == "goku_teleport" and director.goku_vanished)
        is_candidate = director.candidate_id == meme_id

        lbl_col = (90, 255, 130) if (is_active or matched) else (228, 232, 242)
        tag_label = f"{label}*" if has_custom else label
        cv2.putText(panel, tag_label, (14, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, lbl_col, 1, cv2.LINE_AA)

        # Bar background + fill
        cv2.rectangle(panel, (bar_x, ry + 2), (bar_x + bar_w, ry + 15), (42, 46, 58), -1)
        fill_w = int(bar_w * float(np.clip(score, 0.0, 1.0)))
        if fill_w > 0:
            bar_col = (75, 245, 120) if matched else ((70, 200, 255) if score >= 0.40 else (110, 125, 155))
            cv2.rectangle(panel, (bar_x, ry + 2), (bar_x + fill_w, ry + 15), bar_col, -1)

        if is_candidate:
            req = max(1, director.required_frames(meme_id))
            hold_ratio = min(1.0, director.candidate_frames / req)
            cv2.rectangle(panel, (bar_x, ry + 16), (bar_x + int(bar_w * hold_ratio), ry + 19), (0, 255, 255), -1)

        tx = bar_x + int(bar_w * 0.68)
        cv2.line(panel, (tx, ry + 1), (tx, ry + 16), (205, 205, 215), 1)

        hint_col = (120, 255, 155) if matched else (165, 178, 195)
        cv2.putText(panel, hint[:45], (18, ry + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.35, hint_col, 1, cv2.LINE_AA)

    # Footer controls
    fy = height - 26
    cv2.line(panel, (12, fy - 12), (SIDEBAR_WIDTH - 12, fy - 12), (45, 52, 66), 1)
    cv2.putText(
        panel,
        "G + 1..7: Gravar seu gesto  |  X: Limpar gravados",
        (14, fy + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (190, 210, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "1..7: Disparar manual  |  R: Reset  |  B: Fundo Goku",
        (14, fy + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (150, 168, 188),
        1,
        cv2.LINE_AA,
    )
    return panel


def attach_calibrator_sidebar(
    camera_frame: np.ndarray,
    ctx: FrameContext,
    director: GestureDirector,
    sfx_muted: bool = False,
    music_muted: bool = False,
    show_markers: bool = True,
) -> np.ndarray:
    """Return horizontal composite [camera_frame | calibrator_sidebar] so the camera stays 100% uncovered."""
    cam_copy = camera_frame.copy()
    if show_markers:
        draw_target_zones_and_hands(cam_copy, ctx, show_zones=True)
    sidebar = build_calibrator_sidebar(
        cam_copy.shape[0],
        ctx,
        director,
        sfx_muted=sfx_muted,
        music_muted=music_muted,
        show_markers=show_markers,
    )
    return np.hstack((cam_copy, sidebar))


# Backwards-compatible alias for tests
def draw_calibrator_panel(preview: np.ndarray, ctx: FrameContext, director: GestureDirector) -> np.ndarray:
    return attach_calibrator_sidebar(preview, ctx, director)
