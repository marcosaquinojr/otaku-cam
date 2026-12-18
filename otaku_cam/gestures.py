"""Anti-collision geometric gesture detectors, live telemetry hints, and calibration integration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .calibration import CalibrationManager
from .models import FaceInfo, FrameContext, HandInfo

MEME_IDS = (
    "domain_expansion",
    "anime_glasses",
    "kage_bunshin",
    "rasengan",
    "jojo_menacing",
    "absolute_cinema",
    "goku_teleport",
)
DISABLED_MEMES: set[str] = {"rasengan"}


@dataclass
class GestureMatch:
    meme_id: str
    confidence: float
    anchor_px: np.ndarray | None = None
    scale_px: float = 100.0


@dataclass
class GestureTelemetry:
    """Live per-meme diagnostic info displayed in the interactive Calibrator."""

    meme_id: str
    score: float            # 0.0 .. 1.0 live proximity/confidence
    matched: bool           # True when pose satisfies activation threshold
    hint: str               # Portuguese explanation of current status / what's missing
    is_custom: bool = False
    match: GestureMatch | None = None


def _eval_goku(hands: list[HandInfo], face: FaceInfo | None, tol: float) -> GestureTelemetry:
    if face is None:
        return GestureTelemetry("goku_teleport", 0.0, False, "Rosto nao detectado")
    if not hands:
        return GestureTelemetry("goku_teleport", 0.0, False, "Mostre 1 mao na testa")
    if len(hands) > 1:
        return GestureTelemetry("goku_teleport", 0.1, False, "Use apenas 1 mao na testa")

    hand = hands[0]
    pts = hand.pixel_points
    tips_mid = 0.5 * (pts[8] + pts[12])
    tip_gap = float(np.linalg.norm(pts[8] - pts[12])) / hand.palm_scale
    dx = abs(float(tips_mid[0] - face.forehead[0])) / face.width_px
    eye_y = min(float(face.left_eye[1]), float(face.right_eye[1]))

    if not (hand.index_extended and hand.middle_extended):
        return GestureTelemetry("goku_teleport", 0.15, False, "Estique indicador + medio")
    if hand.ring_extended or hand.pinky_extended:
        return GestureTelemetry("goku_teleport", 0.30, False, "Dobre anelar e mindinho")
    if tip_gap > 0.58 * tol:
        return GestureTelemetry("goku_teleport", 0.42, False, "Junte indicador e medio")

    within_y = (
        face.bbox_px[1] - 0.30 * face.height_px
        <= float(tips_mid[1])
        <= eye_y + 0.03 * face.height_px
    )
    if not within_y:
        prox = float(np.clip(0.65 - abs(float(tips_mid[1] - face.forehead[1])) / (face.height_px * 1.4), 0.2, 0.62))
        return GestureTelemetry("goku_teleport", prox, False, "Suba os 2 dedos ate a TESTA")
    if dx > 0.42 * tol:
        return GestureTelemetry("goku_teleport", 0.52, False, "Centralize os dedos na testa")

    score = float(np.clip(1.0 - 0.55 * dx - 0.35 * tip_gap, 0.68, 1.0))
    return GestureTelemetry(
        "goku_teleport",
        score,
        True,
        "OK! Segure na testa...",
        match=GestureMatch("goku_teleport", score, anchor_px=tips_mid, scale_px=face.width_px),
    )


def _eval_anime_glasses(hands: list[HandInfo], face: FaceInfo | None, tol: float) -> GestureTelemetry:
    if face is None:
        return GestureTelemetry("anime_glasses", 0.0, False, "Rosto nao detectado")
    if not hands:
        return GestureTelemetry("anime_glasses", 0.0, False, "1 dedo na ponte do nariz")
    if len(hands) > 1:
        return GestureTelemetry("anime_glasses", 0.05, False, "Use apenas 1 mao")

    hand = hands[0]
    pts = hand.pixel_points

    # Mode A: STRICTLY single index finger on nose bridge (middle/ring/pinky curled -> zero collision with Goku/Gojo!)
    dx = abs(float(pts[8][0] - face.nose_bridge[0])) / face.width_px
    dy = abs(float(pts[8][1] - face.nose_bridge[1])) / face.height_px
    dist_bridge = math.hypot(dx, dy)

    if hand.index_extended and not hand.ring_extended and not hand.pinky_extended:
        if hand.middle_extended:
            if dist_bridge < 0.35:
                return GestureTelemetry("anime_glasses", 0.45, False, "Dobre o dedo medio (so indicador)")
        else:
            wrist_below = float(hand.wrist[1]) > float(face.nose_bridge[1]) + 0.12 * face.height_px
            if dx <= 0.32 * tol and dy <= 0.22 * tol and wrist_below:
                score = float(np.clip(1.0 - 0.8 * (dx + dy), 0.70, 1.0))
                return GestureTelemetry(
                    "anime_glasses",
                    score,
                    True,
                    "OK! Empurrando oculos",
                    match=GestureMatch("anime_glasses", score, anchor_px=face.nose_bridge, scale_px=face.width_px),
                )
            prox = float(np.clip(0.75 - dist_bridge * 0.9, 0.15, 0.62))
            return GestureTelemetry("anime_glasses", prox, False, "Encoste indicador entre os olhos")

    # Mode B: Thumb + Index pinch at outer eye temple (middle/ring/pinky curled)
    pinch = float(np.linalg.norm(pts[4] - pts[8])) / hand.palm_scale
    if pinch <= 0.48 * tol and not hand.middle_extended and not hand.ring_extended and not hand.pinky_extended:
        pinch_pt = 0.5 * (pts[4] + pts[8])
        d_eye = min(
            float(np.linalg.norm(pinch_pt - face.left_eye)),
            float(np.linalg.norm(pinch_pt - face.right_eye)),
        ) / face.width_px
        if d_eye <= 0.28 * tol:
            return GestureTelemetry(
                "anime_glasses",
                0.86,
                True,
                "OK! Ajustando haste do oculos",
                match=GestureMatch("anime_glasses", 0.86, anchor_px=face.nose_bridge, scale_px=face.width_px),
            )

    return GestureTelemetry("anime_glasses", 0.10, False, "Apenas indicador na ponte do nariz")


def _eval_kage_bunshin(hands: list[HandInfo], tol: float) -> GestureTelemetry:
    if len(hands) < 2:
        return GestureTelemetry("kage_bunshin", 0.0, False, "Precisa das 2 maos em '+'")

    h1, h2 = hands[0], hands[1]
    for h in (h1, h2):
        if not (h.index_extended and h.middle_extended):
            return GestureTelemetry("kage_bunshin", 0.20, False, "Estique indicador+medio nas 2 maos")
        if h.ring_extended and h.pinky_extended:
            return GestureTelemetry("kage_bunshin", 0.25, False, "Dobre anelar e mindinho nas 2 maos")

    avg_scale = 0.5 * (h1.palm_scale + h2.palm_scale)
    c1 = 0.25 * (h1.pixel_points[8] + h1.pixel_points[12] + h1.pixel_points[6] + h1.pixel_points[10])
    c2 = 0.25 * (h2.pixel_points[8] + h2.pixel_points[12] + h2.pixel_points[6] + h2.pixel_points[10])
    dist = float(np.linalg.norm(c1 - c2)) / avg_scale

    v1 = h1.pixel_points[8] - h1.pixel_points[5]
    v2 = h2.pixel_points[8] - h2.pixel_points[5]
    cos_a = float(np.dot(v1, v2)) / max(1e-5, float(np.linalg.norm(v1) * np.linalg.norm(v2)))
    angle_deg = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))

    if dist > 1.48 * tol:
        prox = float(np.clip(0.85 - 0.25 * dist, 0.25, 0.60))
        return GestureTelemetry("kage_bunshin", prox, False, "Aproxime os dedos das 2 maos")
    if not (34.0 / tol <= angle_deg <= 152.0):
        return GestureTelemetry("kage_bunshin", 0.55, False, f"Cruze em '+' (angulo={angle_deg:.0f}g)")

    anchor = 0.5 * (c1 + c2)
    score = float(np.clip(1.12 - 0.32 * dist, 0.70, 1.0))
    return GestureTelemetry(
        "kage_bunshin",
        score,
        True,
        "OK! Selo Kage Bunshin (+)",
        match=GestureMatch("kage_bunshin", score, anchor_px=anchor, scale_px=avg_scale),
    )


def _eval_domain_expansion(hands: list[HandInfo], face: FaceInfo | None, tol: float) -> GestureTelemetry:
    if not hands:
        return GestureTelemetry("domain_expansion", 0.0, False, "Cruze indicador+medio (1 mao)")

    # Sukuna 2-hand shrine seal: parallel upright palms pressed together
    if len(hands) >= 2:
        h1, h2 = hands[0], hands[1]
        avg_scale = 0.5 * (h1.palm_scale + h2.palm_scale)
        palm_gap = float(np.linalg.norm(h1.palm_center - h2.palm_center)) / avg_scale
        mid_tip_gap = float(np.linalg.norm(h1.pixel_points[12] - h2.pixel_points[12])) / avg_scale
        v1 = h1.pixel_points[12] - h1.wrist
        v2 = h2.pixel_points[12] - h2.wrist
        cos_a = float(np.dot(v1, v2)) / max(1e-5, float(np.linalg.norm(v1) * np.linalg.norm(v2)))
        angle_deg = math.degrees(math.acos(float(np.clip(cos_a, -1.0, 1.0))))
        both_mid_up = (
            h1.middle_extended
            and h2.middle_extended
            and not h1.pinky_extended
            and not h2.pinky_extended
            and float(h1.wrist[1] - h1.pixel_points[12][1]) > 0.45 * h1.palm_scale
            and float(h2.wrist[1] - h2.pixel_points[12][1]) > 0.45 * h2.palm_scale
        )
        if palm_gap <= 1.15 * tol and mid_tip_gap <= 0.65 * tol and angle_deg <= 28.0 * tol and both_mid_up:
            anchor = 0.5 * (h1.palm_center + h2.palm_center)
            return GestureTelemetry(
                "domain_expansion",
                0.90,
                True,
                "OK! Selo Sukuna (2 maos)",
                match=GestureMatch("domain_expansion", 0.90, anchor_px=anchor, scale_px=avg_scale),
            )
        return GestureTelemetry("domain_expansion", 0.15, False, "Gojo usa 1 mao (ou junte palmas Sukuna)")

    # Gojo 1-hand seal: strictly len(hands) == 1 so 2-hand Kage Bunshin never misfires Gojo!
    hand = hands[0]
    pts = hand.pixel_points
    if not (hand.index_extended and hand.middle_extended):
        return GestureTelemetry("domain_expansion", 0.15, False, "Estique indicador e medio")
    if hand.ring_extended or hand.pinky_extended:
        return GestureTelemetry("domain_expansion", 0.28, False, "Dobre anelar e mindinho")
    if float(hand.wrist[1] - pts[8][1]) < 0.52 * hand.palm_scale:
        return GestureTelemetry("domain_expansion", 0.35, False, "Deixe a mao na vertical")

    if face is not None:
        tips_y = 0.5 * float(pts[8][1] + pts[12][1])
        if tips_y < float(face.nose_bridge[1]) + 0.12 * face.height_px:
            return GestureTelemetry("domain_expansion", 0.30, False, "Desca a mao p/ altura do queixo/peito")

    tip_gap = float(np.linalg.norm(pts[8] - pts[12])) / hand.palm_scale
    mcp_dx = float(pts[5][0] - pts[9][0])
    tip_dx = float(pts[8][0] - pts[12][0])
    crossed_x = (mcp_dx * tip_dx) <= 0.01 * (hand.palm_scale ** 2)

    if (crossed_x and tip_gap <= 0.68 * tol) or tip_gap <= 0.30 * tol:
        score = 0.94 if crossed_x else 0.80
        return GestureTelemetry(
            "domain_expansion",
            score,
            True,
            "OK! Selo Gojo (dedos cruzados)",
            match=GestureMatch("domain_expansion", score, anchor_px=hand.palm_center, scale_px=hand.palm_scale),
        )

    prox = float(np.clip(0.80 - tip_gap * 0.65, 0.25, 0.60))
    return GestureTelemetry("domain_expansion", prox, False, f"Cruze indicador sobre medio (gap={tip_gap:.2f})")


def _eval_absolute_cinema(hands: list[HandInfo], face: FaceInfo | None, width: int, tol: float) -> GestureTelemetry:
    if len(hands) < 2:
        return GestureTelemetry("absolute_cinema", 0.0, False, "Levante as 2 maos abertas")

    left_h, right_h = hands[0], hands[1]
    for h in (left_h, right_h):
        if h.four_finger_count < 3 or h.extended_count < 4:
            return GestureTelemetry("absolute_cinema", 0.25, False, "Abra todos os dedos nas 2 maos")
        tips_y = float(h.pixel_points[[8, 12, 16, 20], 1].mean())
        if float(h.wrist[1]) - tips_y < 0.34 * h.palm_scale:
            return GestureTelemetry("absolute_cinema", 0.40, False, "Aponte as 2 palmas p/ cima")
        if float(h.palm_center_norm[1]) > 0.80:
            return GestureTelemetry("absolute_cinema", 0.45, False, "Suba mais as 2 maos")

    sep_px = float(right_h.palm_center[0] - left_h.palm_center[0])
    min_sep = (1.15 / tol) * face.width_px if face is not None else 0.28 * width
    if sep_px < min_sep:
        return GestureTelemetry("absolute_cinema", 0.55, False, "Afaste as 2 maos nas laterais")

    if face is not None:
        if (
            abs(float(left_h.palm_center[0] - face.center[0])) < 0.38 * face.width_px
            or abs(float(right_h.palm_center[0] - face.center[0])) < 0.38 * face.width_px
        ):
            return GestureTelemetry("absolute_cinema", 0.55, False, "Deixe o rosto livre no meio")

    return GestureTelemetry(
        "absolute_cinema",
        0.93,
        True,
        "OK! Pose Absolute Cinema",
        match=GestureMatch("absolute_cinema", 0.93),
    )


def _eval_jojo_menacing(hands: list[HandInfo], face: FaceInfo | None, tol: float) -> GestureTelemetry:
    if face is None:
        return GestureTelemetry("jojo_menacing", 0.0, False, "Rosto nao detectado")
    if not hands:
        return GestureTelemetry("jojo_menacing", 0.0, False, "1 mao espalmada sobre/ao lado do rosto")
    if len(hands) > 1:
        return GestureTelemetry("jojo_menacing", 0.10, False, "Use 1 mao dramática no rosto (2 maos = Cinema)")

    hand = hands[0]
    if hand.four_finger_count < 4 and hand.extended_count < 4:
        return GestureTelemetry("jojo_menacing", 0.20, False, "Abra os dedos espalmados")

    pts = hand.pixel_points
    spread = float(np.linalg.norm(pts[8] - pts[20])) / hand.palm_scale
    dist_face = float(np.linalg.norm(hand.palm_center - face.center)) / face.width_px

    if spread < 0.86 / tol:
        return GestureTelemetry("jojo_menacing", 0.42, False, f"Espalme mais os dedos ({spread:.2f})")
    if dist_face > 0.74 * tol:
        prox = float(np.clip(0.85 - 0.45 * dist_face, 0.15, 0.58))
        return GestureTelemetry("jojo_menacing", prox, False, "Traga a mao espalmada p/ perto do rosto")

    score = float(np.clip(1.06 - 0.42 * dist_face, 0.72, 0.98))
    return GestureTelemetry(
        "jojo_menacing",
        score,
        True,
        "OK! Pose JoJo Menacing",
        match=GestureMatch("jojo_menacing", score, anchor_px=face.center, scale_px=face.width_px),
    )


def _is_fist(hand: HandInfo) -> bool:
    """Return True when fingers are curled tightly into the palm (used to dismiss Rasengan)."""
    pts = hand.pixel_points
    tip_dists = [float(np.linalg.norm(pts[idx] - hand.palm_center)) / hand.palm_scale for idx in (8, 12, 16, 20)]
    return hand.four_finger_count == 0 and float(np.mean(tip_dists)) < 0.56


def _rasengan_palm_orb_anchor(hand: HandInfo) -> np.ndarray:
    """Place the Rasengan right inside a cupped/open palm (between palm center and fingertips)."""
    pts = hand.pixel_points
    tips_mean = pts[[4, 8, 12, 16, 20]].mean(axis=0)
    up_offset = np.array([0.0, -0.18 * hand.palm_scale], dtype=np.float32)
    return (0.52 * hand.palm_center + 0.48 * tips_mean + up_offset).astype(np.float32)


def _eval_rasengan(hands: list[HandInfo], face: FaceInfo | None, already_active: bool, tol: float) -> GestureTelemetry:
    if not hands:
        return GestureTelemetry("rasengan", 0.0, False, "Concha na palma (ou 2 maos carregando)")

    # Sustain active Rasengan smoothly on any non-fist hand (close fist to dismiss!)
    if already_active:
        open_or_cupped = [h for h in hands if not _is_fist(h)]
        if open_or_cupped:
            chosen = max(open_or_cupped, key=lambda h: float(h.palm_center[1]))
            orb_anchor = _rasengan_palm_orb_anchor(chosen)
            return GestureTelemetry(
                "rasengan",
                0.93,
                True,
                "ATIVO! Mova a mao (feche o punho p/ apagar)",
                match=GestureMatch("rasengan", 0.93, anchor_px=orb_anchor, scale_px=chosen.palm_scale),
            )
        return GestureTelemetry("rasengan", 0.0, False, "Punho fechado -> dissipando")

    # Ignition Mode A: Classic 2-hand Naruto chakra charge (1 palm below + 2nd hand hovering above it)
    if len(hands) >= 2:
        low_h, high_h = sorted(hands[:2], key=lambda h: float(h.palm_center[1]), reverse=True)
        avg_scale = 0.5 * (low_h.palm_scale + high_h.palm_scale)
        gap = float(np.linalg.norm(low_h.palm_center - high_h.palm_center)) / avg_scale
        dy = float(low_h.palm_center[1] - high_h.palm_center[1]) / avg_scale
        if not _is_fist(low_h) and 0.48 <= gap <= 2.55 * tol and dy >= 0.22:
            orb_anchor = 0.58 * _rasengan_palm_orb_anchor(low_h) + 0.42 * high_h.palm_center
            return GestureTelemetry(
                "rasengan",
                0.95,
                True,
                "OK! Carregando Rasengan (2 maos)",
                match=GestureMatch("rasengan", 0.95, anchor_px=orb_anchor, scale_px=low_h.palm_scale),
            )
        return GestureTelemetry("rasengan", 0.25, False, "Coloque 1 mao acima da palma aberta")

    # Ignition Mode B: Single cupped or horizontal open palm below nose/cheek level (comfortable on laptop!)
    hand = hands[0]
    if _is_fist(hand):
        return GestureTelemetry("rasengan", 0.10, False, "Abra a palma em concha")

    pts = hand.pixel_points
    tip_dists = [float(np.linalg.norm(pts[idx] - hand.palm_center)) / hand.palm_scale for idx in (8, 12, 16, 20)]
    semi_open_fingers = sum(d >= 0.52 for d in tip_dists)
    if semi_open_fingers < 3:
        return GestureTelemetry("rasengan", 0.18, False, "Abra pelo menos 3-4 dedos em concha")

    if face is not None:
        # Keep below upper-face so it never collides with JoJo face pose or waving high
        below_upper_face = float(hand.palm_center[1]) > float(face.nose_bridge[1]) + 0.36 * face.height_px
        not_on_face = float(np.linalg.norm(hand.palm_center - face.center)) > 0.76 * face.width_px
        if not (below_upper_face and not_on_face):
            return GestureTelemetry("rasengan", 0.30, False, " Segure a palma na altura do peito")

    dx = abs(float(pts[12][0] - hand.wrist[0]))
    dy = abs(float(pts[12][1] - hand.wrist[1]))
    # Cupped toward camera foreshortens middle finger (tip-to-mcp < 0.82 * palm_scale), OR horizontal orientation
    cupped_forward = float(np.linalg.norm(pts[12] - pts[9])) < 0.82 * hand.palm_scale and hand.four_finger_count >= 2
    horizontal = (dy < 0.85 * tol * dx) or (float(pts[12][1]) >= float(hand.wrist[1]) - 0.22 * hand.palm_scale)

    if horizontal or cupped_forward:
        orb_anchor = _rasengan_palm_orb_anchor(hand)
        return GestureTelemetry(
            "rasengan",
            0.86,
            True,
            "OK! Palma em concha (Rasengan)",
            match=GestureMatch("rasengan", 0.86, anchor_px=orb_anchor, scale_px=hand.palm_scale),
        )

    return GestureTelemetry("rasengan", 0.42, False, "Incline/conche a palma (ou 2a mao acima)")


# Backwards-compatible helper functions used by unit tests
def detect_goku_forehead(hands: list[HandInfo], face: FaceInfo | None) -> GestureMatch | None:
    t = _eval_goku(hands, face, 1.0)
    return t.match if t.matched else None


def detect_anime_glasses(hands: list[HandInfo], face: FaceInfo | None) -> GestureMatch | None:
    t = _eval_anime_glasses(hands, face, 1.0)
    return t.match if t.matched else None


def detect_absolute_cinema(hands: list[HandInfo], face: FaceInfo | None, width: int) -> GestureMatch | None:
    t = _eval_absolute_cinema(hands, face, width, 1.0)
    return t.match if t.matched else None


def detect_kage_bunshin(hands: list[HandInfo]) -> GestureMatch | None:
    t = _eval_kage_bunshin(hands, 1.0)
    return t.match if t.matched else None


def detect_domain_expansion(hands: list[HandInfo], face: FaceInfo | None) -> GestureMatch | None:
    t = _eval_domain_expansion(hands, face, 1.0)
    return t.match if t.matched else None


def detect_jojo_menacing(hands: list[HandInfo], face: FaceInfo | None) -> GestureMatch | None:
    t = _eval_jojo_menacing(hands, face, 1.0)
    return t.match if t.matched else None


def detect_rasengan(hands: list[HandInfo], face: FaceInfo | None, already_active: bool) -> GestureMatch | None:
    t = _eval_rasengan(hands, face, already_active, 1.0)
    return t.match if t.matched else None


def evaluate_all_gestures(
    ctx: FrameContext,
    calibration: CalibrationManager | None = None,
    rasengan_active: bool = False,
) -> dict[str, GestureTelemetry]:
    """Evaluate all 7 memes simultaneously for anti-collision arbitration and live Calibrator bars."""
    tol = calibration.tolerance if calibration is not None else 1.0
    hands, face = ctx.hands, ctx.face

    telemetry: dict[str, GestureTelemetry] = {
        "domain_expansion": _eval_domain_expansion(hands, face, tol),
        "anime_glasses": _eval_anime_glasses(hands, face, tol),
        "kage_bunshin": _eval_kage_bunshin(hands, tol),
        "rasengan": _eval_rasengan(hands, face, rasengan_active, tol),
        "jojo_menacing": _eval_jojo_menacing(hands, face, tol),
        "absolute_cinema": _eval_absolute_cinema(hands, face, ctx.width, tol),
        "goku_teleport": _eval_goku(hands, face, tol),
    }

    # Overlay user-recorded custom pose calibration scores if present
    if calibration is not None and calibration.custom_poses and hands:
        custom_scores = calibration.match_custom_poses(hands, face)
        default_anchor = hands[0].palm_center
        default_scale = hands[0].palm_scale
        for meme_id, c_score in custom_scores.items():
            cur = telemetry.get(meme_id)
            if cur is None:
                continue
            if c_score >= 0.74 and c_score >= cur.score:
                anchor = cur.match.anchor_px if (cur.match and cur.match.anchor_px is not None) else default_anchor
                scale = cur.match.scale_px if cur.match else default_scale
                telemetry[meme_id] = GestureTelemetry(
                    meme_id=meme_id,
                    score=c_score,
                    matched=True,
                    hint=f"OK! Pose gravada ({c_score:.0%})",
                    is_custom=True,
                    match=GestureMatch(meme_id, c_score, anchor_px=anchor, scale_px=scale),
                )
            elif c_score > cur.score:
                telemetry[meme_id] = GestureTelemetry(
                    meme_id=meme_id,
                    score=c_score,
                    matched=False,
                    hint=f"Pose gravada ({c_score:.0%}) - aproxime mais",
                    is_custom=True,
                )

    return telemetry


ACTIVATION_FRAMES: dict[str, int] = {
    "goku_teleport": 10,     # ~0.35s deliberate hold on forehead
    "kage_bunshin": 5,
    "domain_expansion": 6,
    "anime_glasses": 6,      # prevents accidental trigger when passing hand toward forehead
    "absolute_cinema": 5,
    "jojo_menacing": 7,      # deliberate dramatic face pose
    "rasengan": 7,           # deliberate chakra hold
}

LINGER_SECONDS: dict[str, float] = {
    "domain_expansion": 3.4,
    "kage_bunshin": 3.8,
    "anime_glasses": 2.3,
    "jojo_menacing": 1.8,
    "absolute_cinema": 1.1,
    "rasengan": 0.95,
    "goku_teleport": 0.0,
}


class GestureDirector:
    """Arbitrates gesture detection, hysteresis, practice mode, calibration, and Goku toggle."""

    def __init__(self, calibration: CalibrationManager | None = None) -> None:
        self.calibration = calibration or CalibrationManager()
        self.practice_mode: bool = False  # When True, calibrator updates bars without firing effects

        self.active_meme: str | None = None
        self.active_since: float = 0.0
        self.last_seen_at: float = 0.0
        self.last_match: GestureMatch | None = None
        self.last_telemetry: dict[str, GestureTelemetry] = {}

        self.candidate_id: str | None = None
        self.candidate_frames: int = 0

        self.goku_vanished: bool = False
        self.goku_transition_at: float = -999.0
        self._goku_cooldown_until: float = 0.0

    def required_frames(self, meme_id: str) -> int:
        base = ACTIVATION_FRAMES.get(meme_id, 6)
        return max(2, int(round(base * self.calibration.hold_multiplier)))

    def reset(self, now: float = 0.0) -> None:
        if self.goku_vanished:
            self.goku_vanished = False
            self.goku_transition_at = now
        self.active_meme = None
        self.last_match = None
        self.candidate_id = None
        self.candidate_frames = 0

    def trigger_manual(self, meme_id: str, now: float, duration: float = 4.2) -> str | None:
        if meme_id == "goku_teleport":
            self.goku_vanished = not self.goku_vanished
            self.goku_transition_at = now
            self._goku_cooldown_until = now + 0.9
            self.active_meme = None
            return "goku_teleport"

        self.active_meme = meme_id
        self.active_since = now
        self.last_seen_at = now + max(0.0, duration - LINGER_SECONDS.get(meme_id, 1.0))
        self.last_match = GestureMatch(meme_id, 1.0)
        return meme_id

    def update(self, ctx: FrameContext) -> tuple[str | None, GestureMatch | None, str | None]:
        now = ctx.now

        # If currently recording a custom user gesture, feed samples and pause firing
        if self.calibration.recording_meme_id is not None:
            saved = self.calibration.feed_recording(ctx.hands, ctx.face, now)
            if saved is not None:
                print(f"[Calibrador] Pose personalizada salva para: {saved}!")
            self.last_telemetry = evaluate_all_gestures(ctx, self.calibration, rasengan_active=False)
            return None, None, None

        rasengan_active = (self.active_meme == "rasengan") and not self.practice_mode
        telemetry = evaluate_all_gestures(ctx, self.calibration, rasengan_active=rasengan_active)
        self.last_telemetry = telemetry

        # Pick best matching gesture by priority + confidence
        goku_t = telemetry["goku_teleport"]
        if goku_t.matched and now >= self._goku_cooldown_until:
            if self.candidate_id == "goku_teleport":
                self.candidate_frames += 1
            else:
                self.candidate_id = "goku_teleport"
                self.candidate_frames = 1

            if not self.practice_mode and self.candidate_frames >= self.required_frames("goku_teleport"):
                self.goku_vanished = not self.goku_vanished
                self.goku_transition_at = now
                self._goku_cooldown_until = now + 1.25
                self.candidate_id = None
                self.candidate_frames = 0
                self.active_meme = None
                return None, goku_t.match, "goku_teleport"
            return self.active_meme, self.last_match, None

        if self.goku_vanished and not self.practice_mode:
            if not goku_t.matched and self.candidate_id == "goku_teleport":
                self.candidate_id = None
                self.candidate_frames = 0
            return None, None, None

        # Among non-Goku matched gestures, choose highest score (breaking ties by explicit specificity)
        priority_order = (
            "kage_bunshin",
            "absolute_cinema",
            "anime_glasses",
            "domain_expansion",
            "jojo_menacing",
            "rasengan",
        )
        matched_items = [
            (mid, telemetry[mid])
            for mid in priority_order
            if mid not in DISABLED_MEMES and telemetry[mid].matched and telemetry[mid].match is not None
        ]
        # Prefer custom-calibrated match or noticeably higher confidence; otherwise respect specificity order
        winner: GestureMatch | None = None
        if matched_items:
            best_mid, best_tel = max(
                matched_items,
                key=lambda item: (1.08 if item[1].is_custom else 1.0) * item[1].score
                - 0.015 * priority_order.index(item[0]),
            )
            winner = best_tel.match

        sfx_to_play: str | None = None
        if winner is not None:
            if not self.practice_mode and self.active_meme == winner.meme_id:
                self.last_seen_at = now
                self.last_match = winner
                self.candidate_id = winner.meme_id
                self.candidate_frames = self.required_frames(winner.meme_id)
            else:
                if winner.meme_id == self.candidate_id:
                    self.candidate_frames += 1
                else:
                    self.candidate_id = winner.meme_id
                    self.candidate_frames = 1

                if not self.practice_mode and self.candidate_frames >= self.required_frames(winner.meme_id):
                    self.active_meme = winner.meme_id
                    self.active_since = now
                    self.last_seen_at = now
                    self.last_match = winner
                    sfx_to_play = winner.meme_id
        else:
            self.candidate_id = None
            self.candidate_frames = 0

        if self.practice_mode:
            self.active_meme = None
            self.last_match = None
            return None, None, None

        if self.active_meme is not None:
            linger = LINGER_SECONDS.get(self.active_meme, 1.0)
            if (now - self.last_seen_at) > linger:
                self.active_meme = None
                self.last_match = None

        return self.active_meme, self.last_match, sfx_to_play
