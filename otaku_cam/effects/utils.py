"""Fast BGRA sprite compositing, macOS CJK font rendering, and background estimation utilities."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SERIF_FONT_CANDIDATES = (
    "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
)

SANS_FONT_CANDIDATES = (
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)


@lru_cache(maxsize=32)
def load_font(size: int, serif: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = SERIF_FONT_CANDIDATES if serif else SANS_FONT_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=64)
def render_text_sprite(
    text: str,
    font_size: int,
    fill_rgba: tuple[int, int, int, int] = (255, 255, 255, 255),
    stroke_rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
    stroke_width: int = 3,
    glow_rgba: tuple[int, int, int, int] | None = None,
    glow_radius: int = 8,
    serif: bool = False,
) -> np.ndarray:
    """Render crisp Japanese/Latin text into a cached BGRA uint8 sprite."""
    font = load_font(font_size, serif=serif)
    pad = max(12, stroke_width * 2 + (glow_radius * 2 if glow_rgba else 4))

    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    d_draw = ImageDraw.Draw(dummy)
    bbox = d_draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    w = max(8, bbox[2] - bbox[0] + pad * 2)
    h = max(8, bbox[3] - bbox[1] + pad * 2)
    ox = pad - bbox[0]
    oy = pad - bbox[1]

    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    if glow_rgba is not None and glow_radius > 0:
        glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        g_draw = ImageDraw.Draw(glow_layer)
        g_draw.text(
            (ox, oy),
            text,
            font=font,
            fill=glow_rgba,
            stroke_width=stroke_width + max(2, glow_radius // 2),
            stroke_fill=glow_rgba,
        )
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))
        canvas = Image.alpha_composite(canvas, glow_layer)

    draw = ImageDraw.Draw(canvas)
    draw.text(
        (ox, oy),
        text,
        font=font,
        fill=fill_rgba,
        stroke_width=stroke_width,
        stroke_fill=stroke_rgba,
    )

    rgba = np.array(canvas, dtype=np.uint8)
    # Convert RGBA -> BGRA for OpenCV compositing
    return rgba[:, :, [2, 1, 0, 3]].copy()


def alpha_blit(
    dst_bgr: np.ndarray,
    sprite_bgra: np.ndarray,
    center_xy: tuple[float, float],
    scale: float = 1.0,
    angle_deg: float = 0.0,
    opacity: float = 1.0,
) -> None:
    """Alpha-composite a BGRA sprite centered at center_xy onto dst_bgr in-place."""
    if opacity <= 0.01 or scale <= 0.02:
        return

    sh, sw = sprite_bgra.shape[:2]
    if abs(scale - 1.0) > 0.02:
        nw = max(2, int(round(sw * scale)))
        nh = max(2, int(round(sh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        spr = cv2.resize(sprite_bgra, (nw, nh), interpolation=interp)
    else:
        spr = sprite_bgra

    if abs(angle_deg) > 0.5:
        h0, w0 = spr.shape[:2]
        mat = cv2.getRotationMatrix2D((w0 * 0.5, h0 * 0.5), angle_deg, 1.0)
        cos_v = abs(mat[0, 0])
        sin_v = abs(mat[0, 1])
        nw = int(h0 * sin_v + w0 * cos_v)
        nh = int(h0 * cos_v + w0 * sin_v)
        mat[0, 2] += (nw * 0.5) - w0 * 0.5
        mat[1, 2] += (nh * 0.5) - h0 * 0.5
        spr = cv2.warpAffine(
            spr,
            mat,
            (nw, nh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

    sh, sw = spr.shape[:2]
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    x1, y1 = cx - sw // 2, cy - sh // 2
    x2, y2 = x1 + sw, y1 + sh

    fh, fw = dst_bgr.shape[:2]
    lx, ty = max(0, x1), max(0, y1)
    rx, by = min(fw, x2), min(fh, y2)
    if lx >= rx or ty >= by:
        return

    sub_spr = spr[ty - y1 : by - y1, lx - x1 : rx - x1]
    alpha = (sub_spr[:, :, 3:4].astype(np.float32) / 255.0) * float(np.clip(opacity, 0.0, 1.0))
    roi = dst_bgr[ty:by, lx:rx]
    roi[:] = np.clip(
        sub_spr[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)


def estimate_inpainted_background(bgr_frame: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
    """Create an instant room plate by downscaled Telea inpainting over the dilated silhouette."""
    h, w = bgr_frame.shape[:2]
    scale = 0.25
    sw, sh = max(64, int(w * scale)), max(36, int(h * scale))
    small_bgr = cv2.resize(bgr_frame, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize((person_mask > 0.20).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(small_mask, kernel, iterations=1)
    inpainted = cv2.inpaint(small_bgr, dilated, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    inpainted = cv2.GaussianBlur(inpainted, (5, 5), sigmaX=1.4)
    return cv2.resize(inpainted, (w, h), interpolation=cv2.INTER_CUBIC)
