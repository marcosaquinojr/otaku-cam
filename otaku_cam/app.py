"""Main webcam loop, OBS Virtual Camera output, interactive Calibrator [K], SFX [M] & Music [N]."""

from __future__ import annotations

import argparse
import platform
import time

import cv2
import numpy as np

from .audio import SfxPlayer
from .calibration import CalibrationManager
from .calibrator_ui import HAND_CONNECTIONS, SIDEBAR_WIDTH, attach_calibrator_sidebar, draw_calibrator_panel, draw_target_zones_and_hands
from .effects import OtakuEffectsEngine
from .gestures import GestureDirector
from .models import FrameContext
from .tracker import OtakuTracker

WINDOW_NAME = "OtakuCam - Preview Local"

MEME_CHEATSHEET: tuple[tuple[str, str], ...] = (
    ("1  Dominio (JJK)", "1 mao: indicador+medio CRUZADOS no peito"),
    ("2  Oculos Anime", "1 mao: SO indicador na ponte do nariz"),
    ("3  Kage Bunshin", "2 maos cruzando indicador+medio em '+'"),
    ("5  JoJo Menacing", "1 mao aberta espalmada perto do rosto"),
    ("6  Absolute Cinema", "2 maos abertas levantadas nas laterais"),
    ("7  Teletransporte Goku", "1 mao: indicador+medio juntos na TESTA"),
)

MEME_LABELS: dict[str, str] = {
    "domain_expansion": "1: EXPANSAO DE DOMINIO (JJK)",
    "anime_glasses": "2: OCULOS DE ANIME",
    "kage_bunshin": "3: KAGE BUNSHIN (CLONES)",
    "rasengan": "4: RASENGAN",
    "jojo_menacing": "5: JOJO MENACING",
    "absolute_cinema": "6: ABSOLUTE CINEMA",
    "goku_teleport": "7: TELETRANSPORTE GOKU",
}

HOTKEY_MEMES: dict[int, str] = {
    ord("1"): "domain_expansion",
    ord("2"): "anime_glasses",
    ord("3"): "kage_bunshin",
    ord("5"): "jojo_menacing",
    ord("6"): "absolute_cinema",
    ord("7"): "goku_teleport",
}


def detect_preferred_camera_index() -> int:
    """
    On macOS, OpenCV's CAP_AVFOUNDATION uses AVCaptureDevice (excluding CMIO virtual
    camera extensions like OBS Virtual Camera, placing the built-in MacBook camera at 0).
    Probe OpenCV directly starting from 0 and pick the first camera delivering live frames.
    """
    for idx in (0, 1, 2):
        cap = (
            cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if platform.system() == "Darwin"
            else cv2.VideoCapture(idx)
        )
        if not cap.isOpened():
            cap.release()
            continue
        got_frame = False
        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                got_frame = True
                break
            time.sleep(0.03)
        cap.release()
        if got_frame:
            return idx
    return 0


def open_webcam(index: int, capture_width: int = 1280, capture_height: int = 720) -> cv2.VideoCapture:
    if platform.system() == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Não foi possível abrir a webcam no índice {index}. "
            "Verifique as permissões de câmera ou tente --camera 0 / --camera 1."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    for _ in range(35):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
        time.sleep(0.04)

    cap.release()
    raise RuntimeError(f"A webcam {index} abriu, mas não entregou frames.")


def open_virtual_cam(width: int, height: int, fps: float, required: bool = False):
    try:
        import pyvirtualcam

        cam = pyvirtualcam.Camera(
            width=width,
            height=height,
            fps=fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
        )
        print(f"[OtakuCam] Câmera virtual ativa: {cam.device} ({width}x{height} @ {fps:g} FPS)")
        return cam
    except Exception as exc:
        msg = (
            f"Câmera virtual indisponível ({exc}). "
            "Para enviar direto ao Meet/Zoom/Teams/Discord, tenha o driver OBS Virtual Camera instalado."
        )
        if required:
            raise RuntimeError(msg) from exc
        print(f"[OtakuCam] {msg}\n[OtakuCam] Rodando em modo Preview Local (pressione H p/ limpar o HUD).")
        return None


def build_local_preview(
    clean_output: np.ndarray,
    ctx: FrameContext,
    director: GestureDirector,
    active_meme: str | None,
    sfx_muted: bool,
    music_muted: bool,
    has_vcam: bool,
    fps: float,
    bg_countdown: float | None,
    show_hud: bool,
    show_markers: bool,
    show_calibrator: bool = False,
    show_cheatsheet: bool = False,
    topmost: bool = False,
) -> np.ndarray:
    """
    Build local preview canvas placing Calibrator / Cheat-sheet / Status OUTSIDE the camera frame
    so panels NEVER cover the user's webcam view.
    """
    cam_view = clean_output.copy()
    h, w = cam_view.shape[:2]

    if bg_countdown is not None:
        bar = np.full((44, w, 3), (20, 22, 30), dtype=np.uint8)
        msg = f"SAIA DO QUADRO: capturando fundo limpo em {bg_countdown:0.1f}s..."
        cv2.putText(bar, msg, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (0, 225, 255), 2, cv2.LINE_AA)
        cam_view = np.vstack((bar, cam_view))
        h = cam_view.shape[0]

    # When Calibrator [K] is active, attach the dedicated right-hand sidebar (camera stays 100% uncovered!)
    if show_calibrator and show_hud:
        composite = attach_calibrator_sidebar(
            cam_view,
            ctx,
            director,
            sfx_muted=sfx_muted,
            music_muted=music_muted,
            show_markers=show_markers,
        )
    else:
        if show_markers:
            draw_target_zones_and_hands(cam_view, ctx, show_zones=False)

        if show_cheatsheet and show_hud:
            side = np.full((h, SIDEBAR_WIDTH, 3), (18, 20, 28), dtype=np.uint8)
            cv2.line(side, (0, 0), (0, h), (85, 195, 255), 2)
            cv2.putText(
                side,
                "COLA DE GESTOS  [C: fechar | K: Calibrador]",
                (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (85, 220, 255),
                1,
                cv2.LINE_AA,
            )
            for idx, (title, how) in enumerate(MEME_CHEATSHEET):
                yy = 62 + idx * 56
                cv2.putText(side, title, (14, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 255, 170), 1, cv2.LINE_AA)
                cv2.putText(side, how, (18, yy + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (215, 222, 235), 1, cv2.LINE_AA)
            composite = np.hstack((cam_view, side))
        else:
            composite = cam_view

    if not show_hud:
        return composite

    # Attach slim bottom status footer BELOW the video (never overlapping the camera!)
    total_w = composite.shape[1]
    footer = np.full((48, total_w, 3), (15, 17, 23), dtype=np.uint8)
    cv2.line(footer, (0, 0), (total_w, 0), (45, 52, 66), 1)

    if director.practice_mode:
        cand = MEME_LABELS.get(director.candidate_id or "", "nenhum")
        status_txt = f"MODO TREINO [P] (nao envia pro Teams) | Detectando: {cand}"
        status_col = (75, 225, 255)
    elif director.goku_vanished:
        status_txt = "TELETRANSPORTADO (2 dedos na testa ou R para voltar)"
        status_col = (80, 220, 255)
    elif active_meme is not None:
        status_txt = f"ATIVO -> {MEME_LABELS.get(active_meme, active_meme)}"
        status_col = (110, 255, 150)
    else:
        status_txt = f"PRONTO (maos: {len(ctx.hands)}) | K: Calibrador Lateral | 1-7: Testar | R: Reset"
        status_col = (230, 235, 240)

    cv2.putText(footer, status_txt, (14, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, status_col, 1, cv2.LINE_AA)

    sfx_label = "SFX:OFF[M]" if sfx_muted else "SFX:ON[M]"
    mus_label = "MUSICA:OFF[N]" if music_muted else "MUSICA:ON[N]"
    cal_label = "CALIB:ON[K]" if show_calibrator else "CALIB[K]"
    mrk_label = "GUIAS:ON[D]" if show_markers else "GUIAS:OFF[D]"
    pin_label = "TOPO:ON[T]" if topmost else "TOPO[T]"
    vcam_label = "VCAM:ON" if has_vcam else "VCAM:OFF"
    sub_line = f"{sfx_label} | {mus_label} | {cal_label} | {mrk_label} | P:Treino | G:Gravar | {pin_label} | C:Cola | V:Espelho | {vcam_label} | {fps:0.0f}FPS"
    cv2.putText(footer, sub_line, (14, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 188, 205), 1, cv2.LINE_AA)

    return np.vstack((composite, footer))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OtakuCam — Memes e jutsus por hand-tracking na webcam.")
    parser.add_argument("--camera", type=int, default=None, help="Índice da webcam física (auto-detecta se omitido)")
    parser.add_argument("--width", type=int, default=960, help="Largura de saída (padrão: 960)")
    parser.add_argument("--height", type=int, default=540, help="Altura de saída (padrão: 540)")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS alvo da câmera virtual (padrão: 30)")
    parser.add_argument("--no-mirror", action="store_true", help="Desativa espelhamento horizontal")
    parser.add_argument(
        "--sfx",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Liga/desliga efeitos sonoros curtos no início (padrão: desligado; tecla M alterna)",
    )
    parser.add_argument(
        "--music",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Liga/desliga músicas dos efeitos no início (padrão: desligado; tecla N alterna)",
    )
    parser.add_argument("--calibrator", action="store_true", help="Já abre com o Calibrador Visual [K] ligado")
    parser.add_argument(
        "--virtual-camera",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Força (--virtual-camera) ou desativa (--no-virtual-camera) a OBS Virtual Camera",
    )
    parser.add_argument("--clean-preview", action="store_true", help="Inicia o preview local sem HUD")
    parser.add_argument("--self-test", action="store_true", help="Executa validação headless de todos os efeitos e sai")
    return parser.parse_args(argv)


def run_self_test() -> int:
    """Headless verification of tracker, SFX + Music synthesis, Calibrator, and all 7 visual effects."""
    print("[SelfTest] Inicializando tracker, áudio (SFX + Música), calibrador e engine visual...")
    tracker = OtakuTracker()
    sfx = SfxPlayer(muted=True, music_muted=True, enabled=False)
    engine = OtakuEffectsEngine()
    engine.warmup(540, 960)
    director = GestureDirector()

    dummy = np.full((540, 960, 3), (65, 58, 52), dtype=np.uint8)
    cv2.circle(dummy, (480, 220), 85, (190, 200, 215), -1)

    try:
        ctx = tracker.process(dummy)
        assert ctx.width == 960 and ctx.height == 540
        assert len(sfx.paths) == 7 and len(sfx.music_paths) == 7

        director.update(ctx)
        preview_test = dummy.copy()
        draw_calibrator_panel(preview_test, ctx, director)

        for idx, meme_id in enumerate(MEME_LABELS, start=1):
            t_now = ctx.now + idx * 1.0
            ctx.now = t_now
            director.trigger_manual(meme_id, t_now)
            out = engine.render(ctx, director, director.active_meme, director.last_match)
            assert out.shape == dummy.shape and out.dtype == np.uint8, f"Falha no efeito {meme_id}"
            print(f"  [OK] Efeito + Música prontos: {meme_id}")

        ctx.now += 2.0
        director.trigger_manual("goku_teleport", ctx.now)
        out = engine.render(ctx, director, director.active_meme, director.last_match)
        assert out.shape == dummy.shape
        print("[SelfTest] Pipeline completo validado com sucesso!")
        return 0
    finally:
        sfx.close()
        tracker.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    cam_index = args.camera if args.camera is not None else detect_preferred_camera_index()
    print(f"[OtakuCam] Abrindo webcam índice {cam_index}...")

    tracker = OtakuTracker()
    sfx = SfxPlayer(muted=not args.sfx, music_muted=not args.music, enabled=True)
    engine = OtakuEffectsEngine()
    engine.warmup(args.height, args.width)
    calibration = CalibrationManager()
    director = GestureDirector(calibration=calibration)

    cap = open_webcam(cam_index)
    vcam = None
    if args.virtual_camera is not False:
        vcam = open_virtual_cam(
            args.width,
            args.height,
            args.fps,
            required=(args.virtual_camera is True),
        )

    show_hud = not args.clean_preview
    show_calibrator = bool(args.calibrator) and not args.clean_preview
    show_cheatsheet = (not args.clean_preview) and (not show_calibrator)
    show_markers = show_calibrator  # thin finger/zone guides when calibrator starts; toggleable with D
    topmost = False
    flip_vcam = False
    window_initialized = False
    last_win_size: tuple[int, int] = (0, 0)

    background_plate: np.ndarray | None = None
    bg_capture_started: float | None = None
    bg_samples: list[np.ndarray] = []

    fps_ema = args.fps
    last_loop_t = time.monotonic()

    print(
        "\n[OtakuCam] Atalhos na janela de preview:\n"
        "  K    : Abrir / Fechar CALIBRADOR AO VIVO (mostra barras, dedos e dicas!)\n"
        "  P    : Modo Treino (testa poses no calibrador sem enviar efeito pro Teams)\n"
        "  - / =: Ajustar sensibilidade (Estrito / Padrão / Sensível)\n"
        "  G    : Gravar SEU jeito de fazer um gesto (aperte G e depois 1..7)\n"
        "  X    : Limpar poses gravadas\n"
        "  M    : Ativar / Desativar SFX (efeitos curtos)\n"
        "  N    : Ativar / Desativar MÚSICA dos efeitos\n"
        "  1..7 : Disparar meme manualmente\n"
        "  R / 0: Resetar efeito / Parar música / Reaparecer do teletransporte\n"
        "  B    : Capturar fundo vazio (3s) para o Teletransporte do Goku\n"
        "  C    : Mostrar / Ocultar Cola de Gestos\n"
        "  T    : Fixar preview no topo\n"
        "  V    : Espelhar Virtual Cam\n"
        "  H    : Ocultar todo o HUD local\n"
        "  Q/ESC: Sair\n"
    )

    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                continue

            if not args.no_mirror:
                raw = cv2.flip(raw, 1)
            if raw.shape[1] != args.width or raw.shape[0] != args.height:
                raw = cv2.resize(raw, (args.width, args.height), interpolation=cv2.INTER_LINEAR)

            now = time.monotonic()
            inst_fps = 1.0 / max(1e-4, now - last_loop_t)
            fps_ema = 0.88 * fps_ema + 0.12 * inst_fps
            last_loop_t = now

            bg_countdown: float | None = None
            if bg_capture_started is not None:
                elapsed = now - bg_capture_started
                bg_countdown = max(0.0, 3.0 - elapsed)
                if elapsed >= 2.3:
                    bg_samples.append(raw.copy())
                if elapsed >= 3.0:
                    if bg_samples:
                        background_plate = np.median(np.stack(bg_samples[-12:], axis=0), axis=0).astype(np.uint8)
                    else:
                        background_plate = raw.copy()
                    bg_samples.clear()
                    bg_capture_started = None
                    bg_countdown = None
                    engine.clear_auto_background()
                    print("[OtakuCam] Fundo limpo capturado com sucesso!")

            ctx = tracker.process(raw, background=background_plate)
            active_meme, match, sfx_id = director.update(ctx)
            if sfx_id is not None:
                sfx.play(sfx_id)

            # Keep theme music synced (loops while active, stops immediately when effect ends)
            sfx.sync_active_effect(active_meme, director.goku_vanished)

            # CLEAN output frame (sent to OBS Virtual Camera for Meet / Zoom / Teams / Discord)
            clean_output = engine.render(ctx, director, active_meme, match)
            if vcam is not None:
                vcam_frame = cv2.flip(clean_output, 1) if flip_vcam else clean_output
                vcam.send(np.ascontiguousarray(vcam_frame))

            # Local preview window: places Calibrator & status in dedicated side/bottom panels OUTSIDE the camera!
            if show_hud or show_calibrator or show_markers or show_cheatsheet or bg_countdown is not None:
                preview = build_local_preview(
                    clean_output,
                    ctx,
                    director,
                    active_meme,
                    sfx_muted=sfx.muted,
                    music_muted=sfx.music_muted,
                    has_vcam=(vcam is not None),
                    fps=fps_ema,
                    bg_countdown=bg_countdown,
                    show_hud=show_hud,
                    show_markers=show_markers,
                    show_calibrator=show_calibrator,
                    show_cheatsheet=show_cheatsheet,
                    topmost=topmost,
                )
            else:
                preview = clean_output

            ph, pw = preview.shape[:2]
            if not window_initialized:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, pw, ph)
                last_win_size = (pw, ph)
                try:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
                    cv2.imshow(WINDOW_NAME, preview)
                    cv2.waitKey(1)
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 0)
                except Exception:
                    pass
                window_initialized = True
            elif (pw, ph) != last_win_size:
                cv2.resizeWindow(WINDOW_NAME, pw, ph)
                last_win_size = (pw, ph)

            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key in (ord("m"), ord("M")):
                is_muted = sfx.toggle_mute()
                print(f"[Audio] SFX: {'DESATIVADO' if is_muted else 'ATIVADO'}")
            elif key in (ord("n"), ord("N")):
                is_mus_muted = sfx.toggle_music()
                print(f"[Audio] Música dos efeitos: {'DESATIVADA' if is_mus_muted else 'ATIVADA'}")
            elif key in (ord("k"), ord("K")):
                show_calibrator = not show_calibrator
                if show_calibrator:
                    show_hud = True
                    show_cheatsheet = False
                    show_markers = True
            elif key in (ord("p"), ord("P")):
                director.practice_mode = not director.practice_mode
                if director.practice_mode:
                    sfx.stop_music()
                print(f"[Calibrador] Modo Treino: {'ATIVADO (não dispara pro Teams)' if director.practice_mode else 'DESATIVADO'}")
            elif key in (ord("-"), ord("["), ord("_")):
                lbl = calibration.cycle_sensitivity(-1)
                print(f"[Calibrador] Sensibilidade: {lbl}")
            elif key in (ord("="), ord("+"), ord("]")):
                lbl = calibration.cycle_sensitivity(+1)
                print(f"[Calibrador] Sensibilidade: {lbl}")
            elif key in (ord("g"), ord("G")):
                show_calibrator = True
                show_hud = True
                calibration.start_slot_selection()
                if calibration.awaiting_slot_selection:
                    print("[Calibrador] Pressione 1..7 para escolher qual gesto gravar...")
            elif key in (ord("x"), ord("X")):
                calibration.clear_custom_poses()
                print("[Calibrador] Poses gravadas removidas (padrão de fábrica).")
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
            elif key in (ord("c"), ord("C"), ord("?")):
                show_cheatsheet = not show_cheatsheet
                if show_cheatsheet:
                    show_calibrator = False
                    show_hud = True
            elif key in (ord("t"), ord("T")):
                topmost = not topmost
                try:
                    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1 if topmost else 0)
                except Exception:
                    pass
            elif key in (ord("d"), ord("D")):
                show_markers = not show_markers
            elif key in (ord("v"), ord("V")):
                flip_vcam = not flip_vcam
                print(f"[OtakuCam] Espelhamento extra da Virtual Cam: {'ATIVADO' if flip_vcam else 'PADRAO'}")
            elif key in (ord("r"), ord("R"), ord("0")):
                director.reset(ctx.now)
                sfx.stop_music()
            elif key in (ord("b"), ord("B"), ord(" ")):
                director.reset(ctx.now)
                sfx.stop_music()
                bg_capture_started = time.monotonic()
                bg_samples.clear()
                print("[OtakuCam] Saia do enquadramento por 3 segundos para capturar o fundo...")
            elif key in HOTKEY_MEMES:
                chosen_meme = HOTKEY_MEMES[key]
                if calibration.awaiting_slot_selection:
                    director.reset(ctx.now)
                    sfx.stop_music()
                    calibration.begin_recording(chosen_meme, ctx.now, duration=1.8)
                    print(f"[Calibrador] Gravando pose para {chosen_meme} por 1.8s — segure o gesto!")
                else:
                    triggered_sfx = director.trigger_manual(chosen_meme, ctx.now)
                    if triggered_sfx is not None:
                        sfx.play(triggered_sfx)

            if vcam is not None:
                vcam.sleep_until_next_frame()
    finally:
        if vcam is not None:
            vcam.close()
        cap.release()
        cv2.destroyAllWindows()
        sfx.close()
        tracker.close()

    return 0
