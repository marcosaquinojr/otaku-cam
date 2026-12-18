"""Dual-channel non-blocking Audio Engine: SFX [M] + Theme Music [N] with independent mute toggles."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SFX_DIR = PROJECT_ROOT / "assets" / "sfx"
DEFAULT_MUSIC_DIR = PROJECT_ROOT / "assets" / "music"
SAMPLE_RATE = 44100


def _write_stereo_wav(path: Path, samples: np.ndarray, volume: float = 0.72) -> None:
    """Write float32 mono or stereo array to 16-bit stereo WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max(1e-4, float(np.max(np.abs(samples))))
    normed = np.clip((samples / peak) * volume, -1.0, 1.0)
    stereo = np.column_stack((normed, normed)) if normed.ndim == 1 else normed
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# ======================================================================
# Short punchy SFX synthesizers (< 1.3s)
# ======================================================================
def _synth_goku_teleport() -> np.ndarray:
    dur = 0.26
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    freq = 2600.0 * np.exp(-14.0 * t) + 3400.0 * np.exp(-((t - 0.11) ** 2) / 0.0012) + 260.0
    phase = 2.0 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    ring = np.sin(2.0 * np.pi * 92.0 * t)
    env = np.exp(-9.5 * t) * np.minimum(1.0, t / 0.006)
    return (0.72 * np.sin(phase) + 0.28 * np.sin(phase * 1.5) * ring) * env


def _synth_anime_glasses() -> np.ndarray:
    dur = 0.65
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    sweep_f = np.linspace(1500.0, 4800.0, t.size)
    sweep = np.sin(2.0 * np.pi * np.cumsum(sweep_f) / SAMPLE_RATE) * np.exp(-24.0 * t)
    chime = (
        0.50 * np.sin(2.0 * np.pi * 2637.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 3520.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 5274.0 * t)
    ) * np.exp(-5.2 * t)
    return (0.45 * sweep + 0.65 * chime) * np.minimum(1.0, t / 0.005)


def _synth_kage_bunshin() -> np.ndarray:
    dur = 0.62
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    clack = np.sin(2.0 * np.pi * 1150.0 * t) * np.exp(-65.0 * t)
    t2 = np.maximum(0.0, t - 0.11)
    active = (t >= 0.11).astype(np.float32)
    noise = rng.normal(0.0, 1.0, t.size).astype(np.float32)
    whoosh = np.convolve(noise, np.ones(18, dtype=np.float32) / 18.0, mode="same") * np.exp(-7.5 * t2) * active
    thump_f = 155.0 * np.exp(-14.0 * t2) + 48.0
    thump = np.sin(2.0 * np.pi * np.cumsum(thump_f) / SAMPLE_RATE) * np.exp(-11.0 * t2) * active
    return 0.45 * clack + 0.70 * thump + 0.55 * whoosh


def _synth_rasengan() -> np.ndarray:
    dur = 0.95
    rng = np.random.default_rng(77)
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    lfo = 1.0 + 0.25 * np.sin(2.0 * np.pi * 19.0 * t)
    base_f = (210.0 + 360.0 * (1.0 - np.exp(-3.5 * t))) * lfo
    phase = 2.0 * np.pi * np.cumsum(base_f) / SAMPLE_RATE
    turbine = 0.55 * np.sin(phase) + 0.30 * np.sin(2.02 * phase)
    wind = np.convolve(rng.normal(0.0, 1.0, t.size), np.ones(12) / 12.0, mode="same")
    env = np.minimum(1.0, t / 0.06) * np.exp(-2.1 * np.maximum(0.0, t - 0.25))
    return (turbine + 0.45 * wind * lfo) * env


def _synth_domain_expansion() -> np.ndarray:
    dur = 1.25
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    drop_f = 135.0 * np.exp(-3.6 * t) + 34.0
    bass = np.tanh(1.9 * np.sin(2.0 * np.pi * np.cumsum(drop_f) / SAMPLE_RATE)) * np.exp(-1.7 * t)
    tb = np.maximum(0.0, t - 0.14)
    gate = (t >= 0.14).astype(np.float32)
    bell = (
        0.45 * np.sin(2.0 * np.pi * 1567.98 * tb)
        + 0.30 * np.sin(2.0 * np.pi * 2349.32 * tb)
        + 0.20 * np.sin(2.0 * np.pi * 3135.96 * tb)
    ) * np.exp(-3.2 * tb) * gate
    return 0.72 * bass + 0.48 * bell


def _synth_jojo_menacing() -> np.ndarray:
    dur = 0.85
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    vib = 1.0 + 0.012 * np.sin(2.0 * np.pi * 7.5 * t)
    chord = np.zeros_like(t)
    for f, amp in ((73.42, 0.55), (110.0, 0.40), (146.83, 0.35), (220.0, 0.22)):
        ph = 2.0 * np.pi * np.cumsum(f * vib) / SAMPLE_RATE
        chord += amp * (np.sin(ph) + 0.45 * np.sin(2.0 * ph) + 0.22 * np.sin(3.0 * ph))
    return np.tanh(1.4 * chord) * np.minimum(1.0, t / 0.018) * np.exp(-2.8 * t)


def _synth_absolute_cinema() -> np.ndarray:
    dur = 1.05
    t = np.linspace(0.0, dur, int(SAMPLE_RATE * dur), endpoint=False)
    braam = np.zeros_like(t)
    for f, amp in ((65.41, 0.60), (98.00, 0.40), (130.81, 0.45), (196.00, 0.25)):
        braam += amp * (np.sin(2.0 * np.pi * f * t) + 0.35 * np.sin(2.0 * np.pi * (f * 2.003) * t))
    return np.tanh(1.3 * braam) * np.minimum(1.0, t / 0.09) * np.exp(-2.0 * np.maximum(0.0, t - 0.18))


SFX_BUILDERS = {
    "goku_teleport": _synth_goku_teleport,
    "anime_glasses": _synth_anime_glasses,
    "kage_bunshin": _synth_kage_bunshin,
    "rasengan": _synth_rasengan,
    "domain_expansion": _synth_domain_expansion,
    "jojo_menacing": _synth_jojo_menacing,
    "absolute_cinema": _synth_absolute_cinema,
}


# ======================================================================
# Melodic Anime Theme Music Synthesizers (5.5s .. 7.5s stereo BGM tracks)
# ======================================================================
def _midi_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _add_note(
    buf: np.ndarray,
    start_s: float,
    dur_s: float,
    midi_note: float,
    amp: float = 0.3,
    timbre: str = "piano",
) -> None:
    i0 = max(0, int(start_s * SAMPLE_RATE))
    i1 = min(buf.shape[0], int((start_s + dur_s) * SAMPLE_RATE))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float32) / SAMPLE_RATE
    f = _midi_hz(midi_note)
    w = 2.0 * np.pi * f * t

    if timbre == "piano":
        sig = np.sin(w) + 0.35 * np.sin(2.0 * w) * np.exp(-4.0 * t) + 0.14 * np.sin(3.0 * w) * np.exp(-7.0 * t)
        env = np.minimum(1.0, t / 0.008) * np.exp(-2.6 * t)
    elif timbre == "shamisen":
        sig = np.sin(w) + 0.65 * np.sin(2.0 * w) + 0.45 * np.sin(3.0 * w) + 0.25 * np.sin(5.0 * w)
        env = np.minimum(1.0, t / 0.004) * np.exp(-6.5 * t)
    elif timbre == "brass":
        vib = 1.0 + 0.007 * np.sin(2.0 * np.pi * 6.0 * t)
        wb = 2.0 * np.pi * f * vib * t
        sig = np.sin(wb) + 0.55 * np.sin(2.0 * wb) + 0.35 * np.sin(3.0 * wb) + 0.18 * np.sin(4.0 * wb)
        env = np.minimum(1.0, t / 0.022) * np.exp(-1.1 * t) * np.minimum(1.0, (dur_s - t) / 0.03)
    elif timbre == "strings":
        sig = 0.6 * np.sin(w) + 0.35 * np.sin(2.002 * w) + 0.25 * np.sin(0.998 * w) + 0.15 * np.sin(3.0 * w)
        env = np.minimum(1.0, t / 0.18) * np.minimum(1.0, np.maximum(0.0, dur_s - t) / 0.18)
    else:  # "bass"
        sig = np.tanh(1.6 * (np.sin(w) + 0.40 * np.sin(2.0 * w)))
        env = np.minimum(1.0, t / 0.01) * np.exp(-3.2 * t)

    buf[i0:i1] += (sig * env * amp).astype(np.float32)


def _add_drums(buf: np.ndarray, beat_s: float, total_s: float, style: str = "taiko") -> None:
    rng = np.random.default_rng(99)
    step = 0
    t_cur = 0.0
    while t_cur < total_s - 0.05:
        i0 = int(t_cur * SAMPLE_RATE)
        # Kick / Taiko on beats 0, 2 (and syncopated 2.5)
        if step % 4 in (0, 2) or (style == "taiko" and step % 8 == 5):
            n = min(int(0.18 * SAMPLE_RATE), buf.shape[0] - i0)
            if n > 0:
                td = np.arange(n, dtype=np.float32) / SAMPLE_RATE
                kf = 135.0 * np.exp(-22.0 * td) + 46.0
                kick = np.sin(2.0 * np.pi * np.cumsum(kf) / SAMPLE_RATE) * np.exp(-13.0 * td)
                buf[i0 : i0 + n] += 0.38 * kick
        # Snare / Hi-hat on offbeats
        if step % 4 in (1, 3):
            n = min(int(0.10 * SAMPLE_RATE), buf.shape[0] - i0)
            if n > 0:
                td = np.arange(n, dtype=np.float32) / SAMPLE_RATE
                hat = rng.normal(0.0, 1.0, n).astype(np.float32) * np.exp(-32.0 * td)
                buf[i0 : i0 + n] += (0.18 if step % 4 == 2 else 0.10) * hat
        t_cur += beat_s * 0.5
        step += 1


def _music_domain_expansion() -> np.ndarray:
    """Mystical JJK Hollow Purple / Unlimited Void ethereal piano arpeggio + sub-bass."""
    dur = 6.4
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    notes = (72, 79, 80, 75, 77, 79, 84, 79)  # C5 G5 Ab5 Eb5 F5 G5 C6 G5
    step = 0.26
    for i in range(int(dur / step)):
        _add_note(buf, i * step, 0.45, notes[i % len(notes)], amp=0.28, timbre="piano")
    for b in range(4):
        root = (36, 32, 39, 38)[b]
        _add_note(buf, b * 1.6, 1.55, root, amp=0.38, timbre="bass")
        _add_note(buf, b * 1.6, 1.55, root + 24, amp=0.14, timbre="strings")
    _add_drums(buf, 0.52, dur, style="trap")
    return buf


def _music_anime_glasses() -> np.ndarray:
    """Suspenseful mastermind jazzy minor piano + walking bass (Conan / Death Note vibe)."""
    dur = 5.6
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    bass_walk = (45, 48, 50, 51, 52, 50, 48, 47)
    for i in range(16):
        _add_note(buf, i * 0.34, 0.30, bass_walk[i % len(bass_walk)], amp=0.36, timbre="bass")
    chords = ((69, 72, 76, 79), (65, 69, 72, 76), (64, 68, 71, 74))
    for i, ch in enumerate((0, 0, 1, 2, 0, 1, 2, 0)):
        t0 = i * 0.68 + 0.17
        for n in chords[ch]:
            _add_note(buf, t0, 0.36, n, amp=0.16, timbre="piano")
    _add_drums(buf, 0.68, dur, style="jazz")
    return buf


def _music_kage_bunshin() -> np.ndarray:
    """Energetic Japanese ninja shamisen pentatonic riff + taiko drums."""
    dur = 6.0
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    riff = (62, 65, 67, 69, 72, 69, 67, 65, 62, 65, 69, 74, 72, 69, 67, 62)
    step = 0.185
    for i in range(int(dur / step)):
        _add_note(buf, i * step, 0.22, riff[i % len(riff)], amp=0.30, timbre="shamisen")
        if i % 4 == 0:
            _add_note(buf, i * step, 0.55, 38 if (i // 4) % 2 == 0 else 41, amp=0.34, timbre="bass")
    _add_drums(buf, 0.37, dur, style="taiko")
    return buf


def _music_rasengan() -> np.ndarray:
    """Heroic rising chakra battle synth + fast bassline."""
    dur = 6.0
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    lead = ((0.0, 0.45, 64), (0.45, 0.45, 67), (0.90, 0.45, 69), (1.35, 0.95, 71),
            (2.40, 0.45, 71), (2.85, 0.45, 74), (3.30, 0.60, 76), (3.95, 1.40, 79))
    for st, d, note in lead:
        _add_note(buf, st, d, note, amp=0.30, timbre="brass")
    for i in range(int(dur / 0.18)):
        _add_note(buf, i * 0.18, 0.16, 40 if i < 16 else 43, amp=0.30, timbre="bass")
    _add_drums(buf, 0.36, dur, style="taiko")
    return buf


def _music_jojo_menacing() -> np.ndarray:
    """Dramatic syncopated JoJo Golden-Wind-inspired piano & brass groove."""
    dur = 6.0
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    # Syncopated B-minor dramatic riff
    riff = (
        (0.00, 0.22, 71), (0.24, 0.22, 71), (0.50, 0.22, 74), (0.75, 0.22, 71),
        (1.00, 0.22, 70), (1.25, 0.35, 67), (1.65, 0.35, 66),
        (2.10, 0.22, 62), (2.35, 0.22, 64), (2.60, 0.40, 66),
    )
    for loop_offset in (0.0, 3.0):
        for st, d, note in riff:
            _add_note(buf, loop_offset + st, d, note, amp=0.28, timbre="brass")
            _add_note(buf, loop_offset + st, d, note + 12, amp=0.14, timbre="piano")
    for i in range(int(dur / 0.25)):
        b_note = 47 if (i % 2 == 0) else 59
        _add_note(buf, i * 0.25, 0.20, b_note, amp=0.30, timbre="bass")
    _add_drums(buf, 0.50, dur, style="trap")
    return buf


def _music_absolute_cinema() -> np.ndarray:
    """Emotional theatrical string orchestra swell + sparse cinema piano."""
    dur = 6.4
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    progression = (
        (0.0, 1.6, (48, 60, 63, 67)),
        (1.6, 1.6, (44, 56, 60, 63)),
        (3.2, 1.6, (51, 58, 63, 67)),
        (4.8, 1.6, (46, 58, 62, 65)),
    )
    for st, d, chord in progression:
        for n in chord:
            _add_note(buf, st, d, n, amp=0.20, timbre="strings")
        _add_note(buf, st + 0.2, 0.8, chord[-1] + 12, amp=0.18, timbre="piano")
        _add_note(buf, st + 0.9, 0.7, chord[-2] + 12, amp=0.15, timbre="piano")
    return buf


def _music_goku_teleport() -> np.ndarray:
    """Tense DBZ Super Saiyajin brass sting + pulsing ki aura pad."""
    dur = 4.5
    buf = np.zeros(int(SAMPLE_RATE * dur), dtype=np.float32)
    hits = ((0.05, 0.4, 50), (0.50, 0.4, 57), (0.95, 0.7, 58), (1.80, 1.8, 57))
    for st, d, n in hits:
        _add_note(buf, st, d, n, amp=0.32, timbre="brass")
        _add_note(buf, st, d, n + 12, amp=0.22, timbre="brass")
    _add_note(buf, 0.0, dur, 38, amp=0.22, timbre="strings")
    return buf


MUSIC_BUILDERS = {
    "domain_expansion": _music_domain_expansion,
    "anime_glasses": _music_anime_glasses,
    "kage_bunshin": _music_kage_bunshin,
    "rasengan": _music_rasengan,
    "jojo_menacing": _music_jojo_menacing,
    "absolute_cinema": _music_absolute_cinema,
    "goku_teleport": _music_goku_teleport,
}


def _resolve_or_build(target_dir: Path, builders: dict, volume: float) -> dict[str, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for meme_id, builder in builders.items():
        # Prefer custom user MP3/OGG before synthesized WAV
        custom_non_wav = next(
            (
                target_dir / f"{meme_id}{ext}"
                for ext in (".mp3", ".MP3", ".ogg", ".m4a")
                if (target_dir / f"{meme_id}{ext}").is_file()
            ),
            None,
        )
        if custom_non_wav is not None:
            resolved[meme_id] = custom_non_wav
            continue
        wav_path = target_dir / f"{meme_id}.wav"
        if not wav_path.is_file():
            _write_stereo_wav(wav_path, builder(), volume=volume)
        resolved[meme_id] = wav_path
    return resolved


def ensure_sfx_assets(sfx_dir: Path = DEFAULT_SFX_DIR) -> dict[str, Path]:
    return _resolve_or_build(sfx_dir, SFX_BUILDERS, volume=0.75)


def ensure_music_assets(music_dir: Path = DEFAULT_MUSIC_DIR) -> dict[str, Path]:
    return _resolve_or_build(music_dir, MUSIC_BUILDERS, volume=0.52)


class SfxPlayer:
    """
    Dual-channel non-blocking audio controller:
      - Channel 1: SFX [M] (short impact sounds)
      - Channel 2: Theme Music [N] (background musical themes while effect is active, independently toggleable!)
    """

    def __init__(
        self,
        sfx_dir: Path = DEFAULT_SFX_DIR,
        music_dir: Path = DEFAULT_MUSIC_DIR,
        muted: bool = False,
        music_muted: bool = False,
        enabled: bool = True,
    ):
        self.muted = muted              # SFX mute state (shortcut M)
        self.music_muted = music_muted  # Theme music mute state (shortcut N)
        self.available = False

        self._cli_player: str | None = None
        self._backend: str = "none"
        self._sfx_proc: subprocess.Popen | None = None
        self._music_proc: subprocess.Popen | None = None
        self._current_music_id: str | None = None

        self.paths = ensure_sfx_assets(sfx_dir)
        self.music_paths = ensure_music_assets(music_dir)

        if not enabled:
            return

        if platform.system() == "Darwin" and shutil.which("afplay"):
            self._cli_player = shutil.which("afplay")
            self._backend = "afplay"
            self.available = True
            return

        if shutil.which("ffplay"):
            self._cli_player = shutil.which("ffplay")
            self._backend = "ffplay"
            self.available = True
            return

        print("[Audio] Aviso: nenhum player de áudio encontrado.")

    def _spawn(self, path: Path, gain: float = 1.0) -> subprocess.Popen | None:
        if not self.available or self._cli_player is None:
            return None
        if self._backend == "afplay":
            cmd = [self._cli_player, "-v", f"{gain:.2f}", str(path)]
        else:
            vol = int(np.clip(gain * 100, 0, 100))
            cmd = [self._cli_player, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", str(vol), "-i", str(path)]
        try:
            return subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None

    @staticmethod
    def _kill_proc(proc: subprocess.Popen | None) -> None:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def toggle_mute(self) -> bool:
        """Toggle SFX mute [M]."""
        self.muted = not self.muted
        if self.muted:
            self._kill_proc(self._sfx_proc)
            self._sfx_proc = None
        return self.muted

    def toggle_music(self) -> bool:
        """Toggle Theme Music mute [N]. Immediately stops active music when disabled."""
        self.music_muted = not self.music_muted
        if self.music_muted:
            self.stop_music()
        return self.music_muted

    def play(self, meme_id: str) -> None:
        """Play short impact SFX + start theme music (if music isn't disabled)."""
        if self.available and not self.muted:
            sfx_path = self.paths.get(meme_id)
            if sfx_path is not None:
                self._kill_proc(self._sfx_proc)
                self._sfx_proc = self._spawn(sfx_path, gain=0.95)

        if self.available and not self.music_muted:
            self.start_music(meme_id)

    def start_music(self, meme_id: str) -> None:
        if self.music_muted or not self.available:
            return
        m_path = self.music_paths.get(meme_id)
        if m_path is None:
            return
        self.stop_music()
        self._current_music_id = meme_id
        self._music_proc = self._spawn(m_path, gain=0.65)

    def sync_active_effect(self, active_meme: str | None, goku_vanished: bool) -> None:
        """Keep looping theme music while effect remains active, and stop cleanly once effect ends."""
        effective_id = "goku_teleport" if goku_vanished else active_meme
        if effective_id is None or self.music_muted or not self.available:
            if self._music_proc is not None:
                self.stop_music()
            return

        # If music track finished while user is still holding the jutsu/meme, loop seamlessly!
        if self._current_music_id == effective_id:
            if self._music_proc is None or self._music_proc.poll() is not None:
                m_path = self.music_paths.get(effective_id)
                if m_path is not None:
                    self._music_proc = self._spawn(m_path, gain=0.60)

    def stop_music(self) -> None:
        self._kill_proc(self._music_proc)
        self._music_proc = None
        self._current_music_id = None

    def close(self) -> None:
        self._kill_proc(self._sfx_proc)
        self._sfx_proc = None
        self.stop_music()
