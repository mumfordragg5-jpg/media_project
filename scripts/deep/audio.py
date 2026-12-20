"""Audio: local SFX library, mood BGM beds, animal sounds, mixing, loudness."""

from __future__ import annotations

import random
import subprocess
import wave
from pathlib import Path

import numpy as np

from . import gemini, settings
from .settings import ANIMAL_SOUND_DIR, BGM_DIR, CFG, SFX_DIR, log

SR = 44100
SFX_KINDS = ("whoosh", "pop", "riser")
MOODS = {
    "suspense": "Instrumental underscore for a short animal science video: light suspense, "
                "curious and mysterious, soft pizzicato strings, gentle ticking pulse, airy "
                "pads, 95 bpm, minor key, no vocals, no drums build-up, loopable.",
    "curious": "Instrumental underscore for an animal explainer: curious and warm, light "
               "marimba and plucked guitar, soft bass, 100 bpm, major key, no vocals, loopable.",
    "playful": "Instrumental underscore for a fun animal video ending: playful and upbeat, "
               "ukulele, claps and glockenspiel, bouncy bass, 110 bpm, no vocals, loopable.",
}
ROLE_MOOD = {"hook": "suspense", "observation": "suspense", "explanation": "curious",
             "try_it": "playful", "question": "playful"}


# ---------------------------------------------------------------- io

def decode(path: Path, channels: int = 2) -> np.ndarray:
    """Any audio/video file → float32 array (n, channels) at 44.1 kHz."""
    cmd = [settings.ffmpeg_bin(), "-v", "error", "-i", str(path), "-vn", "-f", "f32le",
           "-ac", str(channels), "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).copy()


def write_wav(path: Path, data: np.ndarray) -> None:
    data = np.clip(data, -1.0, 1.0)
    if data.ndim == 1:
        data = data[:, None]
    pcm = (data * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(pcm.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


def db(x: float) -> float:
    return float(10 ** (x / 20))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def normalize_rms(x: np.ndarray, target_db: float) -> np.ndarray:
    """Scale to a target RMS (dBFS), then keep peaks under -1 dBFS."""
    if not len(x):
        return x
    y = x * (db(target_db) / rms(x))
    peak = float(np.max(np.abs(y)))
    return y * (db(-1) / peak) if peak > db(-1) else y


# ---------------------------------------------------------------- SFX library

def _env(n: int, attack: float, release: float) -> np.ndarray:
    t = np.linspace(0, 1, n)
    a = np.clip(t / max(attack, 1e-3), 0, 1)
    r = np.clip((1 - t) / max(release, 1e-3), 0, 1)
    return a * r


def _bandpass_noise(n: int, lo: np.ndarray, hi: np.ndarray, rng) -> np.ndarray:
    """Noise whose pass band moves over time (frame-wise FFT filtering)."""
    out = np.zeros(n)
    frame = 1024
    hop = frame // 2
    window = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1 / SR)
    for start in range(0, n - frame, hop):
        mid = min(start + hop, n - 1)
        spec = np.fft.rfft(rng.standard_normal(frame) * window)
        spec[(freqs < lo[mid]) | (freqs > hi[mid])] = 0
        out[start:start + frame] += np.fft.irfft(spec) * window
    return out


def _synth(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "whoosh":
        dur = 0.55 + 0.1 * seed
        n = int(SR * dur)
        t = np.linspace(0, 1, n)
        sweep = 300 + 5000 * np.sin(np.pi * t) ** 2
        mono = _bandpass_noise(n, sweep * 0.5, sweep * 1.6, rng) * np.sin(np.pi * t) ** 1.5
        pan = np.linspace(-0.6, 0.6, n) * (1 if seed % 2 else -1)
        return np.stack([mono * (1 - pan) / 2, mono * (1 + pan) / 2], axis=1)
    if kind == "pop":
        dur = 0.16
        n = int(SR * dur)
        t = np.arange(n) / SR
        f0 = 520 + 120 * seed
        freq = f0 * np.exp(-t * 18) + f0 * 0.6
        phase = 2 * np.pi * np.cumsum(freq) / SR
        mono = np.sin(phase) * np.exp(-t * 32)
        click = rng.standard_normal(n) * np.exp(-t * 900) * 0.3
        mono = mono + click
        return np.stack([mono, mono], axis=1)
    if kind == "riser":
        dur = 1.8 + 0.3 * seed
        n = int(SR * dur)
        t = np.linspace(0, 1, n)
        noise = _bandpass_noise(n, 400 + 3000 * t ** 2, 1500 + 9000 * t ** 2, rng) * t ** 2
        freq = 180 * (2 ** (t * 2))
        tone = np.sin(2 * np.pi * np.cumsum(freq) / SR) * 0.35 * t ** 1.5
        tone += np.sin(2 * np.pi * np.cumsum(freq * 1.5) / SR) * 0.15 * t ** 2
        mono = (noise + tone) * _env(n, 0.05, 0.02)
        return np.stack([mono, mono * 0.97], axis=1)
    raise ValueError(kind)


def ensure_sfx_library() -> dict[str, list[Path]]:
    """assets/sfx/<kind>/*.wav – drop your own licensed files in to override.
    Empty folders get three self-synthesised variants (no licence issues)."""
    library = {}
    for kind in SFX_KINDS:
        folder = SFX_DIR / kind
        folder.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac"})
        if not files:
            for seed in range(3):
                path = folder / f"synth_{kind}_{seed + 1}.wav"
                write_wav(path, normalize_rms(_synth(kind, seed), -18))
            files = sorted(folder.glob("*.wav"))
            log(f"  [sfx] built local {kind} set ({len(files)} files) in {folder}")
        library[kind] = files
    return library


def load_sfx(path: Path) -> np.ndarray:
    # Loudness-normalise every effect so user-supplied files sit at the same level.
    return normalize_rms(decode(path), -18)


# ---------------------------------------------------------------- BGM

def ensure_bgm(mood: str, allow_api: bool = True) -> Path | None:
    folder = BGM_DIR / mood
    folder.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg"})
    if not files and allow_api:
        log(f"  [bgm] no '{mood}' track in {folder}, generating one with {CFG['llm'].get('music_model')}")
        result = gemini.generate_music(MOODS[mood])
        if result:
            data, mime = result
            ext = ".wav" if "wav" in mime else ".mp3"
            path = folder / f"lyria_{mood}_1{ext}"
            path.write_bytes(data)
            (folder / "SOURCE.txt").write_text(
                f"{path.name}: generated with Google {CFG['llm'].get('music_model')} (AI music).\n",
                encoding="utf-8")
            files = [path]
    if not files:
        fallback = sorted((settings.PROJECT / "resource" / "songs").glob("*.mp3"))
        return random.choice(fallback) if fallback else None
    return random.choice(files)


def _fit(track: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    if not len(track):
        return np.zeros((n, 2), dtype=np.float32)
    reps = int(np.ceil((n + offset) / len(track))) + 1
    return np.tile(track, (reps, 1))[offset:offset + n]


# ---------------------------------------------------------------- animal sounds

def local_animal_sound(animal: str, sound: str) -> Path | None:
    folder = ANIMAL_SOUND_DIR / animal / sound
    if folder.is_dir():
        files = [p for p in folder.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac"}]
        if files:
            return random.choice(files)
    return None


def clip_animal_sound(clip_path: Path, start: float, dur: float, animal: str, sound: str) -> dict | None:
    """Use the stock clip's own audio only if Gemini hears a clean <animal> <sound>."""
    tmp = clip_path.with_name(clip_path.stem + f"_aud_{int(start * 10)}.wav")
    try:
        settings.run_ffmpeg(["-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(clip_path),
                             "-vn", "-ac", "1", "-ar", "16000", str(tmp)])
    except Exception:
        return None
    if not tmp.exists() or tmp.stat().st_size < 4000:
        return None
    verdict = gemini.check_animal_sound(tmp.read_bytes(), animal, sound)
    verdict["path"] = str(tmp)
    return verdict


# ---------------------------------------------------------------- mix

def place(bus: np.ndarray, clip: np.ndarray, at: float, gain: float = 1.0) -> None:
    start = int(max(at, 0) * SR)
    if start >= len(bus):
        return
    end = min(len(bus), start + len(clip))
    bus[start:end] += clip[: end - start] * gain


def _box_smooth(x: np.ndarray, win: int) -> np.ndarray:
    """Exact O(N) centred moving average via cumulative sum (1000x faster than np.convolve)."""
    win = max(1, min(win, len(x)))
    if win == 1:
        return x.astype(np.float32, copy=False)
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(x.astype(np.float64, copy=False), (pad_l, pad_r), mode="constant")
    cs = np.empty(len(padded) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, out=cs[1:])
    return ((cs[win:] - cs[:-win]) / win).astype(np.float32)


def voice_envelope(voice: np.ndarray) -> np.ndarray:
    mono = np.abs(voice.mean(axis=1))
    env = _box_smooth(mono, int(SR * 0.08))
    active = (env > db(-40)).astype(np.float32)
    return _box_smooth(active, int(SR * 0.25))


def mix(total: float, voice_parts: list[tuple[float, Path]], bgm_segments: list[tuple[float, float, str]],
        sfx_events: list[tuple[float, str]], animal_events: list[tuple[float, np.ndarray]],
        out_wav: Path, allow_bgm_api: bool = True) -> dict:
    conf = CFG["audio"]
    n = int(total * SR) + SR
    voice = np.zeros((n, 2), dtype=np.float32)
    for at, path in voice_parts:
        place(voice, decode(path), at)
    voice = normalize_rms(voice[: int(total * SR)], conf["voice_lufs"] - 2)
    n = len(voice)

    # BGM: one mood bed per role group, 0.6 s crossfades, ducked under speech.
    bgm = np.zeros((n, 2), dtype=np.float32)
    fade = int(SR * 0.6)
    used_tracks = {}
    for idx, (start, end, mood) in enumerate(bgm_segments):
        path = used_tracks.get(mood) or ensure_bgm(mood, allow_api=allow_bgm_api)
        if path is None:
            continue
        used_tracks[mood] = path
        a, b = int(start * SR), min(n, int(end * SR) + (fade if idx < len(bgm_segments) - 1 else 0))
        if b <= a:
            continue
        bed = normalize_rms(decode(path), -20)
        seg = _fit(bed, b - a, offset=int(SR * 1.0))
        ramp = np.ones(b - a, dtype=np.float32)
        k = min(fade, (b - a) // 2)
        if idx > 0 and k > 0:
            ramp[:k] = np.linspace(0, 1, k)
        if idx < len(bgm_segments) - 1 and k > 0:
            ramp[-k:] = np.linspace(1, 0, k)
        bgm[a:b] += seg * ramp[:, None]
    tail = min(int(SR * 1.5), n)
    head = min(int(SR * 0.3), n)
    if tail > 0:
        bgm[-tail:] *= np.linspace(1, 0, tail)[:, None]
    if head > 0:
        bgm[:head] *= np.linspace(0, 1, head)[:, None]
    env = voice_envelope(voice)
    duck = 1.0 - 0.45 * env
    bgm *= duck[:, None]
    active_mask = env > 0.5
    voice_level = rms(voice[active_mask]) if np.any(active_mask) else rms(voice)
    bgm *= voice_level * db(conf["bgm_gain_db"]) / max(rms(bgm), 1e-6)

    fx = np.zeros((n, 2), dtype=np.float32)
    library = ensure_sfx_library()
    rng = random.Random(7)
    for at, kind in sfx_events:
        files = library.get(kind) or []
        if files:
            snd = load_sfx(rng.choice(files))
            if kind == "riser":          # risers END on the reveal moment
                at -= len(snd) / SR
            gain = db(conf["sfx_gain_db"]) * voice_level / db(-18)
            if kind == "pop":
                gain *= db(-4)
            place(fx, snd, at, gain)
    for at, snd in animal_events:
        place(fx, normalize_rms(snd, -18), at, db(conf["animal_sound_gain_db"]) * voice_level / db(-18))

    master = voice + bgm + fx
    raw = out_wav.with_name(out_wav.stem + "_raw.wav")
    write_wav(raw, master)
    # Final loudness normalisation for Shorts / Douyin (≈ -14 LUFS, -1.5 dBTP).
    settings.run_ffmpeg(["-i", str(raw), "-af",
                         f"loudnorm=I={conf['final_lufs']}:TP=-1.5:LRA=11", "-ar", str(SR), str(out_wav)])
    return {"bgm": {m: str(p) for m, p in used_tracks.items()}}
