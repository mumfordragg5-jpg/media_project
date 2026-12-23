"""Pluggable TTS.

Every provider turns one line of narration into a WAV file plus word timings,
so captions, keyword SFX and shot cuts can follow the actual speech.

Switch provider in deep_config.toml → [tts] provider = "...".
To add a high-fidelity API later, subclass TTSProvider, implement synthesize(),
and register it in PROVIDERS.
"""

from __future__ import annotations

import asyncio
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import settings
from .settings import CFG, log


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Speech:
    audio: Path          # 44.1 kHz mono WAV (leading silence trimmed)
    duration: float
    words: list[Word] = field(default_factory=list)
    raw_duration: float = 0.0
    trimmed_leading: float = 0.0


class TTSProvider:
    name = "base"

    def __init__(self, voices: dict[str, str], rate: float):
        self.voices = voices
        self.rate = rate

    def voice_for(self, lang: str) -> str:
        return self.voices[lang]

    def synthesize(self, text: str, lang: str, out_wav: Path) -> Speech:
        raise NotImplementedError


SILENCE_FILTER = "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB"


def _to_wav(src: Path, dst: Path) -> tuple[float, float, float]:
    """Decode to 44.1 kHz mono WAV and trim leading silence via FFmpeg.

    Returns (trimmed_duration, raw_duration, trimmed_leading_seconds).
    """
    raw_wav = dst.with_name(dst.stem + "_raw.wav")
    settings.run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", "44100", str(raw_wav)])
    raw_dur = settings.probe(raw_wav)["duration"]
    try:
        settings.run_ffmpeg([
            "-i", str(raw_wav), "-af", SILENCE_FILTER,
            "-ac", "1", "-ar", "44100", str(dst),
        ])
        trimmed_dur = settings.probe(dst)["duration"]
    except Exception as exc:
        log(f"[warn] silenceremove failed ({str(exc)[:100]}), keeping untrimmed audio")
        trimmed_dur = 0.0
    if trimmed_dur < 0.15 or trimmed_dur > raw_dur + 0.05:
        raw_wav.replace(dst)
        return raw_dur, raw_dur, 0.0
    try:
        raw_wav.unlink()
    except OSError:
        pass
    trimmed = max(0.0, raw_dur - trimmed_dur)
    return trimmed_dur, raw_dur, trimmed


def _shift_words(words: list[Word], offset: float, duration: float) -> list[Word]:
    """Shift word timings backward by the trimmed leading silence so captions match 0.0s."""
    if not words:
        return []
    out: list[Word] = []
    for w in words:
        s = max(0.0, w.start - offset)
        e = min(duration, max(s + 0.05, w.end - offset))
        out.append(Word(s, e, w.text))
    return out


def _estimate_words(text: str, lang: str, duration: float) -> list[Word]:
    """Fallback timings spread by character count when a provider gives none."""
    tokens = list(re.sub(r"\s+", "", text)) if lang == "zh" else text.split()
    tokens = [t for t in tokens if re.search(r"\w", t)]
    if not tokens:
        return []
    weights = [max(len(t), 1) for t in tokens]
    total = sum(weights)
    words, cursor = [], 0.05
    span = max(duration - 0.1, 0.1)
    for token, weight in zip(tokens, weights):
        length = span * weight / total
        words.append(Word(cursor, cursor + length, token))
        cursor += length
    return words


class EdgeTTS(TTSProvider):
    """Microsoft Edge online voices (free). Word boundaries come from the service."""

    name = "edge"

    @staticmethod
    async def _fetch(text: str, voice: str, rate: str, proxy: str | None) -> tuple[bytes, list[Word]]:
        import edge_tts

        comm = edge_tts.Communicate(
            text, voice, rate=rate, boundary="WordBoundary",
            proxy=proxy, connect_timeout=10, receive_timeout=20,
        )
        audio = bytearray()
        words: list[Word] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                words.append(Word(start, start + chunk["duration"] / 1e7, chunk["text"]))
        if not audio:
            raise RuntimeError("edge-tts returned no audio")
        return bytes(audio), words

    def synthesize(self, text: str, lang: str, out_wav: Path) -> Speech:
        pct = round((self.rate - 1.0) * 100)
        rate = f"{'+' if pct >= 0 else ''}{pct}%"
        voice = self.voice_for(lang)
        mp3 = out_wav.with_suffix(".mp3")
        sys_proxy = urllib.request.getproxies().get("https") or urllib.request.getproxies().get("http")
        # Alternate direct and system proxy across attempts to ride out transient resets.
        proxies = [None, sys_proxy, None, sys_proxy, None, sys_proxy] if sys_proxy else [None] * 6
        last: Exception | None = None
        for attempt, proxy in enumerate(proxies, 1):
            try:
                audio, words = asyncio.run(
                    asyncio.wait_for(self._fetch(text, voice, rate, proxy), timeout=30)
                )
                mp3.write_bytes(audio)
                duration, raw_dur, trimmed = _to_wav(mp3, out_wav)
                aligned = _shift_words(words, trimmed, duration) if words else _estimate_words(text, lang, duration)
                time.sleep(0.35)
                return Speech(out_wav, duration, aligned, raw_duration=raw_dur, trimmed_leading=trimmed)
            except Exception as exc:
                last = exc
                via = "proxy" if proxy else "direct"
                log(f"[warn] edge-tts ({via}) attempt {attempt}/{len(proxies)}: {type(exc).__name__}: {str(exc)[:140]}")
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"edge-tts failed: {last}")


class MoneyPrinterTTS(TTSProvider):
    """Any voice MoneyPrinterTurbo supports (Azure v2, ElevenLabs, MiniMax,
    SiliconFlow, Fish Audio, Gemini TTS, ...). Voice names use MPT's format,
    e.g. "siliconflow:FunAudioLLM/CosyVoice2-0.5B:alex-Male". Keys come from
    MoneyPrinterTurbo/config.toml."""

    name = "mpt"

    def synthesize(self, text: str, lang: str, out_wav: Path) -> Speech:
        from app.services import voice as mpt_voice

        raw = out_wav.with_suffix(".mpt.mp3")
        sub_maker = mpt_voice.tts(text, self.voice_for(lang), self.rate, str(raw))
        if sub_maker is None or not raw.exists():
            raise RuntimeError(f"MoneyPrinterTurbo TTS failed for voice {self.voice_for(lang)}")
        duration, raw_dur, trimmed = _to_wav(raw, out_wav)
        words: list[Word] = []
        for cue in getattr(sub_maker, "cues", None) or []:
            start = cue.start.total_seconds()
            end = cue.end.total_seconds()
            words.append(Word(start, end, cue.content))
        # Sentence-level cues are not word timings; estimate instead.
        if len(words) < max(2, len(text.split()) // 3):
            words = _estimate_words(text, lang, duration)
        else:
            words = _shift_words(words, trimmed, duration)
        return Speech(out_wav, duration, words, raw_duration=raw_dur, trimmed_leading=trimmed)


PROVIDERS: dict[str, type[TTSProvider]] = {
    EdgeTTS.name: EdgeTTS,
    MoneyPrinterTTS.name: MoneyPrinterTTS,
}


def get_provider() -> TTSProvider:
    conf = CFG.get("tts", {})
    name = conf.get("provider", "edge")
    if name not in PROVIDERS:
        raise ValueError(f"unknown TTS provider '{name}', choose from {sorted(PROVIDERS)}")
    return PROVIDERS[name](dict(conf.get("voices", {})), float(conf.get("rate", 1.0)))
