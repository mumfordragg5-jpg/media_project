"""Settings and shared paths for deep mode."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent
ROOT = SCRIPTS.parent
PROJECT = ROOT / "MoneyPrinterTurbo"
OUTPUT_ROOT = ROOT / "output"
ASSETS = ROOT / "assets"
SFX_DIR = ASSETS / "sfx"
BGM_DIR = ASSETS / "bgm"
ANIMAL_SOUND_DIR = ASSETS / "animal_sounds"
CACHE = ROOT / "cache" / "deep"
HISTORY_FILE = OUTPUT_ROOT / "_topic_history.json"
FONTS = PROJECT / "resource" / "fonts"
CONFIG_FILE = SCRIPTS / "deep_config.toml"

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))


def load() -> dict:
    with open(CONFIG_FILE, "rb") as fh:
        return tomllib.load(fh)


CFG = load()


def mpt_config():
    """MoneyPrinterTurbo's config (API keys live there)."""
    from app.config import config  # noqa: WPS433 (import inside: heavy module)

    return config


def gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or mpt_config().app.get("gemini_api_key", "")
    if not key:
        raise RuntimeError("Gemini API key missing (MoneyPrinterTurbo/config.toml gemini_api_key)")
    return key


def stock_keys(source: str) -> list[str]:
    env = os.environ.get(f"{source.upper()}_API_KEY", "").strip()
    keys = [env] if env else []
    keys += [k for k in mpt_config().app.get(f"{source}_api_keys", []) or [] if k]
    return keys


def ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ffprobe_bin() -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    sibling = Path(ffmpeg_bin()).with_name("ffprobe.exe")
    return str(sibling) if sibling.exists() else None


def run_ffmpeg(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", *args]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args[:6])} ...\n{result.stderr[-1500:]}")
    return result


def probe(path: Path) -> dict:
    """Duration, size and audio presence of a media file."""
    import json

    exe = ffprobe_bin()
    if not exe:
        raise RuntimeError("ffprobe not found")
    out = subprocess.run(
        [exe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    return {
        "duration": float((data.get("format") or {}).get("duration") or 0),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def log(msg: str) -> None:
    print(msg, flush=True)
