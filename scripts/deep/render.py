"""Rendering: FFmpeg shot normalisation / Ken Burns, MoviePy caption compositing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import settings
from .captions import Chunk, render_chunk
from .footage import ShotPick
from .settings import CFG

W, H, FPS = CFG["video"]["width"], CFG["video"]["height"], CFG["video"]["fps"]
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-an"]


def segment_window(pick: ShotPick, dur: float) -> tuple[float, float, float]:
    """(start in clip, playback speed factor, clip duration) centred on the best frame."""
    clip_dur = settings.probe(Path(pick.path))["duration"] if pick.path else 0
    if clip_dur <= 0:
        return 0.0, 1.0, 0.0
    if clip_dur >= dur:
        start = min(max(pick.focus_time - dur / 2, 0.0), clip_dur - dur)
        return start, 1.0, clip_dur
    factor = dur / clip_dur
    return 0.0, factor, clip_dur


def normalize_shot(pick: ShotPick, dur: float, out: Path, index: int) -> Path:
    frames = max(int(round(dur * FPS)), 1)
    if pick.kind == "kenburns":
        zoom_in = index % 2 == 0
        step = 0.16 / frames
        z = f"min(1+{step:.6f}*on,1.16)" if zoom_in else f"max(1.16-{step:.6f}*on,1)"
        vf = (f"scale={W * 2}:{H * 2}:force_original_aspect_ratio=increase,crop={W * 2}:{H * 2},"
              f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={FPS},"
              "setsar=1,format=yuv420p")
        settings.run_ffmpeg(["-i", pick.path, "-vf", vf, "-frames:v", str(frames), *ENC, str(out)])
        return out

    start, factor, clip_dur = segment_window(pick, dur)
    sx = pick.subject_x
    cover = (f"scale=w='if(gt(a,{W}/{H}),-2,{W})':h='if(gt(a,{W}/{H}),{H},-2)',"
             f"crop={W}:{H}:x='min(max(iw*{sx:.3f}-{W // 2},0),iw-{W})':y='(ih-{H})/2'")
    pre: list[str] = []
    if factor > 1.0 and factor <= 1.6:
        speed = f"setpts={factor:.4f}*PTS,"          # gentle slow motion instead of a loop
    elif factor > 1.6:
        speed = ""
        pre = ["-stream_loop", "-1"]                  # very short clip: loop it
    else:
        speed = ""
    vf = f"{speed}{cover},fps={FPS},setsar=1,format=yuv420p"
    settings.run_ffmpeg([*pre, "-ss", f"{start:.3f}", "-i", pick.path, "-vf", vf,
                         "-frames:v", str(frames), *ENC, str(out)])
    return out


def concat(shots: list[Path], out: Path) -> Path:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in shots), encoding="utf-8")
    settings.run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)])
    return out


def _pop_scale(emphasis: bool):
    peak = 1.18 if emphasis else 1.08
    def scale(t: float) -> float:
        if t < 0.09:
            return 0.7 + (peak - 0.7) * (t / 0.09)
        if t < 0.18:
            return peak - (peak - 1.0) * ((t - 0.09) / 0.09)
        return 1.0
    return scale


def compose(base: Path, audio: Path, chunks: list[Chunk], lang: str, out: Path, total: float) -> Path:
    from moviepy import AudioFileClip, CompositeVideoClip, ImageClip, VideoFileClip

    video = VideoFileClip(str(base))
    layers = [video]
    cy = int(H * CFG["captions"]["center_y"])
    for chunk in chunks:
        img = render_chunk(chunk, lang, W)
        arr = np.array(img)
        w, h = img.size
        scale = _pop_scale(chunk.emphasis)
        dur = max(chunk.end - chunk.start, 0.2)
        clip = (ImageClip(arr, transparent=True)
                .with_start(chunk.start)
                .with_duration(dur)
                .resized(lambda t, s=scale: s(t))
                .with_position(lambda t, s=scale, w=w, h=h: (W / 2 - w * s(t) / 2, cy - h * s(t) / 2)))
        layers.append(clip)
    sound = AudioFileClip(str(audio))
    length = min(total, video.duration)
    final = CompositeVideoClip(layers, size=(W, H)).with_duration(length).with_audio(
        sound.subclipped(0, min(length, sound.duration)))
    final.write_videofile(
        str(out), fps=FPS, codec="libx264", audio_codec="aac", audio_bitrate="192k",
        preset="medium", threads=8, logger=None,
        ffmpeg_params=["-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    final.close()
    video.close()
    sound.close()
    return out
