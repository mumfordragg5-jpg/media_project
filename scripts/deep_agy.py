"""Antigravity-native deep-mode runner (ZERO user Gemini API key consumption).

Splits the deep pipeline into deterministic local steps so Antigravity itself
handles all LLM reasoning, visual QA (reading contact sheets), and Nano Banana
fallback stills using Antigravity's own quota, while this script handles free
Edge TTS, Pixabay/Pexels stock download, FFmpeg/MoviePy rendering, SFX/BGM
mixing, loudness normalization, and QA contact sheets.

Subcommands:
    init    <animal_en> [--animal-zh <zh>]
        Create a fresh output dir and print past angles for this animal.

    prepare <out_dir> [--langs zh,en] [--max-candidates 5]
        Read <out_dir>/script.json -> run TTS -> download stock previews ->
        build per-shot visual contact sheets in <out_dir>/_work/sheets/.

    render  <out_dir> [--no-record]
        Read script.json + picks.json + titles.json -> download HD stock /
        render Ken Burns -> mix local SFX/BGM (-14 LUFS) -> composite captions
        -> output MP4s, titles.txt, storyboard.json, and QA contact sheets.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from deep import audio, captions, footage, gemini, pipeline, render, script, settings, tts  # noqa: E402
from deep.settings import CFG, FONTS, OUTPUT_ROOT, log  # noqa: E402


def _block_user_gemini(*_args, **_kwargs):
    raise RuntimeError("Blocked: deep_agy.py must never consume the user's Gemini API key.")


# Hard safety lock: guarantee 0 calls to the user's Gemini API key in Antigravity mode.
settings.gemini_key = _block_user_gemini
gemini.generate_json = _block_user_gemini
gemini.score_frames = _block_user_gemini
gemini.check_animal_sound = _block_user_gemini
gemini.generate_image = _block_user_gemini
gemini.generate_music = _block_user_gemini


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "animal"


def _unique_dir(base: Path) -> Path:
    if not base.exists() or not any(base.glob("*.mp4")):
        base.mkdir(parents=True, exist_ok=True)
        return base
    n = 2
    while True:
        cand = base.with_name(f"{base.name}_{n}")
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        n += 1


def _ui_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("MicrosoftYaHeiBold.ttc", "BeVietnamPro-Bold.ttf"):
        p = FONTS / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------- contact sheets

def _build_shot_sheet(shot_idx: int, line: dict, rows: list[dict], out_path: Path) -> None:
    """Create one contact sheet JPEG showing all candidate clips (2 frames each) for a shot."""
    thumb_w, thumb_h = 440, 250
    pad, gap, row_head_h, header_h = 16, 12, 30, 86
    cols = 2
    width = pad * 2 + thumb_w * cols + gap
    n_rows = max(len(rows), 1)
    row_h = row_head_h + thumb_h + 12
    height = header_h + pad + n_rows * row_h + pad

    canvas = Image.new("RGB", (width, height), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    f_title = _ui_font(20)
    f_sub = _ui_font(16)
    f_row = _ui_font(15)

    draw.rectangle([0, 0, width, header_h], fill=(34, 40, 52))
    draw.text(
        (pad, 10),
        f"Shot {shot_idx + 1:02d} [{line.get('role', '')}]  |  Must show: {line.get('must_show', '')}",
        fill=(255, 225, 77), font=f_title,
    )
    draw.text((pad, 38), f"EN: {line.get('en', '')[:105]}", fill=(235, 240, 248), font=f_sub)
    draw.text((pad, 60), f"Visual: {line.get('visual', '')[:105]}", fill=(180, 192, 210), font=f_sub)

    if not rows:
        draw.text((pad, header_h + 40), "No stock candidates downloaded for this shot -> use Ken Burns still.",
                  fill=(255, 130, 130), font=f_title)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, "JPEG", quality=86)
        return

    y = header_h + pad
    for row in rows:
        clip = row["clip"]
        label = (
            f"#{row['candidate_index']} | {clip['source']}:{clip['id']} | "
            f"{clip['duration']:.1f}s | {clip['width']}x{clip['height']} | tags: {clip['tags'][:55]}"
        )
        draw.rectangle([pad, y, width - pad, y + row_head_h - 2], fill=(42, 47, 60))
        draw.text((pad + 8, y + 5), label, fill=(255, 255, 255), font=f_row)
        fy = y + row_head_h

        for fi, (t_sec, jpeg_bytes) in enumerate(row["frames"][:2]):
            fx = pad + fi * (thumb_w + gap)
            draw.rectangle([fx, fy, fx + thumb_w, fy + thumb_h], fill=(12, 13, 16))
            try:
                im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
                im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                ox = fx + (thumb_w - im.width) // 2
                oy = fy + (thumb_h - im.height) // 2
                canvas.paste(im, (ox, oy))
                # Draw faint vertical thirds so subject_x (0.0-1.0) is easy to estimate.
                for frac in (0.33, 0.5, 0.67):
                    gx = ox + int(im.width * frac)
                    color = (255, 225, 77) if frac == 0.5 else (110, 125, 150)
                    draw.line([(gx, oy), (gx, oy + im.height)], fill=color, width=1)
            except Exception:
                draw.text((fx + 12, fy + 12), "frame error", fill=(255, 100, 100), font=f_row)
            # Timestamp badge
            draw.rectangle([fx + 4, fy + 4, fx + 92, fy + 26], fill=(0, 0, 0))
            draw.text((fx + 10, fy + 6), f"t={t_sec:.1f}s", fill=(255, 225, 77), font=f_row)
        y += row_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=86)


def _build_qa_sheet(mp4: Path, entries: list[dict], out_path: Path, title: str) -> None:
    """Extract 1 frame per shot (plus frame 1 at 0.05s) into a grid JPEG for rapid visual QA."""
    marks = [("F1", 0.05)] + [(f"S{i + 1}", e["start"] + e["dur"] * 0.45) for i, e in enumerate(entries)]
    cell_w, cell_h = 270, 480
    cols = 4
    rows = (len(marks) + cols - 1) // cols
    pad, gap, head_h = 12, 10, 42
    w = pad * 2 + cols * cell_w + (cols - 1) * gap
    h = head_h + pad + rows * (cell_h + gap) + pad
    canvas = Image.new("RGB", (w, h), (18, 20, 25))
    draw = ImageDraw.Draw(canvas)
    f_head = _ui_font(18)
    f_lbl = _ui_font(15)
    draw.text((pad, 10), title, fill=(255, 225, 77), font=f_head)

    tmp_dir = out_path.parent / f"_qa_tmp_{mp4.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for idx, (tag, t) in enumerate(marks):
        frame_file = tmp_dir / f"{idx:02d}.jpg"
        try:
            settings.run_ffmpeg([
                "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1",
                "-vf", f"scale={cell_w}:{cell_h}", str(frame_file),
            ])
            im = Image.open(frame_file).convert("RGB")
        except Exception:
            im = Image.new("RGB", (cell_w, cell_h), (40, 10, 10))
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + gap)
        y = head_h + pad + r * (cell_h + gap)
        canvas.paste(im, (x, y))
        draw.rectangle([x + 4, y + 4, x + 112, y + 28], fill=(0, 0, 0))
        draw.text((x + 10, y + 6), f"{tag} @{t:.1f}s", fill=(255, 225, 77), font=f_lbl)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    canvas.save(out_path, "JPEG", quality=85)


def _measure_loudness(mp4: Path) -> str:
    eb = subprocess.run(
        [settings.ffmpeg_bin(), "-i", str(mp4), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    ).stderr
    lines = [ln.strip() for ln in eb.splitlines() if "I:" in ln or "Peak:" in ln][-2:]
    return " | ".join(lines)


# ---------------------------------------------------------------- subcommands

def cmd_init(args: argparse.Namespace) -> int:
    animal_en = args.animal.strip().lower()
    today = datetime.date.today().isoformat()
    out_dir = Path(args.out) if args.out else _unique_dir(OUTPUT_ROOT / f"{today}_{_slug(animal_en)}_deep")
    out_dir.mkdir(parents=True, exist_ok=True)
    past = [h for h in script.load_history() if h.get("animal") == animal_en]
    info = {
        "animal_en": animal_en,
        "animal_zh": args.animal_zh or "",
        "out_dir": str(out_dir),
        "past_angles": [{"date": h.get("date"), "topic_key": h.get("topic_key"), "angle": h.get("angle")}
                        for h in past],
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    script_path = out_dir / "script.json"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing {script_path}; write script.json first.")

    sc = json.loads(script_path.read_text(encoding="utf-8"))
    animal_en = sc["animal_en"].strip().lower()
    sc["_animal"] = animal_en
    sc = script._clean(sc)
    script_path.write_text(json.dumps(sc, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = sc["lines"]
    langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())
    work = out_dir / "_work"
    sheets_dir = work / "sheets"
    work.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Free Edge TTS (or configured provider) per line
    if args.tts:
        CFG["tts"]["provider"] = args.tts
    provider = tts.get_provider()
    log(f"[agy:prepare] animal={animal_en} shots={len(lines)} langs={','.join(langs)} tts={provider.name}")
    tts_meta: dict = {
        "provider": provider.name,
        "voices": {l: provider.voice_for(l) for l in langs},
        "langs": list(langs),
        "timelines": {},
        "totals": {},
    }
    for lang in langs:
        speeches: list[tts.Speech] = []
        for i, ln in enumerate(lines):
            wav = work / f"tts_{lang}_{i:02d}.wav"
            sp = provider.synthesize(ln[lang], lang, wav)
            speeches.append(sp)
        tl, total = pipeline._build_timeline(lines, speeches)
        tts_meta["totals"][lang] = round(total, 3)
        s0 = speeches[0]
        raw_sum = sum(s.raw_duration or s.duration for s in speeches)
        trim_sum = sum(s.duration for s in speeches)
        tts_meta.setdefault("silence_trim", {})[lang] = {
            "line1_raw_sec": round(s0.raw_duration or s0.duration, 3),
            "line1_trimmed_sec": round(s0.duration, 3),
            "line1_cut_ms": int(round(s0.trimmed_leading * 1000)),
            "all_lines_raw_sec": round(raw_sum, 3),
            "all_lines_trimmed_sec": round(trim_sum, 3),
            "all_lines_cut_ms": int(round((raw_sum - trim_sum) * 1000)),
        }
        tts_meta["timelines"][lang] = [
            {
                "index": e["index"],
                "role": e["role"],
                "start": round(e["start"], 4),
                "end": round(e["end"], 4),
                "dur": round(e["dur"], 4),
                "audio": str(e["speech"].audio),
                "speech_dur": round(e["speech"].duration, 4),
                "words": [asdict(w) for w in e["speech"].words],
            }
            for e in tl
        ]
        log(f"  TTS {lang}: {total:.1f}s ({provider.voice_for(lang)})")

    (work / "tts_meta.json").write_text(json.dumps(tts_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Search Pixabay + Pexels (zero Gemini calls)
    shot_durs = [
        max(tts_meta["timelines"][lang][i]["dur"] for lang in langs)
        for i in range(len(lines))
    ]
    max_cands = args.max_candidates
    all_cands = [footage.candidates_for(ln, animal_en, d)[:max_cands] for ln, d in zip(lines, shot_durs)]

    # 3. Download previews + extract 2 frames each in parallel
    def _prep_one(item: tuple[int, int, footage.Clip]) -> tuple[int, int, dict | None]:
        shot_i, cand_i, clip = item
        try:
            preview = footage.download(clip.preview_url, footage.CLIP_CACHE / f"{clip.source}_{clip.id}_preview.mp4")
            info = settings.probe(preview)
            frames = footage.extract_frames(preview, 2, info["duration"] or clip.duration)
            return shot_i, cand_i, {
                "candidate_index": cand_i,
                "clip": asdict(clip),
                "preview_path": str(preview),
                "has_audio": bool(info.get("has_audio")),
                "frame_times": [round(t, 2) for t, _ in frames],
                "frames": frames,
            }
        except Exception as exc:
            log(f"  [warn] shot {shot_i + 1} cand #{cand_i} ({clip.key}) failed: {str(exc)[:100]}")
            return shot_i, cand_i, None

    jobs = [(i, ci + 1, c) for i, cs in enumerate(all_cands) for ci, c in enumerate(cs)]
    log(f"[agy:prepare] downloading & extracting frames for {len(jobs)} candidate clips...")
    per_shot: list[list[dict]] = [[] for _ in lines]
    with ThreadPoolExecutor(3) as pool:
        for shot_i, _, row in pool.map(_prep_one, jobs):
            if row is not None:
                per_shot[shot_i].append(row)

    candidates_out: list[dict] = []
    sheet_paths: list[str] = []
    for i, (ln, rows) in enumerate(zip(lines, per_shot)):
        rows.sort(key=lambda r: r["candidate_index"])
        sheet_path = sheets_dir / f"shot_{i + 1:02d}.jpg"
        _build_shot_sheet(i, ln, rows, sheet_path)
        sheet_paths.append(str(sheet_path))
        candidates_out.append({
            "shot_index": i,
            "role": ln["role"],
            "en": ln["en"],
            "visual": ln["visual"],
            "must_show": ln["must_show"],
            "sheet": str(sheet_path),
            "candidates": [
                {k: v for k, v in r.items() if k != "frames"}
                for r in rows
            ],
        })
        log(f"  shot {i + 1:02d}: {len(rows)} candidates -> {sheet_path.name}")

    (work / "candidates.json").write_text(json.dumps(candidates_out, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[agy:prepare] ready! Inspect sheets in {sheets_dir}, then write picks.json & titles.json.")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    work = out_dir / "_work"
    sc = json.loads((out_dir / "script.json").read_text(encoding="utf-8"))
    tts_meta = json.loads((work / "tts_meta.json").read_text(encoding="utf-8"))
    cand_list = json.loads((work / "candidates.json").read_text(encoding="utf-8"))
    picks_raw = json.loads((out_dir / "picks.json").read_text(encoding="utf-8"))
    titles_data = json.loads((out_dir / "titles.json").read_text(encoding="utf-8"))

    animal_en = sc["animal_en"].strip().lower()
    animal_zh = sc["animal_zh"].strip()
    lines = sc["lines"]
    langs = tts_meta["langs"]
    slug = _slug(animal_en)

    if len(picks_raw) != len(lines):
        raise ValueError(f"picks.json has {len(picks_raw)} entries, expected {len(lines)}")

    # 1. Resolve picks (HD stock download or Antigravity Nano Banana still for Ken Burns)
    log(f"[agy:render] resolving {len(picks_raw)} shots (ZERO Gemini API calls)...")
    picks: list[footage.ShotPick] = []
    for i, entry in enumerate(picks_raw):
        kind = entry["kind"]
        score = int(entry.get("score", 8))
        reason = entry.get("reason", "Antigravity visual QA")
        if kind == "kenburns":
            src = Path(entry["still_path"])
            if not src.exists():
                raise FileNotFoundError(f"Shot {i + 1} still not found: {src}")
            local_still = work / f"still_{i:02d}{src.suffix or '.png'}"
            if src.resolve() != local_still.resolve():
                shutil.copy2(src, local_still)
            picks.append(footage.ShotPick("kenburns", str(local_still), score, reason))
            log(f"  shot {i + 1:02d}: kenburns ({local_still.name}) score={score}")
        elif kind == "video":
            shot_cands = cand_list[i]["candidates"]
            cand_idx = entry.get("candidate_index")
            match = next((c for c in shot_cands if c["candidate_index"] == cand_idx), None)
            if match is None:
                raise ValueError(f"Shot {i + 1}: candidate_index={cand_idx} not in candidates.json")
            clip = match["clip"]
            dest = footage.CLIP_CACHE / f"{clip['source']}_{clip['id']}_hd.mp4"
            try:
                hd_path = footage.download(clip["hd_url"], dest)
            except Exception as exc:
                log(f"  [warn] shot {i + 1:02d} HD download failed ({exc}); using preview")
                hd_path = Path(match["preview_path"])
            focus = float(entry.get("focus_time", match["frame_times"][0] if match["frame_times"] else 0.0))
            sx = min(max(float(entry.get("subject_x", 0.5)), 0.0), 1.0)
            picks.append(footage.ShotPick(
                "video", str(hd_path), score, reason, clip=clip,
                focus_time=focus, subject_x=sx, has_audio=settings.probe(hd_path)["has_audio"],
            ))
            log(f"  shot {i + 1:02d}: video {clip['source']}:{clip['id']} score={score} sx={sx:.2f} t={focus:.1f}s")
        else:
            raise ValueError(f"Shot {i + 1}: unsupported kind '{kind}' (use 'video' or 'kenburns')")

    # 2. Local SFX & local animal sounds (no Gemini calls)
    pipeline._ensure_asset_readme()
    audio.ensure_sfx_library()
    animal_sounds: dict[int, dict] = {}
    for i, ln in enumerate(lines):
        snd_name = ln.get("animal_sound", "none")
        if snd_name and snd_name != "none":
            local = audio.local_animal_sound(animal_en, snd_name)
            if local:
                animal_sounds[i] = {"source": "local", "sound": snd_name, "path": str(local), "offset": 0.0}
                log(f"  [sound] shot {i + 1:02d}: local {animal_en}/{snd_name} ({local.name})")
            else:
                log(f"  [sound] shot {i + 1:02d}: skipped {animal_en}/{snd_name} (no local asset)")

    # 3. Render each language
    outputs: dict[str, str] = {}
    audio_reports: dict[str, dict] = {}
    caption_reports: dict[str, list[dict]] = {}
    qa_sheets: dict[str, str] = {}

    for lang in langs:
        tl = tts_meta["timelines"][lang]
        total = float(tts_meta["totals"][lang])
        log(f"[agy:render] rendering {lang} ({total:.1f}s)...")

        shot_files: list[Path] = []
        for i, (entry, pick) in enumerate(zip(tl, picks)):
            shot_out = work / f"shot_{lang}_{i:02d}.mp4"
            render.normalize_shot(pick, entry["dur"], shot_out, i)
            shot_files.append(shot_out)
        base_video = work / f"base_{lang}.mp4"
        render.concat(shot_files, base_video)

        all_chunks: list[captions.Chunk] = []
        sfx_events: list[tuple[float, str]] = []
        animal_events: list[tuple[float, object]] = []
        voice_parts: list[tuple[float, Path]] = []
        riser_placed = False

        for i, (entry, line) in enumerate(zip(tl, lines)):
            t0 = float(entry["start"])
            voice_parts.append((t0, Path(entry["audio"])))
            if i > 0 and line["role"] != lines[i - 1]["role"]:
                if line["role"] == "explanation" and not riser_placed:
                    sfx_events.append((t0, "riser"))
                    riser_placed = True
                else:
                    sfx_events.append((max(0.0, t0 - 0.12), "whoosh"))

            words = [tts.Word(**w) for w in entry["words"]]
            phrase = line.get(f"emphasis_{lang}", "")
            local_chunks = captions.build_chunks(
                words, line[lang], phrase, lang, entry["dur"],
                force_early_emphasis=(i == 0),
            )
            for ci, ch in enumerate(local_chunks):
                start = 0.0 if (i == 0 and ci == 0) else t0 + ch.start
                end = min(t0 + ch.end, float(entry["end"]))
                shifted = captions.Chunk(start, max(end, start + 0.2), ch.text, ch.emphasis)
                all_chunks.append(shifted)
                if ch.emphasis:
                    sfx_events.append((shifted.start, "pop"))

            if i in animal_sounds:
                info = animal_sounds[i]
                snd = audio.decode(Path(info["path"]))
                clip_len = int(min(2.2, entry["dur"]) * audio.SR)
                segment = snd[:clip_len]
                if len(segment) > int(0.2 * audio.SR):
                    fade = min(int(0.15 * audio.SR), len(segment) // 4)
                    segment[:fade] *= (audio.np.linspace(0, 1, fade))[:, None]
                    segment[-fade:] *= (audio.np.linspace(1, 0, fade))[:, None]
                    animal_events.append((t0 + 0.15, segment))

        bgm_segs = pipeline._bgm_segments(tl)
        master_wav = work / f"master_{lang}.wav"
        mix_info = audio.mix(
            total, voice_parts, bgm_segs, sfx_events, animal_events,
            master_wav, allow_bgm_api=False,
        )
        audio_reports[lang] = {
            **mix_info,
            "bgm_segments": [{"start": round(s, 2), "end": round(e, 2), "mood": m} for s, e, m in bgm_segs],
            "sfx_events": [{"time": round(t, 2), "kind": k} for t, k in sorted(sfx_events)],
            "animal_sounds": [
                {"shot": idx + 1, "sound": info["sound"], "source": info["source"]}
                for idx, info in animal_sounds.items()
            ],
        }
        caption_reports[lang] = [
            {"start": round(c.start, 2), "end": round(c.end, 2), "text": c.text, "emphasis": c.emphasis}
            for c in all_chunks
        ]

        final_mp4 = out_dir / f"{slug}-{lang}.mp4"
        render.compose(base_video, master_wav, all_chunks, lang, final_mp4, total)
        outputs[lang] = str(final_mp4)

        qa_path = work / f"qa_{lang}.jpg"
        _build_qa_sheet(final_mp4, tl, qa_path, f"QA {final_mp4.name} ({total:.1f}s)")
        qa_sheets[lang] = str(qa_path)
        lufs = _measure_loudness(final_mp4)
        log(f"  [ok] {final_mp4} ({final_mp4.stat().st_size / 1e6:.2f} MB) | {lufs} | QA: {qa_path.name}")

    # 4. Write titles, storyboard.json, and record topic history
    titles_path = out_dir / f"{slug}-titles.txt"
    titles_path.write_text(pipeline._format_titles(titles_data, animal_en, animal_zh, sc), encoding="utf-8")

    report = {
        "mode": "deep_antigravity",
        "gemini_api_calls": 0,
        "animal_en": animal_en,
        "animal_zh": animal_zh,
        "angle": sc.get("angle", ""),
        "topic_key": sc.get("topic_key", ""),
        "evidence": sc.get("evidence", {}),
        "fact_check": sc.get("fact_check", {}),
        "tts": {"provider": tts_meta["provider"], "voices": tts_meta["voices"]},
        "durations": {l: round(float(tts_meta["totals"][l]), 2) for l in langs},
        "outputs": outputs,
        "qa_sheets": qa_sheets,
        "titles": titles_data,
        "shots": [
            {
                "index": i + 1,
                "role": ln["role"],
                "en": ln["en"],
                "zh": ln["zh"],
                "emphasis_en": ln.get("emphasis_en", ""),
                "emphasis_zh": ln.get("emphasis_zh", ""),
                "visual": ln["visual"],
                "must_show": ln["must_show"],
                "framing": ln.get("framing", ""),
                "animal_sound": ln.get("animal_sound", "none"),
                "pick": asdict(pick),
            }
            for i, (ln, pick) in enumerate(zip(lines, picks))
        ],
        "audio": audio_reports,
        "captions": caption_reports,
    }
    (out_dir / "storyboard.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_record:
        script.record_history(animal_en, sc, out_dir, titles_data)
    log(f"[done] Antigravity deep render finished (0 Gemini API calls) -> {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Antigravity-native deep Shorts runner (0 Gemini API calls)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Create output dir and inspect topic history")
    p_init.add_argument("animal", help="English animal name, e.g. rabbit")
    p_init.add_argument("--animal-zh", default="", help="Chinese animal name, e.g. 兔子")
    p_init.add_argument("--out", default="", help="Optional explicit output directory")
    p_init.set_defaults(func=cmd_init)

    p_prep = sub.add_parser("prepare", help="Run free TTS + stock search + build shot contact sheets")
    p_prep.add_argument("out_dir", help="Directory containing script.json")
    p_prep.add_argument("--langs", default="zh,en", help="Comma-separated languages (default: zh,en)")
    p_prep.add_argument("--max-candidates", type=int, default=5, help="Max stock candidates per shot")
    p_prep.add_argument("--tts", default="", help="Optional TTS provider override")
    p_prep.set_defaults(func=cmd_prepare)

    p_ren = sub.add_parser("render", help="Render final MP4s from picks.json and titles.json")
    p_ren.add_argument("out_dir", help="Directory containing script.json, picks.json, titles.json")
    p_ren.add_argument("--no-record", action="store_true", help="Do not append to _topic_history.json")
    p_ren.set_defaults(func=cmd_render)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
