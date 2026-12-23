"""Deep-mode pipeline orchestration: script -> TTS -> verified footage -> audio -> render -> titles."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from . import audio, captions, footage, render, script, settings, tts
from .settings import ANIMAL_SOUND_DIR, BGM_DIR, CFG, SFX_DIR, log

ROLE_GAP = 0.28   # pause between story sections (hook -> observation -> ...)
LINE_GAP = 0.14   # pause between lines inside the same section
OUTRO_PAD = 0.45  # tail after the final spoken word


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "animal"


def _build_timeline(lines: list[dict], speeches: list[tts.Speech]) -> tuple[list[dict], float]:
    """Place each spoken line on the timeline with natural breathing gaps."""
    entries: list[dict] = []
    cursor = 0.0
    for i, (line, sp) in enumerate(zip(lines, speeches)):
        is_last = i == len(lines) - 1
        next_role = lines[i + 1]["role"] if not is_last else None
        gap = OUTRO_PAD if is_last else (ROLE_GAP if next_role != line["role"] else LINE_GAP)
        dur = sp.duration + gap
        entries.append({
            "index": i,
            "role": line["role"],
            "start": cursor,
            "end": cursor + dur,
            "dur": dur,
            "speech": sp,
        })
        cursor += dur
    return entries, cursor


def _bgm_segments(entries: list[dict]) -> list[tuple[float, float, str]]:
    """Merge consecutive lines sharing a mood into (start, end, mood) spans."""
    spans: list[tuple[float, float, str]] = []
    for item in entries:
        mood = audio.ROLE_MOOD.get(item["role"], "curious")
        if spans and spans[-1][2] == mood:
            spans[-1] = (spans[-1][0], item["end"], mood)
        else:
            spans.append((item["start"], item["end"], mood))
    return spans


def _resolve_animal_sounds(lines: list[dict], picks: list[footage.ShotPick],
                           animal_en: str) -> dict[int, dict]:
    """Only attach an animal sound when a clean local file or verified clip track exists."""
    found: dict[int, dict] = {}
    for i, (line, pick) in enumerate(zip(lines, picks)):
        sound = line.get("animal_sound", "none")
        if not sound or sound == "none":
            continue
        local = audio.local_animal_sound(animal_en, sound)
        if local:
            log(f"  [sound] shot {i + 1}: using local {animal_en}/{sound} ({local.name})")
            found[i] = {"source": "local", "sound": sound, "path": str(local), "offset": 0.0}
            continue
        if pick.kind == "video" and pick.has_audio and pick.path:
            start, _, _ = render.segment_window(pick, 4.0)
            verdict = audio.clip_animal_sound(Path(pick.path), start, 4.0, animal_en, sound)
            if verdict and verdict.get("score", 0) >= CFG["footage"]["min_score"]:
                log(f"  [sound] shot {i + 1}: verified clip {animal_en} {sound} "
                    f"(score {verdict['score']}: {verdict.get('reason', '')})")
                found[i] = {
                    "source": "stock_clip",
                    "sound": sound,
                    "path": verdict["path"],
                    "offset": float(verdict.get("start_sec") or 0.0),
                    "score": verdict["score"],
                    "reason": verdict.get("reason", ""),
                }
                continue
            reason = verdict.get("reason", "not clean") if verdict else "extract failed"
            score = verdict.get("score", 0) if verdict else 0
            log(f"  [sound] shot {i + 1}: skipped {animal_en} {sound} (score {score}: {reason})")
        else:
            log(f"  [sound] shot {i + 1}: skipped {animal_en} {sound} (no clean local or clip audio)")
    return found


def _format_titles(t: dict, animal_en: str, animal_zh: str, sc: dict) -> str:
    clean_tag = lambda raw: "#" + re.sub(r"\s+", "", str(raw).lstrip("#"))
    yt_tags = " ".join(clean_tag(tag) for tag in (t.get("youtube_tags") or []) if str(tag).strip())
    zh_tags_list = [clean_tag(tag) for tag in (t.get("zh_tags") or []) if str(tag).strip()]
    zh_tags_all = " ".join(zh_tags_list)
    ks_tags = " ".join(zh_tags_list[:3])  # 快手标签硬上限 <= 3 个
    ks_desc = (t.get("kuaishou_desc") or "").strip()
    if ks_tags and "#" not in ks_desc:
        ks_desc = f"{ks_desc}\n{ks_tags}"
    ev = sc.get("evidence") or {}
    cite = ev.get("citation") or "客观观察表述（未引用具体论文）"
    lines = [
        f"主题角度：{sc.get('angle', '')}",
        f"事实依据：{ev.get('type', 'observation')} | {cite}",
        "",
        "================ YouTube Shorts ================",
        f"Title: {t.get('youtube_title', '')}",
        "",
        t.get("youtube_description", ""),
        yt_tags or f"#shorts #animals #{animal_en.replace(' ', '')} #facts",
        "",
        f"Pinned Comment: {t.get('pinned_comment_en', '')}",
        "",
        "================ 抖音 / 视频号 ================",
        f"标题：{t.get('douyin_title', '')}",
        "",
        t.get("douyin_desc", ""),
        zh_tags_all or f"#动物冷知识 #{animal_zh} #科普 #涨知识",
        "",
        f"置顶评论：{t.get('pinned_comment_zh', '')}",
        "",
        "================ 快手（标签严格 <= 3 个）================",
        ks_desc,
        "",
        "提示：标题均基于最终校对文案生成；国内平台发布时记得勾选 AI 生成标识。",
    ]
    return "\n".join(lines).strip() + "\n"


def _ensure_asset_readme() -> None:
    readme = settings.ASSETS / "README.txt"
    if readme.exists():
        return
    for folder in (SFX_DIR, BGM_DIR, ANIMAL_SOUND_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    readme.write_text(
        "\n".join([
            "深度模式本地音频资产目录说明",
            "",
            "1. assets/sfx/{whoosh,pop,riser}/",
            "   剪辑音效目录。为空时会自动合成无版权基础音效；",
            "   可直接放入你自己有合法授权的 .wav/.mp3 文件覆盖，程序会自动音量归一化。",
            "",
            "2. assets/bgm/{suspense,curious,playful}/",
            "   分段 BGM 目录：hook+observation 用 suspense，explanation 用 curious，",
            "   try_it+question 用 playful。为空时自动生成并缓存，也可自行替换合法音乐。",
            "",
            "3. assets/animal_sounds/<animal>/<sound>/",
            "   例如 assets/animal_sounds/cat/purr/ 或 assets/animal_sounds/cat/meow/。",
            "   放入合法来源的动物原声后会优先使用；没有合适素材时宁缺毋滥，不强行乱插。",
        ]) + "\n",
        encoding="utf-8",
    )


def run(
    animal_en: str,
    animal_zh: str,
    out_dir: Path,
    langs: tuple[str, ...] = ("zh", "en"),
    topic: str | None = None,
    tts_provider_name: str | None = None,
    record: bool = True,
) -> dict:
    """Run the full deep-mode pipeline and return output paths and metadata."""
    _ensure_asset_readme()
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    if tts_provider_name:
        CFG["tts"]["provider"] = tts_provider_name
    provider = tts.get_provider()
    log(f"\n[deep] animal={animal_en} ({animal_zh}) langs={','.join(langs)} tts={provider.name}")

    # 1. Script + storyboard + fact check
    log("[1/6] Generating script, storyboard and fact check...")
    sc = script.generate(animal_en, animal_zh, topic)
    lines = sc["lines"]
    log(f"  angle: {sc.get('angle', '')} (topic_key={sc.get('topic_key', '')}, {len(lines)} shots)")
    for i, ln in enumerate(lines):
        log(f"    {i + 1}. [{ln['role']}] {ln['en']}")

    # 2. TTS per line per language (with FFmpeg leading-silence trim)
    log(f"[2/6] Synthesizing voiceover ({provider.name}, trimming leading silence)...")
    timelines: dict[str, list[dict]] = {}
    totals: dict[str, float] = {}
    trim_reports: dict[str, dict] = {}
    for lang in langs:
        speeches: list[tts.Speech] = []
        for i, ln in enumerate(lines):
            wav = work / f"tts_{lang}_{i:02d}.wav"
            sp = provider.synthesize(ln[lang], lang, wav)
            speeches.append(sp)
        tl, total = _build_timeline(lines, speeches)
        timelines[lang] = tl
        totals[lang] = total
        s0 = speeches[0]
        raw_sum = sum(s.raw_duration or s.duration for s in speeches)
        trim_sum = sum(s.duration for s in speeches)
        trim_reports[lang] = {
            "line1_raw_sec": round(s0.raw_duration or s0.duration, 3),
            "line1_trimmed_sec": round(s0.duration, 3),
            "line1_cut_ms": int(round(s0.trimmed_leading * 1000)),
            "all_lines_raw_sec": round(raw_sum, 3),
            "all_lines_trimmed_sec": round(trim_sum, 3),
            "all_lines_cut_ms": int(round((raw_sum - trim_sum) * 1000)),
        }
        log(f"  {lang}: {total:.1f}s total ({provider.voice_for(lang)}) | "
            f"line1 silence trim: {trim_reports[lang]['line1_raw_sec']:.3f}s -> "
            f"{trim_reports[lang]['line1_trimmed_sec']:.3f}s (-{trim_reports[lang]['line1_cut_ms']}ms)")

    # 3. Multi-source footage + Gemini visual scoring + Ken Burns fallback
    log("[3/6] Searching Pixabay/Pexels and visually scoring clips...")
    shot_durs = [max(timelines[lang][i]["dur"] for lang in langs) for i in range(len(lines))]
    picks = footage.pick_footage(lines, animal_en, shot_durs, work)

    # 4. Animal sounds (strict: only clean local or Gemini-verified clip audio)
    log("[4/6] Checking animal sounds & local SFX/BGM...")
    audio.ensure_sfx_library()
    animal_sounds = _resolve_animal_sounds(lines, picks, animal_en)

    # 5. Render each language (shot timing, captions, SFX cues, segmented BGM, loudnorm)
    log("[5/6] Rendering video and mixing audio...")
    slug = _slug(animal_en)
    outputs: dict[str, str] = {}
    audio_reports: dict[str, dict] = {}
    caption_reports: dict[str, list[dict]] = {}

    for lang in langs:
        tl = timelines[lang]
        total = totals[lang]
        log(f"  -- rendering {lang} ({total:.1f}s) --")

        # 5a. Normalize shots to this language's exact line durations
        shot_files: list[Path] = []
        for i, (entry, pick) in enumerate(zip(tl, picks)):
            shot_out = work / f"shot_{lang}_{i:02d}.mp4"
            render.normalize_shot(pick, entry["dur"], shot_out, i)
            shot_files.append(shot_out)
        base_video = work / f"base_{lang}.mp4"
        render.concat(shot_files, base_video)

        # 5b. Build caption chunks + SFX timing cues
        all_chunks: list[captions.Chunk] = []
        sfx_events: list[tuple[float, str]] = []
        animal_events: list[tuple[float, object]] = []
        voice_parts: list[tuple[float, Path]] = []
        riser_placed = False

        for i, (entry, line) in enumerate(zip(tl, lines)):
            t0 = entry["start"]
            sp: tts.Speech = entry["speech"]
            voice_parts.append((t0, sp.audio))

            # Section transitions -> whoosh; reveal into explanation -> riser
            if i > 0 and line["role"] != lines[i - 1]["role"]:
                if line["role"] == "explanation" and not riser_placed:
                    sfx_events.append((t0, "riser"))
                    riser_placed = True
                else:
                    sfx_events.append((max(0.0, t0 - 0.12), "whoosh"))

            # Captions for this line (offset into global timeline; line 0 forces early yellow highlight <=1.5s)
            phrase = line.get(f"emphasis_{lang}", "")
            local_chunks = captions.build_chunks(
                sp.words, line[lang], phrase, lang, entry["dur"],
                force_early_emphasis=(i == 0),
            )
            for ci, ch in enumerate(local_chunks):
                start = 0.0 if (i == 0 and ci == 0) else t0 + ch.start
                end = min(t0 + ch.end, entry["end"])
                shifted = captions.Chunk(start, max(end, start + 0.2), ch.text, ch.emphasis)
                all_chunks.append(shifted)
                if ch.emphasis:
                    sfx_events.append((shifted.start, "pop"))

            # Verified animal sound (if any)
            if i in animal_sounds:
                info = animal_sounds[i]
                snd = audio.decode(Path(info["path"]))
                off = int(info.get("offset", 0.0) * audio.SR)
                clip_len = int(min(2.2, entry["dur"]) * audio.SR)
                segment = snd[off:off + clip_len]
                if len(segment) > int(0.2 * audio.SR):
                    fade = min(int(0.15 * audio.SR), len(segment) // 4)
                    segment[:fade] *= (audio.np.linspace(0, 1, fade))[:, None]
                    segment[-fade:] *= (audio.np.linspace(1, 0, fade))[:, None]
                    animal_events.append((t0 + 0.15, segment))

        # 5c. Mix audio (voice + mood BGM + SFX + animal sounds + loudnorm)
        bgm_segs = _bgm_segments(tl)
        master_wav = work / f"master_{lang}.wav"
        mix_info = audio.mix(total, voice_parts, bgm_segs, sfx_events, animal_events, master_wav)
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

        # 5d. Composite captions + audio onto normalized base video
        final_mp4 = out_dir / f"{slug}-{lang}.mp4"
        render.compose(base_video, master_wav, all_chunks, lang, final_mp4, total)
        outputs[lang] = str(final_mp4)
        log(f"  [ok] {final_mp4}")

    # 6. Generate titles LAST from the finalized script + record topic history
    log("[6/6] Generating titles from final script and saving storyboard...")
    title_data = script.titles(sc)
    titles_path = out_dir / f"{slug}-titles.txt"
    titles_path.write_text(_format_titles(title_data, animal_en, animal_zh, sc), encoding="utf-8")

    report = {
        "mode": "deep",
        "animal_en": animal_en,
        "animal_zh": animal_zh,
        "angle": sc.get("angle", ""),
        "topic_key": sc.get("topic_key", ""),
        "evidence": sc.get("evidence", {}),
        "fact_check": sc.get("fact_check", {}),
        "tts": {"provider": provider.name, "voices": {l: provider.voice_for(l) for l in langs}},
        "silence_trim": trim_reports,
        "durations": {l: round(totals[l], 2) for l in langs},
        "outputs": outputs,
        "titles": title_data,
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
    storyboard_path = out_dir / "storyboard.json"
    storyboard_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if record:
        script.record_history(animal_en, sc, out_dir, title_data)

    # Print concise first-3s retention acceptance summary
    log("\n================ [QA 验收摘要] ================")
    for lang in langs:
        tr = trim_reports[lang]
        log(f"  [{lang}] 开头静音裁剪：第1句 {tr['line1_raw_sec']:.3f}s -> {tr['line1_trimmed_sec']:.3f}s "
            f"(裁掉 {tr['line1_cut_ms']}ms) | 全片语音 {tr['all_lines_raw_sec']:.3f}s -> {tr['all_lines_trimmed_sec']:.3f}s "
            f"(共裁掉 {tr['all_lines_cut_ms']}ms)")
    p0 = picks[0]
    if p0.kind == "video" and p0.clip:
        log(f"  [第一镜 0-3s] 真实动态视频 ({p0.clip['source']} #{p0.clip['id']}, score={p0.score}) - {p0.reason}")
    else:
        log(f"  [第一镜 0-3s] {p0.kind} 兜底 (score={p0.score}) - {p0.reason}")
    for lang in langs:
        caps = caption_reports[lang]
        first_emph = next(((idx + 1, c) for idx, c in enumerate(caps) if c["emphasis"]), None)
        first_cap_t = caps[0]["start"] if caps else -1
        if first_emph:
            idx1, c = first_emph
            status = "PASS <=1.5s" if c["start"] <= 1.5 else "WARN >1.5s"
            log(f"  [{lang}] 首屏字幕 @{first_cap_t:.2f}s | 首个黄色高亮词：\"{c['text']}\" @{c['start']:.2f}s (第{idx1}屏, {status})")
        else:
            log(f"  [{lang}] 首屏字幕 @{first_cap_t:.2f}s | 未找到黄色高亮词")
    log("===============================================")
    log(f"[done] deep pipeline finished -> {out_dir}")
    return report
