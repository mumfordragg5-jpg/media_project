"""One-click animal-facts video generator (classic 5-facts mode + deep 1-fact mode).

Usage:
    python scripts/make_animal_video.py cat
        -> zh: classic 5-facts (Douyin/Kuaishou)
        -> en: deep 1-fact (YouTube Shorts default)

    python scripts/make_animal_video.py cat --deep
        -> zh + en: deep 1-fact ("单点讲透" bilingual version, shared verified storyboard)

    python scripts/make_animal_video.py cat --deep --topic "why cats ignore your voice"
        -> deep mode focused on the specified angle

    python scripts/make_animal_video.py cat --classic
        -> zh + en: classic 5-facts MoneyPrinterTurbo pipeline
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
PROJECT = ROOT / "MoneyPrinterTurbo"
OUTPUT_ROOT = ROOT / "output"
CLI = PROJECT / "cli.py"
VENV_PYTHON = PROJECT / ".venv" / "Scripts" / "python.exe"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from app.services import llm  # noqa: E402

RETRIES = 3

# Classic 5-facts mode settings (MoneyPrinterTurbo CLI).
BASE = {
    "video_source": "pixabay",
    "video_aspect": "9:16",
    "video_fit_mode": "cover",
    "video_concat_mode": "random",
    "video_clip_duration": 3,
    "match_materials_to_script": True,
    "video_count": 1,
    "bgm_type": "random",
    "bgm_volume": 0.15,
    "voice_rate": 1.1,
    "subtitle_enabled": True,
    "subtitle_position": "custom",
    "custom_position": 66,
    "subtitle_display_mode": "sentence",
    "subtitle_animation": "pop_spring",
    "text_fore_color": "#FFE14D",
    "stroke_color": "#000000",
    "stroke_width": 4,
    "font_size": 80,
}

ZH_PROMPT = (
    "全文严格控制在150到200个汉字。第一句必须是一个让人惊讶、反常识的结论作为钩子，"
    "不要用'你知道吗'开头。然后用口语化的短句讲5个冷知识，每个知识点一两句话。"
    "最后一句引导观众评论，例如提问'你家猫有这个习惯吗'（把猫换成当前主题的动物）。"
    "只讲有科学依据的事实，不要夸大。"
)
EN_PROMPT = (
    "Keep the whole script between 90 and 120 words. Open with one surprising, "
    "counter-intuitive hook sentence (do not start with 'Did you know'). Then give "
    "5 science-backed facts in short, punchy, conversational sentences. Do not "
    "exaggerate. End with a question that invites comments, like 'Does your cat do "
    "this?' (replace 'cat' with the animal in the topic)."
)

KNOWN_NAMES = {
    "cat": "猫", "dog": "狗", "rabbit": "兔子", "parrot": "鹦鹉", "horse": "马",
    "bee": "蜜蜂", "owl": "猫头鹰", "deer": "鹿", "elephant": "大象",
    "squirrel": "松鼠", "jellyfish": "水母", "wolf": "狼", "kangaroo": "袋鼠",
    "monkey": "猴子", "sheep": "羊", "frog": "青蛙", "giraffe": "长颈鹿",
    "ant": "蚂蚁", "peacock": "孔雀", "lion": "狮子", "tiger": "老虎",
    "bear": "熊", "penguin": "企鹅", "fox": "狐狸", "eagle": "鹰", "swan": "天鹅",
    "duck": "鸭子", "goat": "山羊", "cow": "牛", "pig": "猪", "chicken": "鸡",
    "butterfly": "蝴蝶", "zebra": "斑马", "camel": "骆驼", "crab": "螃蟹",
    "seal": "海豹", "flamingo": "火烈鸟", "macaque": "猕猴", "ostrich": "鸵鸟",
}


def translate_animal(name: str, target: str) -> str:
    """Name in the other language (en<->zh); falls back to the input when LLM fails."""
    key = name.strip().lower()
    if target == "zh" and key in KNOWN_NAMES:
        return KNOWN_NAMES[key]
    if target == "en":
        for english, chinese in KNOWN_NAMES.items():
            if chinese == name.strip():
                return english
        request = (
            "Translate this animal name into English. Reply with the English name "
            f"only, in lowercase, no punctuation:\n{name}"
        )
    else:
        request = (
            "把这个动物名称翻译成简体中文。只回复动物名称本身，不带标点：\n" + name
        )
    for attempt in range(1, RETRIES + 1):
        try:
            answer = llm._generate_response(request)
            translated = answer.strip().strip('".').splitlines()[0].strip(" 。，")
            if translated and len(translated) <= 40 and "Error" not in translated:
                return translated
        except Exception:
            pass
        print(f"[warn] translating '{name}' to {target} failed (attempt {attempt}/{RETRIES})")
    print(f"[warn] using '{name}' as is; titles may need a manual fix")
    return name


def run_classic_task(params: dict) -> Path | None:
    """Run one MoneyPrinterTurbo CLI task, retrying while the proxy drops connections."""
    for attempt in range(1, RETRIES + 1):
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        manifest = OUTPUT_ROOT / "_manifest.json"
        manifest.write_text(json.dumps([params], ensure_ascii=False), encoding="utf-8")
        result = subprocess.run(
            [str(VENV_PYTHON), str(CLI), "--batch-file", str(manifest)],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        video = _first_video(result.stdout)
        if result.returncode == 0 and video:
            return video
        print(f"[warn] attempt {attempt}/{RETRIES} failed for {params['video_language']}")
        if attempt == RETRIES:
            errors = [
                line for line in (result.stderr or "").splitlines() if " ERROR " in line
            ]
            print("\n".join(errors[-3:] or (result.stderr or "").strip().splitlines()[-3:]))
    return None


def _first_video(stdout: str) -> Path | None:
    for line in reversed((stdout or "").strip().splitlines()):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        tasks = data.get("tasks") if isinstance(data, dict) else None
        for task in tasks or []:
            result = task.get("result") or {}
            videos = result.get("videos") or (result.get("result") or {}).get("videos") or []
            if task.get("status") == "succeeded" and videos:
                return Path(videos[0])
        videos = ((data.get("result") or {}) if isinstance(data, dict) else {}).get("videos")
        if videos:
            return Path(videos[0])
    return None


def _unique_dir(base: Path) -> Path:
    """Reuse empty dir, otherwise append _2, _3 so same-day runs never overwrite."""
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


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "animal"


def _write_classic_titles(out_dir: Path, slug: str, zh_subject: str, name_zh: str,
                          english: str, english_plural: str, include_en: bool) -> None:
    lines = [
        "【抖音/快手】",
        "",
        f"{zh_subject}",
        f"原来{name_zh}是这样！90%的人都不知道",
        f"关于{name_zh}，第3条最颠覆认知",
        "#动物冷知识 #科普 #萌宠 #涨知识",
    ]
    if include_en:
        lines += [
            "",
            "【YouTube】",
            "",
            f"5 Surprising Facts About {english_plural.title()}",
            f"You Won't Believe This About {english_plural.title()}",
            f"#shorts #animals #{english.replace(' ', '')} #facts",
        ]
    lines += ["", "AI生成视频，发布时记得勾选 AI 标识。"]
    (out_dir / f"{slug}-titles.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="动物冷知识短视频一键生成（普通模式 + 深度模式）")
    parser.add_argument("animal", help="动物名，中英文都行，例如 cat 或 猫")
    parser.add_argument("--deep", action="store_true", help="中英文均使用深度模式（单点讲透）")
    parser.add_argument("--classic", action="store_true", help="中英文均使用普通模式（5个冷知识）")
    parser.add_argument("--topic", default="", help="深度模式指定具体角度（可选，如 'why cats ignore your voice'）")
    parser.add_argument("--subject", default="", help="普通模式中文主题，默认 关于<动物>的5个冷知识")
    parser.add_argument("--lang", choices=["both", "zh", "en"], default="both", help="只生成中文、英文或双语")
    parser.add_argument("--tts", default="", help="覆盖深度模式 TTS provider（默认读 deep_config.toml）")
    args = parser.parse_args()

    english = args.animal.strip().lower() if all(ord(ch) < 128 for ch in args.animal.strip()) else ""
    if english:
        name_zh = translate_animal(english, "zh")
    else:
        name_zh = args.animal.strip()
        english = translate_animal(name_zh, "en").lower()

    english_plural = english if english.endswith("s") else f"{english}s"
    slug = _slug(english)
    today = datetime.date.today().isoformat()

    want_zh = args.lang in ("both", "zh")
    want_en = args.lang in ("both", "en")

    # Mode routing:
    # - --deep    -> both zh & en use deep 1-fact pipeline
    # - --classic -> both zh & en use classic 5-facts pipeline
    # - default   -> zh uses classic 5-facts (Douyin/KS), en defaults to deep 1-fact (YT Shorts)
    if args.deep:
        zh_mode, en_mode = "deep", "deep"
    elif args.classic:
        zh_mode, en_mode = "classic", "classic"
    else:
        zh_mode, en_mode = "classic", "deep"

    suffix = "_deep" if args.deep else ("_classic" if args.classic else "")
    out_dir = _unique_dir(OUTPUT_ROOT / f"{today}_{slug}{suffix}")
    print(f"动物：{name_zh} ({english})  |  模式：zh={zh_mode if want_zh else 'skip'}, en={en_mode if want_en else 'skip'}")
    print(f"输出目录：{out_dir}")

    made: list[Path] = []

    # 1. Deep-mode languages (shared verified storyboard + footage)
    deep_langs = tuple(l for l, want, mode in (("zh", want_zh, zh_mode), ("en", want_en, en_mode))
                       if want and mode == "deep")
    if deep_langs:
        from deep import pipeline as deep_pipeline

        report = deep_pipeline.run(
            animal_en=english,
            animal_zh=name_zh,
            out_dir=out_dir,
            langs=deep_langs,
            topic=args.topic.strip() or None,
            tts_provider_name=args.tts.strip() or None,
        )
        for lang, path_str in report.get("outputs", {}).items():
            p = Path(path_str)
            if p.is_file():
                made.append(p)

    # 2. Classic-mode languages (original MoneyPrinterTurbo 5-facts pipeline)
    classic_tasks = []
    zh_subject = args.subject or f"关于{name_zh}的5个冷知识"
    if want_zh and zh_mode == "classic":
        classic_tasks.append((
            "zh",
            {
                **BASE,
                "video_subject": zh_subject,
                "video_language": "zh-CN",
                "voice_name": "zh-CN-YunxiNeural-Male",
                "font_name": "MicrosoftYaHeiBold.ttc",
                "paragraph_number": 1,
                "video_script_prompt": ZH_PROMPT,
            },
            f"{slug}-zh.mp4",
        ))
    if want_en and en_mode == "classic":
        classic_tasks.append((
            "en",
            {
                **BASE,
                "video_subject": f"5 surprising facts about {english_plural}",
                "video_language": "en-US",
                "voice_name": "en-US-AndrewNeural-Male",
                "font_name": "BeVietnamPro-Bold.ttf",
                "paragraph_number": 1,
                "video_script_prompt": EN_PROMPT,
            },
            f"{slug}-en.mp4",
        ))

    for language, params, filename in classic_tasks:
        print(f"\n=== classic {language}: {params['video_subject']}")
        video = run_classic_task(params)
        if video and video.is_file():
            target = out_dir / filename
            shutil.copy2(video, target)
            made.append(target)
            print(f"[ok] {target}")
        else:
            print(f"[fail] classic {language} 版本没有生成成功")

    if classic_tasks and not deep_langs:
        _write_classic_titles(
            out_dir, slug, zh_subject, name_zh, english, english_plural,
            include_en=(want_en and en_mode == "classic"),
        )
    elif classic_tasks and deep_langs:
        # Hybrid default mode (zh classic + en deep): append classic zh title block
        titles_file = out_dir / f"{slug}-titles.txt"
        existing = titles_file.read_text(encoding="utf-8") if titles_file.exists() else ""
        extra = "\n".join([
            "",
            "================ 抖音/快手（普通模式 5 个冷知识）================",
            f"{zh_subject}",
            f"原来{name_zh}是这样！90%的人都不知道",
            f"关于{name_zh}，第3条最颠覆认知",
            "#动物冷知识 #科普 #萌宠 #涨知识",
        ]) + "\n"
        titles_file.write_text(existing + extra, encoding="utf-8")

    if not made:
        print("\n没有视频生成成功。请检查网络/代理及 API 配置后再试。")
        return 1

    print(f"\n全部完成（共 {len(made)} 条），输出目录：{out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
