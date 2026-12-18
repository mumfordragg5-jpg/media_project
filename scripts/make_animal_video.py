"""One-click animal-facts video: Chinese and English versions from one animal name.

Usage (from anywhere):
    python scripts/make_animal_video.py 猫
    python scripts/make_animal_video.py 猫 --subject "猫咪的5个冷知识"

Runs MoneyPrinterTurbo's CLI twice (zh-CN and en-US) with the settings tuned on
2026-12-11, retries the flaky proxy failures, and copies both videos into
D:\\work_file\\media_project\\output\\<date>_<animal>\\.
"""

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent / "MoneyPrinterTurbo"
OUTPUT_ROOT = PROJECT.parent / "output"
CLI = PROJECT / "cli.py"
VENV_PYTHON = PROJECT / ".venv" / "Scripts" / "python.exe"

sys.path.insert(0, str(PROJECT))
from app.config import config  # noqa: E402
from app.services import llm  # noqa: E402

RETRIES = 3

# Settings every video shares; they mirror the run that produced clean footage.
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


# Names in the publishing plan, so the common cases never depend on the network.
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
            # _generate_response returns "Error: ..." text on network failures
            # instead of raising, so the answer itself has to be checked.
            answer = llm._generate_response(request)
            translated = answer.strip().strip('".').splitlines()[0].strip(" 。，")
            if translated and len(translated) <= 40 and "Error" not in translated:
                return translated
        except Exception:  # network flakiness, quota, bad key
            pass
        print(f"[warn] translating '{name}' to {target} failed (attempt {attempt}/{RETRIES})")
    print(f"[warn] using '{name}' as is; titles may need a manual fix")
    return name


def run_task(params: dict) -> Path | None:
    """Run one CLI task, retrying while the proxy drops connections."""
    for attempt in range(1, RETRIES + 1):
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
                line
                for line in (result.stderr or "").splitlines()
                if " ERROR " in line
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
            # Batch summaries hold the pipeline result itself; older single-task
            # output nested it once more under "result".
            videos = result.get("videos") or (result.get("result") or {}).get("videos") or []
            if task.get("status") == "succeeded" and videos:
                return Path(videos[0])
        videos = ((data.get("result") or {}) if isinstance(data, dict) else {}).get("videos")
        if videos:
            return Path(videos[0])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="生成中英文两条动物冷知识短视频")
    parser.add_argument("animal", help="动物名，中英文都行，例如 猫 或 cat")
    parser.add_argument("--subject", default="", help="中文主题，默认 关于<动物>的5个冷知识")
    args = parser.parse_args()

    # The .bat asks for an English name because cmd garbles Chinese typed input,
    # so an ASCII name is translated to Chinese here.
    english = args.animal.strip()
    if all(ord(ch) < 128 for ch in english):
        name_zh = translate_animal(english, "zh")
    else:
        name_zh = english
        english = translate_animal(english, "en")

    # "about cats", not "about cat"; names already plural stay as they are.
    english_plural = english if english.endswith("s") else f"{english}s"

    zh_subject = args.subject or f"关于{name_zh}的5个冷知识"
    print(f"主题：{zh_subject}  /  English subject: 5 surprising facts about {english_plural}")

    today = datetime.date.today().isoformat()
    out_dir = OUTPUT_ROOT / f"{today}_{english.replace(' ', '-')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_params = {
        **BASE,
        "video_subject": zh_subject,
        "video_language": "zh-CN",
        "voice_name": "zh-CN-YunxiNeural-Male",
        "font_name": "MicrosoftYaHeiBold.ttc",
        "paragraph_number": 1,
        "video_script_prompt": ZH_PROMPT,
    }
    en_params = {
        **BASE,
        "video_subject": f"5 surprising facts about {english_plural}",
        "video_language": "en-US",
        "voice_name": "en-US-AndrewNeural-Male",
        "font_name": "BeVietnamPro-Bold.ttf",
        "paragraph_number": 1,
        "video_script_prompt": EN_PROMPT,
    }

    made = []
    for language, params, name in (("zh", zh_params, f"{english}-zh.mp4"), ("en", en_params, f"{english}-en.mp4")):
        print(f"\n=== {language}: {params['video_subject']}")
        video = run_task(params)
        if video and video.is_file():
            target = out_dir / name
            shutil.copy2(video, target)
            made.append(target)
            print(f"[ok] {target}")
        else:
            print(f"[fail] {language} 版本没有生成成功")

    if not made:
        print("\n两条视频都没生成成功。多半是网络问题，确认代理正常后再跑一次。")
        return 1

    titles = out_dir / f"{english}-titles.txt"
    titles.write_text(
        "\n".join(
            [
                "【抖音/快手】",
                "",
                f"{zh_subject}",
                f"原来{name_zh}是这样！90%的人都不知道",
                f"关于{name_zh}，第3条最颠覆认知",
                "#动物冷知识 #科普 #萌宠 #涨知识",
                "",
                "【YouTube】",
                "",
                f"5 Surprising Facts About {english_plural.title()}",
                f"You Won't Believe This About {english_plural.title()}",
                f"#shorts #animals #{english.replace(' ', '')} #facts",
                "",
                "AI生成视频，发布时记得勾选 AI 标识。",
            ]
        ),
        encoding="utf-8",
    )
    print(f"\n完成 {len(made)}/2 条，视频和标题在：{out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
