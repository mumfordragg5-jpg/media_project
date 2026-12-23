"""Deep-mode script: one fact, storyboard, fact check, titles, topic history."""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

from . import gemini
from .settings import HISTORY_FILE, log

ROLES = ["hook", "observation", "explanation", "try_it", "question"]

SCRIPT_PROMPT = """You write the script AND the storyboard for a 35-45 second vertical animal
video ("one video, one fact") for YouTube Shorts (English) and Douyin (Chinese).

Animal: {animal_en} ({animal_zh})
{angle_block}
{history_block}

STRUCTURE (lines in this order; each line is one shot):
1. hook (exactly 1 line, STRICTLY <= 10 English words, ~0-3 s): a punchy, counter-intuitive
   shock statement or myth-buster that breaks a stereotype (e.g. "Carrots are basically candy
   to a rabbit." or "An owl cannot move its eyes at all.").
   FORBIDDEN hook openers: flat textbook definitions or hedged statements like "Dogs tend to...",
   "Owls are birds that...", "Cats usually...", "Did you know...".
   MANDATORY: hook MUST have a non-empty "emphasis_en" (1-3 words appearing verbatim inside the
   FIRST 5 WORDS of the hook so it flashes yellow within 0.0-1.5 s) and a non-empty "emphasis_zh"
   in the first half of the Chinese hook.
2. observation (2-3 lines, ~3-12 s): a concrete experiment or an observation the viewer can
   picture. Describe what is actually seen.
3. explanation (2-3 lines, ~12-25 s): why it happens (mechanism / evolution), plain words.
4. try_it (2 lines, ~25-35 s): a small, safe test the viewer can do at home with their own
   {animal_en} (or, for wild animals, something they can watch for in videos/zoos).
5. question (exactly 1 line, ~35-42 s): an engagement question tied to the try_it test.
Total English length 90-115 words. Short spoken sentences, max 16 words per line.

FACTUAL RULES (strict):
- Only mention a university, scientist, journal or study if you are CERTAIN it exists and
  the result is described correctly (e.g. Saito & Shinozuka 2013, Animal Cognition, cats
  and owner voices). If you are not certain, do NOT name any institution or paper: use
  observational wording such as "Watch a cat when...", "Owners often notice...",
  "Behaviour researchers describe...".
- Never invent numbers, percentages, sample sizes or quotes.
- No medical or unsafe advice. The try_it test must be harmless for the animal.

CHINESE: for every line also write "zh": natural spoken Mandarin with the same meaning
(not word-for-word), similar length in speech (about 4 Chinese characters per English
second). Write the Chinese like a Douyin creator, no translation tone.

EMPHASIS: per line optionally pick ONE key phrase (1-3 words) that appears VERBATIM in the
English line ("emphasis_en") and ONE (2-5 characters) that appears VERBATIM in the Chinese
line ("emphasis_zh"). It will flash big on screen. Use emphasis on 4-6 lines, not all.

STORYBOARD per line (what must be ON SCREEN while that line is spoken):
- SHOT 1 (hook, 0-3 s) MUST target a vivid, full-color REAL stock video where the {animal_en}
  fills >= 50% of the frame with obvious motion or a tight close-up (e.g. eyes blinking, head
  turning, wings flaring, tentacles curling). Its "queries" MUST favor tight close-up / dynamic
  action stock titles (e.g. "{animal_en} close up", "{animal_en} eyes close up", "{animal_en}
  head turning", "{animal_en} portrait").
- "visual": concrete shot description, e.g. "close-up of an owl's huge golden eyes blinking
  and turning its head sharply".
- "must_show": the body part / action that must be visible (e.g. "eyes", "ears", "paw pads",
  "nose", "tail", "tentacles", "head turning").
- "framing": "close-up" | "medium" | "wide" (shot 1 MUST be "close-up").
- "queries": 4 stock-footage search queries (2-4 words, always include "{animal_en}"),
  from specific to generic, phrased like Pixabay/Pexels titles ("{animal_en} eyes close up").
- "still_prompt": a prompt to generate a full-color photorealistic vertical still of this shot
  if no stock video exists (no text, natural light, real photography look).
  IMPORTANT FOR STILL PROMPTS: NEVER describe inanimate objects floating, suspended in mid-air,
  or mid-fall (e.g. treats or food frozen mid-drop); inanimate props must rest naturally on a
  surface or be held steadily so slow Ken Burns zoom looks completely natural.
- "animal_sound": a natural sound the animal makes that would genuinely fit this line
  ("meow", "purr", "hiss", "chirp", "bark", "hoot", ...) or "none". Use it on at most 2 lines.
Prefer visuals that stock libraries actually have (common behaviours, faces, paws, eyes,
walking, sleeping, playing, owner interaction).

Reply JSON only:
{{"angle": "<the single fact in one sentence>",
  "topic_key": "<kebab-case slug of the angle>",
  "evidence": {{"type": "study" | "observation", "citation": "<authors, journal, year or empty>",
               "confidence": <0-10>}},
  "lines": [{{"role": "hook", "en": "...", "zh": "...", "emphasis_en": "...", "emphasis_zh": "...",
             "visual": "...", "must_show": "...", "framing": "...", "queries": ["..."],
             "still_prompt": "...", "animal_sound": "none"}}]}}"""

CHECK_PROMPT = """You are a strict science fact-checker for a short animal video.
Animal: {animal}
Evidence the writer claims: {evidence}

Script lines (index: English | Chinese):
{lines}

Check every line:
1. Is any named university, scientist, journal, study or experiment invented, misattributed
   or described with results it did not find? If you are not sure it exists, treat it as a
   problem.
2. Any invented number, percentage or overstated claim?
3. Is the at-home test safe and harmless for the animal?
4. Does the Chinese say the same thing as the English?
For each problem, rewrite that line (keep its role, keep it short and spoken) so it is
accurate; replace unverifiable studies with neutral observational wording. Keep
emphasis phrases verbatim inside the rewritten text (or set them to "").

Reply JSON only:
{{"ok": <true if no problems>, "notes": "<max 40 words>",
  "fixes": [{{"index": <int>, "en": "...", "zh": "...", "emphasis_en": "...", "emphasis_zh": "..."}}]}}"""

TITLE_PROMPT = """Write publishing copy for this FINISHED animal Shorts video. Base every title
strictly on what the script actually says (no claims beyond it).

English script:
{en}

Chinese script:
{zh}

Reply JSON only:
{{"youtube_title": "<max 70 chars, curiosity-driven, no clickbait lies>",
  "youtube_description": "<2-3 sentences + 'Try it:' line>",
  "youtube_tags": ["shorts", "..."] (6 tags),
  "douyin_title": "<<=30 汉字, 前15字给出悬念>",
  "douyin_desc": "<60-100 汉字，口语化，结尾抛问题>",
  "kuaishou_desc": "<【大标题】+悬念+要点，120-180 汉字>",
  "zh_tags": ["动物冷知识", "..."] (5 tags, no #),
  "pinned_comment_en": "...", "pinned_comment_zh": "..."}}"""


# ---------------------------------------------------------------- history

def load_history() -> list[dict]:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log("[warn] topic history unreadable, starting a new one")
    return []


def record_history(animal: str, script: dict, out_dir: Path, titles: dict) -> None:
    history = load_history()
    history.append({
        "date": datetime.date.today().isoformat(),
        "animal": animal,
        "topic_key": script.get("topic_key", ""),
        "angle": script.get("angle", ""),
        "youtube_title": titles.get("youtube_title", ""),
        "output": str(out_dir),
    })
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def _words(text: str) -> set[str]:
    stop = {"a", "an", "the", "of", "to", "and", "your", "their", "is", "are", "why", "how",
            "cat", "cats", "dog", "dogs", "do", "does", "can", "in", "on", "with"}
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop and len(w) > 2}


def is_repeat(angle: str, key: str, past: list[dict]) -> str | None:
    mine = _words(angle) | _words(key.replace("-", " "))
    for item in past:
        theirs = _words(item.get("angle", "")) | _words(item.get("topic_key", "").replace("-", " "))
        if item.get("topic_key") == key:
            return item.get("angle")
        if mine and theirs and len(mine & theirs) / len(mine | theirs) >= 0.5:
            return item.get("angle")
    return None


# ---------------------------------------------------------------- script

def _clean(script: dict) -> dict:
    lines = [ln for ln in script.get("lines", []) if ln.get("en") and ln.get("zh")]
    for ln in lines:
        ln["role"] = ln.get("role") if ln.get("role") in ROLES else "observation"
        for lang in ("en", "zh"):
            key = f"emphasis_{lang}"
            phrase = (ln.get(key) or "").strip().strip(".,!?。，！？")
            haystack = ln[lang].lower() if lang == "en" else ln[lang]
            needle = phrase.lower() if lang == "en" else phrase
            ln[key] = phrase if phrase and needle in haystack else ""
        queries = [q for q in ln.get("queries", []) if isinstance(q, str) and q.strip()]
        ln["queries"] = queries[:5] or [script.get("_animal", "")]
        sound = (ln.get("animal_sound") or "none").strip().lower()
        ln["animal_sound"] = "none" if sound in {"", "none", "null", "n/a"} else sound
    script["lines"] = lines
    return script


FLAT_HOOK_RE = re.compile(
    r"^(did you know|[a-z]+s?\s+(tend to|usually|generally|often)\b|[a-z]+s?\s+(are|is)\s+(a|an)\s+(type|kind|species|animal|bird|mammal)\b)",
    re.I,
)


def generate(animal_en: str, animal_zh: str, topic: str | None) -> dict:
    past = [h for h in load_history() if h.get("animal") == animal_en]
    history_block = ""
    if past:
        covered = "\n".join(f"- {h['angle']}" for h in past[-30:])
        history_block = ("Angles ALREADY published for this animal (do NOT repeat them or "
                         f"pick a closely overlapping fact):\n{covered}")
    angle_block = (f"Requested angle (build the whole video around it): {topic}" if topic
                   else "Pick ONE specific, surprising, well-documented fact yourself.")

    script: dict = {}
    for attempt in range(1, 4):
        script = gemini.generate_json(SCRIPT_PROMPT.format(
            animal_en=animal_en, animal_zh=animal_zh,
            angle_block=angle_block, history_block=history_block,
        ), temperature=0.8)
        script["_animal"] = animal_en
        script = _clean(script)
        roles = [ln["role"] for ln in script["lines"]]
        if len(script["lines"]) < 7 or roles[0] != "hook" or roles[-1] != "question":
            log(f"[warn] script structure off ({roles}), regenerating ({attempt}/3)")
            continue
        hook_en = script["lines"][0]["en"].strip()
        if len(hook_en.split()) > 11 or FLAT_HOOK_RE.match(hook_en):
            log(f"[warn] weak/flat hook ('{hook_en}'), regenerating ({attempt}/3)")
            continue
        repeat = None if topic else is_repeat(script.get("angle", ""), script.get("topic_key", ""), past)
        if repeat:
            log(f"[warn] angle repeats a past video ('{repeat}'), regenerating ({attempt}/3)")
            history_block += f"\n- {script.get('angle', '')}"
            continue
        break
    if topic:
        dup = is_repeat(script.get("angle", ""), script.get("topic_key", ""), past)
        if dup:
            log(f"[note] requested topic overlaps a past video: {dup}")
    return fact_check(script, animal_en)


def fact_check(script: dict, animal: str) -> dict:
    listing = "\n".join(f"{i}: {ln['en']} | {ln['zh']}" for i, ln in enumerate(script["lines"]))
    try:
        result = gemini.generate_json(CHECK_PROMPT.format(
            animal=animal, evidence=json.dumps(script.get("evidence", {}), ensure_ascii=False),
            lines=listing,
        ), temperature=0.1)
    except Exception as exc:
        log(f"[warn] fact check unavailable: {exc}")
        script["fact_check"] = {"ok": None, "notes": "fact check failed to run"}
        return script
    fixes = result.get("fixes") or []
    for fix in fixes:
        idx = fix.get("index")
        if isinstance(idx, int) and 0 <= idx < len(script["lines"]):
            line = script["lines"][idx]
            line["original_en"] = line["en"]
            for key in ("en", "zh", "emphasis_en", "emphasis_zh"):
                if fix.get(key) is not None:
                    line[key] = fix[key]
    script["fact_check"] = {"ok": result.get("ok"), "notes": result.get("notes", ""),
                            "fixed_lines": [f.get("index") for f in fixes]}
    log(f"[check] fact check: ok={result.get('ok')} fixes={len(fixes)} {result.get('notes', '')}")
    return _clean(script)


def titles(script: dict) -> dict:
    en = " ".join(ln["en"] for ln in script["lines"])
    zh = "".join(ln["zh"] for ln in script["lines"])
    try:
        return gemini.generate_json(TITLE_PROMPT.format(en=en, zh=zh), temperature=0.6)
    except Exception as exc:
        log(f"[warn] title generation failed: {exc}")
        hook = script["lines"][0]
        return {"youtube_title": hook["en"][:70], "douyin_title": hook["zh"][:30]}
