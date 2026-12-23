"""Caption chunks (2-4 English words / <=8 Chinese characters) with keyword emphasis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .settings import CFG, FONTS
from .tts import Word

PUNCT_BREAK = set(",.;:!?，。；：！？、")
EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "at", "for", "with", "your", "you", "its", "it", "this", "that", "they",
    "their", "do", "does", "can", "will", "just", "very", "so", "and", "or", "but",
}


@dataclass
class Chunk:
    start: float
    end: float
    text: str
    emphasis: bool


def _norm(s: str) -> str:
    return re.sub(r"[^\w']", "", s.lower())


def _emphasis_span(words: list[Word], phrase: str, lang: str) -> tuple[int, int] | None:
    """Token index range [a, b) covering the emphasis phrase."""
    if not phrase:
        return None
    if lang == "en":
        target = [_norm(w) for w in phrase.split() if _norm(w)]
        tokens = [_norm(w.text) for w in words]
        for i in range(len(tokens) - len(target) + 1):
            if tokens[i:i + len(target)] == target:
                return i, i + len(target)
        return None
    # Chinese: match on characters, then map back to tokens.
    joined, owner = "", []
    for idx, w in enumerate(words):
        for ch in w.text:
            joined += ch
            owner.append(idx)
    pos = joined.find(phrase)
    if pos < 0:
        return None
    return owner[pos], owner[pos + len(phrase) - 1] + 1


def _punct_after(words: list[Word], text: str) -> list[bool]:
    """For each spoken word, whether the script has punctuation right after it."""
    flags, cursor = [], 0
    for w in words:
        idx = text.find(w.text, cursor)
        if idx < 0:
            idx = text.lower().find(w.text.lower(), cursor)
        if idx < 0:
            flags.append(False)
            continue
        cursor = idx + len(w.text)
        nxt = text[cursor:cursor + 1]
        flags.append(nxt in PUNCT_BREAK)
    return flags


def _fallback_early_span(words: list[Word], lang: str, max_start: float = 1.35) -> tuple[int, int]:
    """Pick a punchy 1-2 token emphasis span that starts within 0.0-1.35s."""
    early = [i for i, w in enumerate(words) if w.start <= max_start]
    if not early:
        return 0, min(2, len(words))
    if lang == "en":
        content = [i for i in early if _norm(words[i].text) not in EN_STOPWORDS and len(_norm(words[i].text)) >= 3]
        if content:
            a = content[0]
            if a > 4:
                a = early[min(2, len(early) - 1)]
            b = a + 1
            if b < len(words) and b <= early[-1] and len(_norm(words[b].text)) >= 3:
                b += 1
            return a, b
        a = min(1, early[-1])
        return a, min(a + 2, len(words))
    best_a = min(1, early[-1]) if len(early) > 1 else 0
    chars, b = 0, best_a
    while b < len(words) and chars < 4:
        chars += len(words[b].text)
        b += 1
        if chars >= 2:
            break
    return best_a, max(best_a + 1, b)


def build_chunks(
    words: list[Word],
    text: str,
    phrase: str,
    lang: str,
    line_end: float,
    force_early_emphasis: bool = False,
) -> list[Chunk]:
    conf = CFG["captions"]
    if not words:
        return []
    span = _emphasis_span(words, phrase, lang)
    if force_early_emphasis:
        # Guarantee a yellow highlight chunk inside chunk #1 or #2 and within 0.0-1.5s.
        max_pre_units = conf["zh_max_chars"] if lang == "zh" else conf["en_max_words"]
        if span is not None:
            pre_units = sum(len(w.text) if lang == "zh" else 1 for w in words[:span[0]])
            if words[span[0]].start > 1.45 or pre_units > max_pre_units:
                span = None
        if span is None:
            span = _fallback_early_span(words, lang)
    breaks = _punct_after(words, text)
    groups: list[tuple[int, int, bool]] = []
    i = 0
    while i < len(words):
        if span and i == span[0]:
            groups.append((span[0], span[1], True))
            i = span[1]
            continue
        j = i
        size = 0
        while j < len(words):
            if span and j == span[0]:
                break
            unit = len(words[j].text) if lang == "zh" else 1
            limit = conf["zh_max_chars"] if lang == "zh" else conf["en_max_words"]
            if size and size + unit > limit:
                break
            if j > i and words[j].start - words[j - 1].end > 0.35:
                break
            size += unit
            j += 1
            if breaks[j - 1] and not (force_early_emphasis and span and i == 0 and j < span[0]):
                break
        groups.append((i, j, False))
        i = j
    chunks = []
    for gi, (a, b, emph) in enumerate(groups):
        sep = "" if lang == "zh" else " "
        label = sep.join(w.text for w in words[a:b])
        if emph and lang == "en":
            label = label.upper()
        start = words[a].start
        nxt = words[groups[gi + 1][0]].start if gi + 1 < len(groups) else min(words[b - 1].end + 0.3, line_end)
        chunks.append(Chunk(start, max(nxt, start + 0.25), label, emph))
    return chunks


# ---------------------------------------------------------------- rendering

@lru_cache(maxsize=16)
def _font(lang: str, size: int) -> ImageFont.FreeTypeFont:
    name = CFG["captions"]["font_zh" if lang == "zh" else "font_en"]
    return ImageFont.truetype(str(FONTS / name), size)


def _measure(text: str, font, stroke: int) -> tuple[int, int, int, int]:
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    return probe.textbbox((0, 0), text, font=font, stroke_width=stroke)


def _wrap(text: str, lang: str, font, stroke: int, max_w: int) -> list[str]:
    bbox = _measure(text, font, stroke)
    if bbox[2] - bbox[0] <= max_w:
        return [text]
    if lang == "zh":
        mid = len(text) // 2
        return [text[:mid], text[mid:]]
    parts = text.split()
    best = None
    for k in range(1, len(parts)):
        a, b = " ".join(parts[:k]), " ".join(parts[k:])
        width = max(_measure(a, font, stroke)[2], _measure(b, font, stroke)[2])
        if best is None or width < best[0]:
            best = (width, [a, b])
    return best[1] if best else [text]


def render_chunk(chunk: Chunk, lang: str, video_w: int) -> Image.Image:
    """Transparent RGBA image that stays inside the left/right safe area even during pop overshoot."""
    conf = CFG["captions"]
    pop_peak = 1.18 if chunk.emphasis else 1.08
    stroke = conf["stroke_width"] + (2 if chunk.emphasis else 0)
    pad = stroke * 2 + 12
    max_w = int(video_w * (1 - 2 * conf["safe_margin"]) / pop_peak) - pad * 2
    size = int(conf["font_size"] * (conf["emphasis_scale"] if chunk.emphasis else 1.0))
    color = conf["emphasis_color"] if chunk.emphasis else conf["color"]
    while True:
        font = _font(lang, size)
        lines = _wrap(chunk.text, lang, font, stroke, max_w)
        widths = [(_measure(ln, font, stroke)) for ln in lines]
        if max(b[2] - b[0] for b in widths) <= max_w or size <= 44:
            break
        size -= 4
    line_h = int(size * 1.22)
    w = max(b[2] - b[0] for b in widths) + pad * 2
    h = line_h * len(lines) + pad * 2
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw, sdraw = ImageDraw.Draw(img), ImageDraw.Draw(shadow)
    for k, (ln, bbox) in enumerate(zip(lines, widths)):
        x = (w - (bbox[2] - bbox[0])) // 2 - bbox[0]
        y = pad + k * line_h - bbox[1] + (line_h - (bbox[3] - bbox[1])) // 2
        sdraw.text((x + 4, y + 6), ln, font=font, fill=(0, 0, 0, 170), stroke_width=stroke,
                   stroke_fill=(0, 0, 0, 170))
        draw.text((x, y), ln, font=font, fill=color, stroke_width=stroke,
                  stroke_fill=conf["stroke_color"])
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    return Image.alpha_composite(shadow, img)
