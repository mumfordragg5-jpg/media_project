"""Thin google-genai wrapper: JSON text, vision scoring, audio check, image and music."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from . import settings
from .settings import CFG, log

RETRIES = 5


def _client(timeout_ms: int = 90_000):
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=settings.gemini_key(),
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def _parse_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
        if match:
            return json.loads(match.group(1))
        raise


def generate_json(prompt: str | list, model: str | None = None, temperature: float = 0.7) -> Any:
    """Ask for JSON; retries on network errors and malformed output."""
    from google.genai import types

    model = model or CFG["llm"]["script_model"]
    last: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        try:
            with _client() as client:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=16384,
                        response_mime_type="application/json",
                    ),
                )
            return _parse_json(response.text)
        except Exception as exc:  # network, quota, bad JSON
            last = exc
            msg = str(exc)
            log(f"[warn] gemini {model} attempt {attempt}/{RETRIES}: {msg[:200]}")
            delay = 6 * attempt if "429" in msg or "RESOURCE_EXHAUSTED" in msg else 2 * attempt
            time.sleep(delay)
    raise RuntimeError(f"Gemini call failed: {last}")


def score_frames(frames: list[bytes], shot: dict, animal: str) -> dict:
    """Relevance of a clip (as 1-2 JPEG frames) to one storyboard shot, 0-10."""
    from google.genai import types

    hook_rule = (
        "\nHOOK SHOT (0-3s) EXTRA REQUIREMENT: The animal MUST fill >= 50% of the frame with strong "
        "close-up presence or clear dynamic motion; deduct 3 if the animal is tiny or distant."
        if shot.get("is_hook") else ""
    )
    prompt = f"""You are a strict video editor checking stock footage for an animal Shorts video.
The frames below come from ONE candidate clip (sampled at different times).

Storyboard shot the clip must illustrate:
- Animal: {animal}
- Narration over this shot: "{shot.get('line', '')}"
- Required visual: {shot.get('visual', '')}
- Must clearly show: {shot.get('must_show', '')}
- Framing: {shot.get('framing', '')}{hook_rule}

Score 0-10 how well the clip supports THIS narration line:
10 = exactly the required subject/body part/action, clearly visible, vivid natural color, good quality.
7  = clearly the right animal AND the required subject/action is visible, natural full color, acceptable framing.
4  = right animal but the required detail/action is not visible (generic shot).
0  = wrong animal, no animal, or misleading.
COLOR CONSISTENCY RULE (strict): Set "is_color_vivid": false and score AT MOST 2 if the clip is
black-and-white, grayscale, monochrome, sepia, or has a heavy desaturated/washed-out gray filter.
Deduct 3 if there is burned-in text, logo or watermark. Deduct 2 if blurry or very dark.
Deduct 3 if the required animal/subject is missing from any of the frames (e.g. runs out of frame), since the clip will be cropped vertically to 9:16.
Score 0 if any other animal species is the main subject.

Reply JSON only: {{"score": <int 0-10>, "animal_ok": <bool>, "shows_required": <bool>,
"is_color_vivid": <bool>, "has_text_or_watermark": <bool>,
"best_frame": <int 1-based index of best matching frame>,
"subject_x": <float 0.0-1.0 horizontal centre of the required subject in that frame; 0.5 if unsure>,
"reason": "<max 20 words>"}}"""
    parts: list = [types.Part.from_bytes(data=f, mime_type="image/jpeg") for f in frames]
    parts.append(prompt)
    try:
        data = generate_json(parts, model=CFG["llm"]["vision_model"], temperature=0.1)
        data["score"] = int(round(float(data.get("score", 0))))
        if data.get("animal_ok") is False or data.get("is_color_vivid") is False:
            data["score"] = min(data["score"], 2)
        return data
    except Exception as exc:
        return {"score": 0, "reason": f"scoring failed: {str(exc)[:80]}"}


def check_animal_sound(audio: bytes, animal: str, sound: str) -> dict:
    """Does this audio snippet contain a clean <animal> <sound>? 0-10."""
    from google.genai import types

    prompt = f"""Listen to this audio clip taken from a stock video.
Does it contain a clear, natural {animal} {sound} sound?
Score 0-10: 10 = clean, clearly the {animal} making a {sound}; 7 = clearly audible with
mild background noise; 3 = faint or ambiguous; 0 = absent. Score at most 2 if there is
music, human speech or loud wind/traffic.
Reply JSON only: {{"score": <int>, "start_sec": <float, where the sound starts>,
"reason": "<max 15 words>"}}"""
    try:
        data = generate_json(
            [types.Part.from_bytes(data=audio, mime_type="audio/wav"), prompt],
            model=CFG["llm"]["vision_model"], temperature=0.1,
        )
        data["score"] = int(round(float(data.get("score", 0))))
        return data
    except Exception as exc:
        return {"score": 0, "reason": f"audio check failed: {str(exc)[:80]}"}


def generate_image(prompt: str, aspect: str = "9:16") -> bytes | None:
    from google.genai import types

    models = CFG["llm"].get("image_models") or [CFG["llm"].get("image_model")]
    for attempt, model in enumerate([m for m in models for _ in range(3)], 1):
        try:
            with _client() as client:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio=aspect),
                    ),
                )
            cands = getattr(response, "candidates", None) or []
            parts = getattr(getattr(cands[0], "content", None), "parts", None) if cands else None
            for part in parts or []:
                if part.inline_data and part.inline_data.data:
                    return part.inline_data.data
            raise RuntimeError("response contained no image data")
        except Exception as exc:
            log(f"[warn] image gen {model} attempt {attempt}: {str(exc)[:200]}")
            time.sleep(2.5)
    return None


def generate_music(prompt: str) -> tuple[bytes, str] | None:
    """(audio bytes, mime type) from the configured music model."""
    model = CFG["llm"].get("music_model")
    if not model:
        return None
    for attempt in range(1, RETRIES + 1):
        try:
            with _client() as client:
                response = client.models.generate_content(model=model, contents=prompt)
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    return part.inline_data.data, part.inline_data.mime_type or "audio/mpeg"
        except Exception as exc:
            log(f"[warn] music gen attempt {attempt}/{RETRIES}: {str(exc)[:200]}")
            time.sleep(2 * attempt)
    return None
