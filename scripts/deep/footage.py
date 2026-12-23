"""Footage: Pixabay + Pexels search, Gemini frame scoring, Ken Burns fallback."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlencode

import requests

from . import gemini, settings
from .settings import CACHE, CFG, log

SEARCH_CACHE = CACHE / "search"
CLIP_CACHE = CACHE / "clips"
FRAME_CACHE = CACHE / "frames"
SCORE_FILE = CACHE / "scores.json"
_score_lock = threading.Lock()
_warned_sources: set[str] = set()
HTTP_TIMEOUT = (15, 120)

ANIMAL_TAG_SYNONYMS = {
    "cat": {"cat", "cats", "kitten", "kittens", "kitty", "feline", "tabby"},
    "dog": {"dog", "dogs", "puppy", "puppies", "canine", "hound"},
    "rabbit": {"rabbit", "rabbits", "bunny", "bunnies", "hare"},
    "horse": {"horse", "horses", "pony", "foal", "stallion", "mare", "equine"},
    "bird": {"bird", "birds", "avian"},
    "parrot": {"parrot", "parrots", "macaw", "cockatoo", "budgie", "parakeet"},
    "owl": {"owl", "owls"},
    "octopus": {"octopus", "octopuses", "cephalopod", "tentacle", "tentacles"},
    "bee": {"bee", "bees", "bumblebee", "honeybee"},
    "fox": {"fox", "foxes"},
    "wolf": {"wolf", "wolves"},
    "bear": {"bear", "bears", "cub"},
}


def _tags_match_animal(tags: str, animal: str) -> bool:
    tokens = set(re.findall(r"[a-z]+", tags.lower()))
    root = animal.lower().strip()
    singular = root[:-1] if root.endswith("s") and len(root) > 3 else root
    allowed = ANIMAL_TAG_SYNONYMS.get(singular, {singular, singular + "s", root})
    return bool(tokens & allowed)


@dataclass
class Clip:
    source: str
    id: str
    page_url: str
    author: str
    tags: str
    duration: float
    width: int
    height: int
    preview_url: str
    hd_url: str
    hd_width: int = 0
    hd_height: int = 0
    query: str = ""

    @property
    def key(self) -> str:
        return f"{self.source}:{self.id}"


@dataclass
class ShotPick:
    kind: str                     # "video" | "kenburns" | "reuse"
    path: str
    score: int
    reason: str
    clip: dict | None = None
    focus_time: float = 0.0       # seconds into the clip where the subject is best
    subject_x: float = 0.5        # horizontal centre of the subject (0-1)
    tried: list = field(default_factory=list)
    has_audio: bool = False


# ---------------------------------------------------------------- search

def _cached_get(url: str, headers: dict | None, cache_name: str) -> dict:
    SEARCH_CACHE.mkdir(parents=True, exist_ok=True)
    path = SEARCH_CACHE / f"{cache_name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    last: Exception | None = None
    for attempt in range(1, 5):
        try:
            resp = requests.get(url, headers=headers or {}, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            path.write_text(json.dumps(data), encoding="utf-8")
            return data
        except Exception as exc:
            last = exc
            time.sleep(1.2 * attempt)
    raise RuntimeError(f"GET failed after retries: {last}")


def search_pixabay(query: str, animal: str) -> list[Clip]:
    keys = settings.stock_keys("pixabay")
    if not keys:
        return []
    params = {"key": keys[0], "q": query, "per_page": 30, "safesearch": "true",
              "video_type": "film"}
    digest = hashlib.md5(f"pixabay|{query}".encode()).hexdigest()
    data = _cached_get(f"https://pixabay.com/api/videos/?{urlencode(params)}", None, digest)
    clips = []
    for hit in data.get("hits", []):
        tags = hit.get("tags", "")
        # Pixabay tags are reliable enough to drop clips that are not this animal.
        if not _tags_match_animal(tags, animal):
            continue
        videos = hit.get("videos", {})
        preview = videos.get("tiny") or videos.get("small") or {}
        large, medium = videos.get("large") or {}, videos.get("medium") or {}
        # 4K crops cleanly to 1080x1920; skip it when the file is huge.
        hd = large if large.get("url") and 0 < large.get("size", 0) <= 80e6 else medium
        if not preview.get("url") or not hd.get("url"):
            continue
        clips.append(Clip(
            source="pixabay", id=str(hit["id"]), page_url=hit.get("pageURL", ""),
            author=hit.get("user", ""), tags=tags, duration=float(hit.get("duration", 0)),
            width=int(medium.get("width") or preview.get("width") or 0),
            height=int(medium.get("height") or preview.get("height") or 0),
            preview_url=preview["url"], hd_url=hd["url"],
            hd_width=int(hd.get("width") or 0), hd_height=int(hd.get("height") or 0), query=query,
        ))
    return clips


def search_pexels(query: str, animal: str) -> list[Clip]:
    keys = settings.stock_keys("pexels")
    if not keys:
        if "pexels" not in _warned_sources:
            _warned_sources.add("pexels")
            log("[note] Pexels API key not configured (set PEXELS_API_KEY or pexels_api_keys in config.toml); using remaining sources")
        return []
    params = {"query": query, "per_page": 20, "size": "medium"}
    digest = hashlib.md5(f"pexels|{query}".encode()).hexdigest()
    data = _cached_get(f"https://api.pexels.com/videos/search?{urlencode(params)}",
                       {"Authorization": keys[0]}, digest)
    clips = []
    for video in data.get("videos", []):
        files = [f for f in video.get("video_files", []) if f.get("link") and f.get("width")]
        if not files:
            continue
        files.sort(key=lambda f: f["width"] * f["height"])
        preview = next((f for f in files if min(f["width"], f["height"]) >= 360), files[0])
        portrait = video.get("height", 0) > video.get("width", 0)
        need = 1920 if portrait else 1920  # height needed for a clean 9:16 crop
        hd = next((f for f in files if f["height"] >= need), files[-1])
        slug = video.get("url", "").rstrip("/").split("/")[-1]
        clips.append(Clip(
            source="pexels", id=str(video["id"]), page_url=video.get("url", ""),
            author=(video.get("user") or {}).get("name", ""), tags=slug.replace("-", " "),
            duration=float(video.get("duration", 0)), width=int(video.get("width", 0)),
            height=int(video.get("height", 0)), preview_url=preview["link"], hd_url=hd["link"],
            hd_width=int(hd["width"]), hd_height=int(hd["height"]), query=query,
        ))
    return clips


SEARCHERS = {"pixabay": search_pixabay, "pexels": search_pexels}


def candidates_for(line: dict, animal: str, min_duration: float) -> list[Clip]:
    """Round-robin over queries × sources, de-duplicated, best-ranked first."""
    pools: list[list[Clip]] = []
    for query in line["queries"]:
        for source in CFG["footage"]["sources"]:
            try:
                pools.append(SEARCHERS[source](query, animal))
            except Exception as exc:
                log(f"[warn] {source} search '{query}' failed: {str(exc)[:120]}")
    must = set(re.findall(r"[a-z]+", line.get("must_show", "").lower()))
    seen, ordered = set(), []
    depth = max((len(p) for p in pools), default=0)
    for rank in range(depth):
        for pool in pools:
            if rank < len(pool):
                clip = pool[rank]
                if clip.key in seen or clip.duration < min(min_duration, 6):
                    continue
                seen.add(clip.key)
                ordered.append(clip)
    # Stable boost for clips whose tags mention the required detail.
    ordered.sort(key=lambda c: -len(must & set(re.findall(r"[a-z]+", c.tags.lower()))))
    return ordered


# ---------------------------------------------------------------- download + frames

def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
    }
    last: Exception | None = None
    for attempt in range(1, 6):
        try:
            with requests.get(url, stream=True, timeout=HTTP_TIMEOUT, headers=headers) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        if chunk:
                            fh.write(chunk)
            if tmp.exists() and tmp.stat().st_size > 10_000:
                tmp.replace(dest)
                return dest
            raise RuntimeError("downloaded file too small")
        except Exception as exc:
            last = exc
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            time.sleep(1.0 * attempt)
    # Fallback to Windows curl.exe which handles TLS/proxy handshakes more gracefully.
    try:
        res = subprocess.run(
            ["curl.exe", "-fsSL", "--retry", "3", "--max-time", "120", "-o", str(tmp), url],
            capture_output=True, text=True, timeout=150,
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 10_000:
            tmp.replace(dest)
            return dest
    except Exception:
        pass
    raise RuntimeError(f"download failed: {last}")


def extract_frames(video: Path, count: int, duration: float) -> list[tuple[float, bytes]]:
    FRAME_CACHE.mkdir(parents=True, exist_ok=True)
    marks = [0.3, 0.7] if count >= 2 else [0.5]
    frames = []
    for mark in marks:
        t = max(0.2, duration * mark)
        out = FRAME_CACHE / f"{video.stem}_{int(t * 10)}.jpg"
        if not out.exists():
            settings.run_ffmpeg(["-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                                 "-vf", "scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)'",
                                 "-q:v", "4", str(out)])
        frames.append((t, out.read_bytes()))
    return frames


def _load_scores() -> dict:
    if SCORE_FILE.exists():
        try:
            return json.loads(SCORE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_score(key: str, value: dict) -> None:
    with _score_lock:
        scores = _load_scores()
        scores[key] = value
        SCORE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SCORE_FILE.write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding="utf-8")


def _is_desaturated(frames: list[bytes]) -> bool:
    """Fast local check: reject black-and-white, grayscale, or heavily desaturated clips."""
    import numpy as np
    from PIL import Image

    if not frames:
        return False
    means, p95s = [], []
    for raw in frames:
        try:
            hsv = np.asarray(Image.open(io.BytesIO(raw)).convert("HSV"), dtype=np.float32)
            sat = hsv[:, :, 1]
            means.append(float(np.mean(sat)))
            p95s.append(float(np.percentile(sat, 95)))
        except Exception:
            return False
    return bool(means) and max(means) < 16.0 and max(p95s) < 32.0


def _shot_hash(line: dict, is_hook: bool = False) -> str:
    text = "|".join([
        line.get("en", ""), line.get("visual", ""), line.get("must_show", ""),
        "hook_color_v2" if is_hook else "color_v2",
    ])
    return hashlib.md5(text.encode()).hexdigest()[:10]


def score_clip(clip: Clip, line: dict, animal: str, is_hook: bool = False) -> dict:
    key = f"{clip.key}|{_shot_hash(line, is_hook=is_hook)}"
    cached = _load_scores().get(key)
    if cached and not str(cached.get("reason", "")).startswith(("download/frames failed", "scoring failed")):
        return cached
    try:
        preview = download(clip.preview_url, CLIP_CACHE / f"{clip.source}_{clip.id}_preview.mp4")
        info = settings.probe(preview)
        frames = extract_frames(preview, CFG["footage"]["frames_per_clip"],
                                info["duration"] or clip.duration)
    except Exception as exc:
        # Never cache transient network errors as permanent score 0.
        return {"score": 0, "reason": f"download/frames failed: {str(exc)[:80]}"}
    if _is_desaturated([f for _, f in frames]):
        result = {
            "score": 1, "animal_ok": True, "is_color_vivid": False,
            "focus_time": frames[0][0], "subject_x": 0.5,
            "reason": "filtered out: black-and-white or heavily desaturated clip",
        }
        _save_score(key, result)
        return result
    shot = {"line": line["en"], "visual": line["visual"],
            "must_show": line["must_show"], "framing": line.get("framing", ""),
            "is_hook": is_hook}
    result = gemini.score_frames([f for _, f in frames], shot, animal)
    best = int(result.get("best_frame") or 1) - 1
    best = min(max(best, 0), len(frames) - 1)
    result["focus_time"] = frames[best][0]
    try:
        result["subject_x"] = min(max(float(result.get("subject_x", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        result["subject_x"] = 0.5
    if not str(result.get("reason", "")).startswith("scoring failed"):
        _save_score(key, result)
    return result


# ---------------------------------------------------------------- Ken Burns fallback

def kenburns_still(line: dict, animal: str, out_dir: Path, index: int) -> ShotPick | None:
    prompt = (f"{line.get('still_prompt') or line['visual']}. Full natural color photorealistic "
              f"photograph of a real {animal}, vertical 9:16 composition, the {line['must_show']} "
              "clearly in frame, natural light, sharp focus, strictly NO inanimate objects "
              "floating, suspended, or frozen mid-fall (like treats dropped in mid-air), "
              "no text, no watermark, no black-and-white filter, no other animals.")
    for attempt in range(1, 3):
        data = gemini.generate_image(prompt)
        if not data:
            return None
        path = out_dir / f"still_{index:02d}_{attempt}.png"
        from PIL import Image

        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.save(path)
        thumb = io.BytesIO()
        img.copy().resize((360, int(360 * img.height / img.width))).save(thumb, "JPEG", quality=85)
        shot = {"line": line["en"], "visual": line["visual"], "must_show": line["must_show"],
                "framing": line.get("framing", "")}
        verdict = gemini.score_frames([thumb.getvalue()], shot, animal)
        log(f"    AI still attempt {attempt}: score {verdict.get('score')} ({verdict.get('reason', '')})")
        if verdict.get("score", 0) >= CFG["footage"]["min_score"]:
            return ShotPick("kenburns", str(path), verdict["score"],
                            "AI still + Ken Burns: " + verdict.get("reason", ""))
    return None


# ---------------------------------------------------------------- selection

def _hook_synonym_groups(animal: str, line: dict) -> list[list[str]]:
    """Extra close-up / dynamic query groups tried before ever falling back to AI still on Shot 1."""
    must = re.sub(r"[^a-z\s]", "", line.get("must_show", "").lower()).strip()
    must_words = [w for w in must.split() if w != animal.lower() and len(w) > 2][:2]
    detail = " ".join(must_words)
    g1 = [q for q in [f"{animal} {detail} close up".strip(), f"{animal} face close up", f"{animal} eyes close up"] if q]
    g2 = [f"{animal} close up", f"{animal} portrait", f"{animal} moving"]
    g3 = [f"{animal} wildlife close up", f"{animal} nature", f"{animal}"]
    return [g1, g2, g3]


def pick_footage(lines: list[dict], animal: str, durations: list[float], work: Path) -> list[ShotPick]:
    """One verified shot per narration line (Shot 1 strictly prefers vivid real dynamic video)."""
    conf = CFG["footage"]
    min_score, per_shot = conf["min_score"], conf["max_candidates"]
    cands = [candidates_for(ln, animal, d) for ln, d in zip(lines, durations)]
    for i, (ln, cs) in enumerate(zip(lines, cands)):
        log(f"  shot {i + 1}: {len(cs)} stock candidates for \"{ln['visual'][:60]}\"")

    scored: list[list[tuple[Clip, dict]]] = [[] for _ in lines]

    def run_batch(batch: list[tuple[int, Clip]]):
        with ThreadPoolExecutor(conf["score_workers"]) as pool:
            results = list(pool.map(
                lambda item: (item[0], item[1], score_clip(item[1], lines[item[0]], animal, is_hook=(item[0] == 0))),
                batch,
            ))
        for i, clip, res in results:
            scored[i].append((clip, res))

    # Round 1: top candidates of every shot; round 2: next batch for shots still failing.
    run_batch([(i, c) for i, cs in enumerate(cands) for c in cs[:per_shot]])
    retry = [(i, c) for i, cs in enumerate(cands)
             if not any(r["score"] >= min_score for _, r in scored[i]) for c in cs[per_shot:per_shot * 2]]
    if retry:
        log(f"  round 2: scoring {len(retry)} more candidates for weak shots")
        run_batch(retry)

    # Hook protection (0-3s): force trying up to 3 synonym/close-up query groups for Shot 1
    # before ever allowing AI still fallback.
    if lines and not any(r["score"] >= min_score for _, r in scored[0]):
        tried_keys = {c.key for c, _ in scored[0]}
        for gi, group in enumerate(_hook_synonym_groups(animal, lines[0]), 1):
            extra_line = {**lines[0], "queries": group}
            fresh = [c for c in candidates_for(extra_line, animal, durations[0]) if c.key not in tried_keys][:4]
            if not fresh:
                continue
            log(f"  [hook] shot 1 extra real-video search group {gi}/3 ({', '.join(group)}): scoring {len(fresh)} clips")
            for c in fresh:
                tried_keys.add(c.key)
            run_batch([(0, c) for c in fresh])
            if any(r["score"] >= min_score for _, r in scored[0]):
                log(f"  [hook] shot 1 matched real colorful video in extra group {gi}/3!")
                break

    picks: list[ShotPick | None] = [None] * len(lines)
    used: set[str] = set()
    # Shot 1 (hook) ALWAYS picks first so it gets the strongest colorful real video;
    # remaining shots pick from hardest (fewest passing clips) to easiest.
    rest = sorted(range(1, len(lines)), key=lambda i: sum(r["score"] >= min_score for _, r in scored[i]))
    order = ([0] if lines else []) + rest
    for i in order:
        passing = sorted((x for x in scored[i] if x[1]["score"] >= min_score and x[0].key not in used),
                         key=lambda x: -x[1]["score"])
        tried = [{"clip": c.key, "score": r["score"], "reason": r.get("reason", "")}
                 for c, r in sorted(scored[i], key=lambda x: -x[1]["score"])]
        if passing:
            clip, res = passing[0]
            used.add(clip.key)
            picks[i] = ShotPick("video", "", res["score"], res.get("reason", ""), asdict(clip),
                                res.get("focus_time", 0.0), res.get("subject_x", 0.5), tried)
            continue
        log(f"  shot {i + 1}: no stock clip >= {min_score} (best "
            f"{tried[0]['score'] if tried else '-'}), trying fallback")
        fallback = kenburns_still(lines[i], animal, work, i) if conf.get("kenburns_fallback") else None
        if fallback:
            fallback.tried = tried
            picks[i] = fallback
    # Last resort: reuse a verified clip from the same role (never an unverified one).
    for i, pick in enumerate(picks):
        if pick is None:
            same_role = [p for j, p in enumerate(picks) if p and p.kind == "video"
                         and lines[j]["role"] == lines[i]["role"]]
            donor = same_role[0] if same_role else next((p for p in picks if p and p.kind == "video"), None)
            if donor is None:
                raise RuntimeError("no verified footage at all; check network / API keys")
            picks[i] = ShotPick("reuse", "", donor.score, "reused verified clip (no match found)",
                                donor.clip, donor.focus_time, donor.subject_x)
    # Download HD renditions of the chosen clips.
    for i, pick in enumerate(picks):
        if pick.kind in ("video", "reuse"):
            clip = pick.clip
            dest = CLIP_CACHE / f"{clip['source']}_{clip['id']}_hd.mp4"
            log(f"  shot {i + 1}: {pick.kind} {clip['source']} #{clip['id']} score {pick.score} – {pick.reason}")
            try:
                pick.path = str(download(clip["hd_url"], dest))
            except Exception as exc:
                log(f"[warn] HD download failed ({exc}); using preview rendition")
                pick.path = str(CLIP_CACHE / f"{clip['source']}_{clip['id']}_preview.mp4")
            pick.has_audio = settings.probe(Path(pick.path))["has_audio"]
        else:
            log(f"  shot {i + 1}: Ken Burns still, score {pick.score}")
    return picks
