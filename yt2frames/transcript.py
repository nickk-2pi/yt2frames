"""Transcripts: parse YouTube caption files, write .txt/.srt, and line the
spoken text up with the slides that were on screen at the time."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str


# ---------------------------------------------------------------- parsing

def _parse_json3(data: dict) -> list[Cue]:
    cues: list[Cue] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        start = ev.get("tStartMs", 0) / 1000
        cues.append(Cue(start, start + ev.get("dDurationMs", 0) / 1000, text))
    return cues


_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"


def _ts(m, off=0) -> float:
    h, mi, s, ms = (m.group(off + i) for i in range(1, 5))
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000


def _parse_vtt_srt(text: str) -> list[Cue]:
    """WebVTT and SRT. Handles YouTube's 'rolling' auto-caption VTT, where each
    cue repeats the previous line, by dropping lines already emitted."""
    # Parsed line by line: YouTube VTT uses lines containing just a space inside
    # cues, so splitting on "blank" lines is not safe.
    raw: list[tuple[float, float, list[str]]] = []
    for line in text.replace("\r", "").split("\n"):
        m = re.search(_TS + r"\s*-->\s*" + _TS, line)
        if m:
            prev = raw[-1][2] if raw else []
            if len(prev) >= 2 and prev[-1].strip().isdigit() and not prev[-2].strip():
                raw[-1][2].pop()          # SRT sequence number of this cue
            raw.append((_ts(m), _ts(m, 4), []))
        elif raw:
            raw[-1][2].append(line)

    cues: list[Cue] = []
    last_line = None
    for start, end, lines in raw:
        out = []
        for l in lines:
            l = html.unescape(re.sub(r"<[^>]+>", "", l)).strip()
            if l and l != last_line:
                out.append(l)
                last_line = l
        if out:
            cues.append(Cue(start, end, " ".join(out)))
    return cues


def load(path: Path) -> list[Cue]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json3":
        cues = _parse_json3(json.loads(raw))
    else:
        cues = _parse_vtt_srt(raw)
    cues.sort(key=lambda c: c.start)
    return cues


# ---------------------------------------------------------------- writing

def _srt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def _hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def write_srt(cues: list[Cue], path: Path):
    parts = []
    for i, c in enumerate(cues, 1):
        end = c.end
        if i < len(cues) and cues[i].start > c.start:
            end = min(end, cues[i].start)   # auto-captions overlap (2-line window)
        end = max(end, c.start + 0.3)
        parts.append(f"{i}\n{_srt_ts(c.start)} --> {_srt_ts(end)}\n{c.text}\n")
    path.write_text("\n".join(parts), encoding="utf-8")


def paragraphs(cues: list[Cue], soft: int = 350, hard: int = 700) -> list[tuple[float, str]]:
    """Group cues into readable paragraphs (break on pauses / length)."""
    paras: list[tuple[float, str]] = []
    cur: list[str] = []
    cur_start = prev_end = 0.0
    for c in cues:
        length = sum(len(x) + 1 for x in cur)
        pause = c.start - prev_end
        if cur and (length >= hard or (length >= soft and (pause > 1.0 or cur[-1].endswith((".", "?", "!"))))):
            paras.append((cur_start, " ".join(cur)))
            cur = []
        if not cur:
            cur_start = c.start
        cur.append(c.text)
        prev_end = max(prev_end, c.end)
    if cur:
        paras.append((cur_start, " ".join(cur)))
    return paras


def write_txt(cues: list[Cue], path: Path, title: str, url: str | None, note: str):
    out = [title, url or "", f"Captions: {note}", ""]
    for t, p in paragraphs(cues):
        out.append(f"[{_hms(t)}] {p}\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------- slides

def assign_to_slides(cues: list[Cue], slides) -> tuple[list[Cue], list[list[Cue]]]:
    """Attach each cue to the slide on screen when it was spoken (the slide whose
    most recent appearance started before it). Returns (intro cues, per-slide cues)."""
    timeline = sorted((seg.t0, i) for i, sl in enumerate(slides) for seg in sl.segments)
    per_slide: list[list[Cue]] = [[] for _ in slides]
    intro: list[Cue] = []
    j = -1
    for c in cues:
        while j + 1 < len(timeline) and timeline[j + 1][0] <= c.start + 0.25:
            j += 1
        (intro if j < 0 else per_slide[timeline[j][1]]).append(c)
    return intro, per_slide


def join_text(cues: list[Cue]) -> str:
    return re.sub(r"\s+", " ", " ".join(c.text for c in cues)).strip()
