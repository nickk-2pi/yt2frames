"""Download the best *video-only* stream with yt-dlp.

Slides don't need audio, and grabbing the video-only stream means no
ffmpeg merge step is needed (PyAV decodes the file directly).
"""

from __future__ import annotations

import glob
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yt_dlp


@dataclass
class VideoSource:
    path: Path
    video_id: str
    title: str
    url: str | None  # original web page URL (None for local files)
    format_note: str = ""
    proxy: Path | None = None  # low-res copy used for analysis
    subtitle: Path | None = None   # downloaded caption file (json3/vtt/srt)
    subtitle_note: str = ""        # e.g. "en (manual)" / "en-orig (auto-generated)"


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s, re.I))


def _js_runtimes() -> dict:
    # YouTube now needs a JS runtime to solve its player challenges.
    rt = {"deno": {}}
    if shutil.which("node"):
        rt["node"] = {}
    if shutil.which("bun"):
        rt["bun"] = {}
    return rt


def pick_subtitle(info: dict, langs: list[str]) -> tuple[str, bool] | None:
    """Choose a caption track: human-made subtitles in a wanted language first,
    then auto-generated captions, then the video's original-language captions.
    Returns (language key, is_auto)."""
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    auto = info.get("automatic_captions") or {}
    for lang in langs:
        for k in manual:
            if k == lang or k.startswith(lang + "-"):
                return k, False
    for lang in langs:
        for k in (f"{lang}-orig", lang):
            if k in auto:
                return k, True
    # Nothing in the wanted language: fall back to the original language.
    orig = [k for k in auto if k.endswith("-orig")]
    if orig:
        return orig[0], True
    if manual:
        return next(iter(manual)), False
    return None


def download(url: str, work_dir: Path, cookies_from_browser: str | None = None,
             max_height: int | None = None, sub_langs: list[str] | None = None,
             skip_video: bool = False) -> VideoSource:
    work_dir.mkdir(parents=True, exist_ok=True)

    # Prefer SDR (HDR would look washed out without tone mapping), then the
    # highest resolution, then yt-dlp's default ordering (fps, codec, bitrate).
    fmt_sort = ["hdr:SDR", "res" if not max_height else f"res:{max_height}"]

    opts: dict = {
        "format": "bv/b",              # best video-only, else best combined
        "format_sort": fmt_sort,
        "outtmpl": {"default": str(work_dir / "%(id)s.f%(format_id)s.%(ext)s")},
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "noprogress": False,
        "js_runtimes": _js_runtimes(),
        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    if skip_video:
        opts["skip_download"] = True

    with yt_dlp.YoutubeDL(opts) as ydl:
        # Extract first, choose the caption track ourselves, then download video
        # and captions in one go (one set of requests to YouTube).
        info = ydl.extract_info(url, download=False, process=False)
        if info.get("_type") in ("playlist", "multi_video"):
            raise SystemExit("Playlists are not supported - pass a single video URL.")
        sub = pick_subtitle(info, sub_langs) if sub_langs else None
        if sub:
            ydl.params.update(writesubtitles=True, writeautomaticsub=sub[1],
                              subtitleslangs=[sub[0]], subtitlesformat="json3/vtt/srt/best")
        info = ydl.process_ie_result(info, download=True)
        rd = (info.get("requested_downloads") or [info])[0]
        path = Path(rd.get("filepath") or rd.get("_filename") or ydl.prepare_filename(info))

    sub_path, sub_note = None, ""
    if sub:
        rs = (info.get("requested_subtitles") or {}).get(sub[0]) or {}
        if rs.get("filepath") and Path(rs["filepath"]).exists():
            sub_path = Path(rs["filepath"])
            sub_note = f"{sub[0]} ({'auto-generated' if sub[1] else 'manual'})"

    note = (f"{info.get('format_id')} {info.get('width')}x{info.get('height')} "
            f"{info.get('vcodec')} {info.get('fps')}fps ~{info.get('tbr')}kbps")
    return VideoSource(path=path, video_id=info.get("id", path.stem),
                       title=info.get("title", path.stem),
                       url=info.get("webpage_url", url), format_note=note,
                       subtitle=sub_path, subtitle_note=sub_note)


def download_proxy(url: str, work_dir: Path, cookies_from_browser: str | None = None) -> Path | None:
    """Small (~480p, cheap-to-decode) stream used only for slide *detection*.
    The full-quality stream is then decoded just at the chosen timestamps."""
    opts: dict = {
        "format": "bv[height<=480][vcodec^=avc1]/bv[height<=480][vcodec^=vp]/bv[height<=480]",
        "format_sort": ["res:480"],
        "outtmpl": {"default": str(work_dir / "%(id)s.proxy.f%(format_id)s.%(ext)s")},
        "noplaylist": True, "quiet": True, "noprogress": True,
        "js_runtimes": _js_runtimes(), "retries": 10, "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
    }
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            rd = (info.get("requested_downloads") or [info])[0]
            return Path(rd.get("filepath") or ydl.prepare_filename(info))
    except Exception as e:  # not fatal - fall back to analysing the full stream
        print(f"    (no proxy stream: {e})")
        return None


SUB_EXTS = (".json3", ".vtt", ".srt")


def local(path_str: str) -> VideoSource:
    p = Path(path_str).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f"File not found: {p}")
    # Pick up a sidecar caption file: video.srt, video.en.vtt, ...
    sub = next((c for c in sorted(p.parent.glob(f"{glob.escape(p.stem)}*"))
                if c.suffix.lower() in SUB_EXTS), None)
    return VideoSource(path=p, video_id=p.stem, title=p.stem, url=None,
                       subtitle=sub, subtitle_note=f"sidecar {sub.name}" if sub else "")
