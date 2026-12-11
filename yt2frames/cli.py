"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import img2pdf
from PIL import Image

from . import download as dl
from . import transcript as tr
from .analyze import Params, analyze
from .extract import render_slides


def _hms(t: float, sep=":") -> str:
    t = int(round(t))
    return f"{t // 3600:02d}{sep}{t % 3600 // 60:02d}{sep}{t % 60:02d}"


def _time_arg(s: str) -> float:
    parts = [float(x) for x in s.split(":")]
    v = 0.0
    for x in parts:
        v = v * 60 + x
    return v


def _rect_arg(s: str) -> tuple[float, float, float, float]:
    """x,y,w,h as fractions (0-1) or percentages (e.g. 70%,70%,30%,30%)."""
    vals = []
    for part in re.split(r"[,:]", s):
        part = part.strip()
        vals.append(float(part[:-1]) / 100 if part.endswith("%") else float(part))
    if len(vals) != 4 or any(v < 0 or v > 1 for v in vals):
        raise argparse.ArgumentTypeError("expected x,y,w,h as fractions 0-1 or percentages")
    return tuple(vals)  # type: ignore[return-value]


def _read_sources(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.search(r"https?://\S+", line)
        out.append(m.group(0) if m else re.sub(r"^\d+[.)]\s*", "", line))
    return out


def _safe(s: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", s).strip(" .")[:80] or "video"


def _yt_link(url: str | None, t: float) -> str | None:
    if not url:
        return None
    joiner = "&" if "?" in url else "?"
    return f"{url}{joiner}t={int(t)}s"


def _write_transcript(vs, out_dir: Path) -> list:
    """Write transcript.txt / .srt and return the parsed cues ([] if none)."""
    if not vs.subtitle:
        print("    No captions available for this video.", file=sys.stderr)
        return []
    cues = tr.load(vs.subtitle)
    if not cues:
        print(f"    Caption file {vs.subtitle.name} was empty.", file=sys.stderr)
        return []
    tr.write_txt(cues, out_dir / "transcript.txt", vs.title, vs.url, vs.subtitle_note)
    tr.write_srt(cues, out_dir / "transcript.srt")
    print(f"    Transcript: {len(cues)} captions, {vs.subtitle_note}", file=sys.stderr)
    return cues


def process(src: str, args) -> Path:
    out_root = Path(args.out)
    sub_langs = None if args.no_transcript else [l.strip() for l in args.sub_lang.split(",") if l.strip()]
    if dl.is_url(src):
        what = "captions" if args.transcript_only else "best video stream"
        print(f"\n==> Downloading {what}: {src}", file=sys.stderr)
        vs = dl.download(src, out_root / "_downloads", args.cookies_from_browser, args.max_height,
                         sub_langs=sub_langs, skip_video=args.transcript_only)
        if not args.no_proxy and not args.transcript_only:
            print("==> Downloading low-res proxy for fast analysis", file=sys.stderr)
            vs.proxy = dl.download_proxy(src, out_root / "_downloads", args.cookies_from_browser)
    else:
        vs = dl.local(src)
        if args.no_transcript:
            vs.subtitle = None
    if args.transcript_only:
        print(f"    {vs.title}", file=sys.stderr)
    else:
        print(f"    {vs.title}  [{vs.path.name}] {vs.format_note}", file=sys.stderr)

    out_dir = out_root / f"{_safe(vs.title)[:70].strip()} [{vs.video_id}]"
    out_dir.mkdir(parents=True, exist_ok=True)

    cues = [] if args.no_transcript else _write_transcript(vs, out_dir)
    if args.transcript_only:
        print(f"==> Transcript written to {out_dir}", file=sys.stderr)
        return out_dir

    slides_dir = out_dir / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)
    for old in slides_dir.glob("slide_*.*"):
        old.unlink()

    p = Params(sample_fps=args.sample_fps, change_thresh=args.sensitivity,
               min_duration=args.min_duration, auto_mask=not args.no_auto_mask,
               masks=args.mask or [], crop=args.crop, collapse_builds=args.collapse_builds,
               start=args.start or 0.0, end=args.end)

    t0 = time.time()
    an = analyze(str(vs.proxy or vs.path), p)
    if vs.proxy:  # report the resolution of the stream we actually render from
        import av
        with av.open(str(vs.path)) as c:
            an.width, an.height = c.streams.video[0].codec_context.width, c.streams.video[0].codec_context.height
    print(f"    {len(an.slides)} slides found ({an.width}x{an.height}, "
          f"{len(an.times)} samples, {time.time() - t0:.0f}s)", file=sys.stderr)

    # Number slides in order of first appearance.
    an.slides.sort(key=lambda s: s.first_time)

    def save(i: int, img):
        sl = an.slides[i]
        name = f"slide_{i + 1:03d}_{_hms(sl.first_time, '-')}.{args.format}"
        im = Image.fromarray(img)
        fp = slides_dir / name
        if args.format == "png":
            im.save(fp, compress_level=6)
        elif args.format == "webp":
            im.save(fp, lossless=True, quality=100, method=6)
        else:
            im.save(fp, quality=97, subsampling=0)
        sl.image_path = str(fp)

    render_slides(str(vs.path), an, method=args.fuse, k=args.frames, crop=args.crop, on_slide=save)

    slides = [s for s in an.slides if s.image_path]
    # Speech per slide: what was said while it was on screen.
    if cues:
        lo = args.start or 0.0
        hi = args.end if args.end is not None else float("inf")
        intro, per_slide = tr.assign_to_slides([c for c in cues if lo <= c.start <= hi], slides)
        intro_text = tr.join_text(intro)
        slide_text = [tr.join_text(x) for x in per_slide]
    else:
        intro_text, slide_text = "", [""] * len(slides)

    # ---- exports -------------------------------------------------------
    meta = {
        "title": vs.title, "id": vs.video_id, "url": vs.url, "source_file": str(vs.path),
        "format": vs.format_note, "resolution": [an.width, an.height],
        "captions": vs.subtitle_note or None,
        "intro_transcript": intro_text or None,
        "slides": [{
            "index": n, "file": Path(s.image_path).name,
            "appearances": [{"start": round(g.t0, 2), "end": round(g.t1, 2),
                             "link": _yt_link(vs.url, g.t0)} for g in sorted(s.segments, key=lambda g: g.t0)],
            "transcript": slide_text[n - 1] or None,
        } for n, s in enumerate(slides, 1)],
    }
    (out_dir / "slides.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"# {vs.title}\n\n"]
    if vs.url:
        md.append(f"Source: <{vs.url}>  \n")
    md.append(f"{len(slides)} slides · {an.width}x{an.height} · {vs.format_note}")
    if cues:
        md.append(f"  \nTranscript: {vs.subtitle_note} — full text in [transcript.txt](transcript.txt)")
    md.append("\n")
    if intro_text:
        md.append(f"\n## Intro\n\n{intro_text}\n")
    for n, s in enumerate(slides, 1):
        times = ", ".join(
            f"[{_hms(g.t0)}]({_yt_link(vs.url, g.t0)})" if vs.url else _hms(g.t0)
            for g in sorted(s.segments, key=lambda g: g.t0))
        md.append(f"\n## Slide {n} — {times}\n\n![slide {n}](slides/{Path(s.image_path).name})\n")
        if slide_text[n - 1]:
            md.append(f"\n{slide_text[n - 1]}\n")
    (out_dir / "index.md").write_text("".join(md), encoding="utf-8")

    if not args.no_pdf and slides:
        pdf_path = out_dir / "slides.pdf"
        if args.format in ("png", "jpg"):
            # img2pdf embeds PNG/JPEG data as-is -> no re-compression.
            pdf_path.write_bytes(img2pdf.convert([s.image_path for s in slides]))
        else:
            ims = [Image.open(s.image_path).convert("RGB") for s in slides]
            ims[0].save(pdf_path, save_all=True, append_images=ims[1:])

    print(f"==> {len(slides)} slides written to {out_dir}", file=sys.stderr)
    return out_dir


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="yt2frames",
        description="Extract high-quality slide images from YouTube / local tutorial videos.")
    ap.add_argument("inputs", nargs="*", help="YouTube URLs or local video files")
    ap.add_argument("-i", "--input-file", type=Path, help="text file with one URL/path per line")
    ap.add_argument("-o", "--out", default="output", help="output folder (default: ./output)")

    g = ap.add_argument_group("download")
    g.add_argument("--cookies-from-browser", metavar="BROWSER",
                   help="pass browser cookies to yt-dlp (e.g. chrome, edge, firefox) for age/member-only videos")
    g.add_argument("--max-height", type=int, help="cap download resolution (default: highest available)")
    g.add_argument("--no-proxy", action="store_true",
                   help="analyse the full-quality stream instead of a fast 480p proxy (slower)")

    g = ap.add_argument_group("transcript")
    g.add_argument("--sub-lang", default="en",
                   help="preferred caption language(s), comma separated (default: en). Manual subtitles "
                        "are preferred over auto-generated; falls back to the video's original language")
    g.add_argument("--no-transcript", action="store_true", help="don't download captions")
    g.add_argument("--transcript-only", action="store_true",
                   help="only fetch the transcript (no video download, no slides)")

    g = ap.add_argument_group("detection")
    g.add_argument("--sensitivity", type=float, default=0.002,
                   help="fraction of pixels that must change for a new slide (default 0.002; "
                        "lower = more sensitive)")
    g.add_argument("--min-duration", type=float, default=1.5,
                   help="seconds a slide must stay still to count (default 1.5)")
    g.add_argument("--sample-fps", type=float, default=2.0, help="analysis samples per second (default 2)")
    g.add_argument("--collapse-builds", action="store_true",
                   help="keep only the final state of slides whose bullets appear one by one")
    g.add_argument("--crop", type=_rect_arg, metavar="X,Y,W,H",
                   help="only use this region (fractions or %%), e.g. slides in a picture-in-picture layout")
    g.add_argument("--mask", type=_rect_arg, action="append", metavar="X,Y,W,H",
                   help="ignore this region when detecting changes (repeatable), e.g. a webcam: 75%%,70%%,25%%,30%%")
    g.add_argument("--no-auto-mask", action="store_true", help="don't auto-ignore constantly moving regions")
    g.add_argument("--start", type=_time_arg, help="start time (e.g. 1:30)")
    g.add_argument("--end", type=_time_arg, help="end time (e.g. 45:00)")

    g = ap.add_argument_group("output")
    g.add_argument("--fuse", choices=["median", "sharpest", "middle"], default="median",
                   help="how to turn a slide's frames into one image (default: median of several frames)")
    g.add_argument("--frames", type=int, default=5, help="frames fused per slide (default 5)")
    g.add_argument("--format", choices=["png", "webp", "jpg"], default="png", help="image format (default png, lossless)")
    g.add_argument("--no-pdf", action="store_true", help="don't build slides.pdf")

    args = ap.parse_args(argv)
    inputs = list(args.inputs)
    if args.input_file:
        inputs += _read_sources(args.input_file)
    if not inputs:
        ap.error("give at least one URL/file or --input-file")

    failed = 0
    for src in inputs:
        try:
            process(src, args)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going with the other inputs
            failed += 1
            if "confirm you" in str(e) and "not a bot" in str(e):
                print(f"!! {src}: YouTube is rate-limiting this IP (\"confirm you're not a bot\"). "
                      "Wait a while, or retry with --cookies-from-browser edge|chrome|firefox.", file=sys.stderr)
            else:
                print(f"!! {src}: {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
