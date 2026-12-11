"""Pass 1: find the time ranges in which a slide is on screen.

The video is decoded once, sampled at ``sample_fps`` and each sample is
reduced to a small, blurred grayscale thumbnail. Slide boundaries are
places where the thumbnail changes by more than ``change_thresh`` (the
fraction of pixels that changed), compared both with the previous sample
and with the first frame of the current segment, so slow changes are
caught too.

Regions that keep moving (a webcam inset, an embedded video) are found
automatically and left out of the comparison so they don't split one slide
into many. The mask is computed per sample from the surrounding seconds, so
it follows a webcam that moves or changes size between scenes.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import av
import cv2
import numpy as np


@dataclass
class Params:
    sample_fps: float = 2.0
    analysis_width: int = 320
    pixel_thresh: int = 18        # grey-level difference that counts as "changed"
    change_thresh: float = 0.002  # fraction of pixels changed => new slide
    min_duration: float = 1.5     # seconds a slide must stay still
    auto_mask: bool = True
    masks: list[tuple[float, float, float, float]] = field(default_factory=list)  # x,y,w,h in 0..1
    crop: tuple[float, float, float, float] | None = None                         # x,y,w,h in 0..1
    collapse_builds: bool = False
    start: float = 0.0
    end: float | None = None


@dataclass
class Segment:
    i0: int          # first sample index
    i1: int          # last sample index (inclusive)
    t0: float
    t1: float


@dataclass
class Slide:
    segments: list[Segment]
    thumb: np.ndarray            # median thumbnail (for dedupe / build detection)
    best: Segment                # segment used to render the full-res image
    mask: np.ndarray             # True where `thumb` is comparable (webcam excluded)
    image_path: str | None = None

    @property
    def first_time(self) -> float:
        return min(s.t0 for s in self.segments)


@dataclass
class Analysis:
    times: np.ndarray            # seconds from video start, per sample
    pts: np.ndarray              # stream pts per sample (exact, for pass 2)
    slides: list[Slide]
    width: int
    height: int
    duration: float
    time_base: float
    start_pts: int


def crop_rect(w: int, h: int, crop) -> tuple[int, int, int, int]:
    if not crop:
        return 0, 0, w, h
    x, y, cw, ch = crop
    x0, y0 = int(round(x * w)), int(round(y * h))
    return x0, y0, max(1, int(round(cw * w))), max(1, int(round(ch * h)))


def _progress(label: str, t: float, total: float | None, t_start: float):
    if total:
        pct = min(100.0, 100.0 * t / total)
        speed = t / max(1e-6, time.time() - t_start)
        sys.stderr.write(f"\r{label}: {pct:5.1f}%  ({t:7.1f}s of video, {speed:5.1f}x realtime)")
    else:
        sys.stderr.write(f"\r{label}: {t:7.1f}s")
    sys.stderr.flush()


def _sample_thumbs(path: str, p: Params):
    container = av.open(path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    try:
        # Skipping non-reference frames roughly halves decode time; we only
        # need ~2 frames per second here anyway.
        stream.codec_context.skip_frame = "NONREF"
    except Exception:
        pass

    tb = float(stream.time_base)
    start_pts = stream.start_time or 0
    W, H = stream.codec_context.width, stream.codec_context.height
    duration = (float(stream.duration * stream.time_base) if stream.duration
                else (container.duration / av.time_base if container.duration else None))

    cx, cy, cw, ch = crop_rect(W, H, p.crop)
    aw = p.analysis_width
    ah = max(8, int(round(aw * ch / cw)))

    if p.start > 0:
        container.seek(int(p.start / tb) + start_pts, stream=stream, backward=True)

    step = 1.0 / p.sample_fps
    next_t = p.start
    thumbs, times, ptss = [], [], []
    t_wall = time.time()
    last_report = 0.0
    total = (min(duration, p.end) if (duration and p.end) else (p.end or duration))

    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        t = (frame.pts - start_pts) * tb
        if t + 1e-6 < next_t:
            continue
        if p.end is not None and t > p.end:
            break
        while next_t <= t + 1e-6:
            next_t += step

        if p.crop:
            g = frame.to_ndarray(format="gray")[cy:cy + ch, cx:cx + cw]
            g = cv2.resize(g, (aw, ah), interpolation=cv2.INTER_AREA)
        else:
            g = frame.to_ndarray(format="gray", width=aw, height=ah, interpolation="AREA")
        g = cv2.GaussianBlur(g, (3, 3), 0)
        thumbs.append(g)
        times.append(t)
        ptss.append(frame.pts)

        if time.time() - last_report > 0.5:
            _progress("Analysing", t, total, t_wall)
            last_report = time.time()

    container.close()
    _progress("Analysing", times[-1] if times else 0, total, t_wall)
    sys.stderr.write("\n")
    if not thumbs:
        raise SystemExit("No frames decoded.")
    return (np.stack(thumbs), np.array(times), np.array(ptss, dtype=np.int64),
            W, H, duration or times[-1], tb, start_pts)


CUT_FRAC = 0.15      # this much of the frame changing at once = scene cut
MASK_WINDOW = 10     # samples looked at on each side
MASK_PAD = 8         # thumbnail pixels added around a moving region


def _masks(thumbs: np.ndarray, p: Params) -> np.ndarray:
    """Per-sample masks, True = use pixel for comparison."""
    n, h, w = thumbs.shape
    masks = np.ones((n, h, w), bool)

    if p.auto_mask and n > 20:
        changed = np.zeros((n, h, w), bool)
        for i in range(1, n):
            changed[i] = cv2.absdiff(thumbs[i], thumbs[i - 1]) > p.pixel_thresh
        cuts = [0] + [i for i in range(1, n) if changed[i].mean() > CUT_FRAC] + [n]
        close = np.ones((9, 9), np.uint8)
        for a, b in zip(cuts, cuts[1:]):       # never look across a scene cut
            for i in range(a, b):
                lo, hi = max(a + 1, i - MASK_WINDOW), min(b, i + MASK_WINDOW + 1)
                if hi - lo < 3:
                    continue
                count = changed[lo:hi].sum(axis=0, dtype=np.uint8)
                dyn = ((count >= 2) & (count > 0.05 * (hi - lo))).astype(np.uint8)
                dyn = cv2.morphologyEx(dyn, cv2.MORPH_CLOSE, close)
                _, _, stats, _ = cv2.connectedComponentsWithStats(dyn)
                for x, y, bw, bh, area in stats[1:]:
                    # Webcam-sized blobs only: not a typed line of text, not the whole frame.
                    if (area >= 0.003 * h * w and bw * bh <= 0.3 * h * w
                            and bh >= 0.15 * h and bw >= 0.06 * w):
                        masks[i, max(0, y - MASK_PAD):y + bh + MASK_PAD,
                              max(0, x - MASK_PAD):x + bw + MASK_PAD] = False
        frac = 1 - masks.mean()
        if frac > 0:
            sys.stderr.write(f"Auto-mask: ignoring moving regions (webcam / video inset?), "
                             f"{frac:.1%} of the picture on average.\n")

    for (x, y, mw, mh) in p.masks:
        masks[:, int(y * h):int((y + mh) * h) + 1, int(x * w):int((x + mw) * w) + 1] = False
    return masks


def _diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray, pix: int) -> float:
    d = cv2.absdiff(a, b) > pix
    return float(np.count_nonzero(d & mask)) / max(1, np.count_nonzero(mask))


def _segments(thumbs, times, masks, p: Params) -> list[Segment]:
    segs: list[Segment] = []
    start = 0
    for i in range(1, len(thumbs)):
        if any(_diff(thumbs[i], thumbs[j], masks[i] & masks[j], p.pixel_thresh) > p.change_thresh
               for j in (i - 1, start)):
            segs.append(Segment(start, i - 1, times[start], times[i - 1]))
            start = i
    segs.append(Segment(start, len(thumbs) - 1, times[start], times[-1]))

    step = 1.0 / p.sample_fps
    return [s for s in segs if (s.t1 - s.t0 + step) >= p.min_duration]


def _is_build_of(a: np.ndarray, b: np.ndarray, mask: np.ndarray, p: Params) -> bool:
    """True if `b` looks like `a` with content *added* (an incremental build)."""
    changed = (cv2.absdiff(a, b) > p.pixel_thresh) & mask
    frac = changed.mean()
    if frac == 0 or frac > 0.35:
        return False
    k = np.ones((3, 3), np.uint8)
    edges_a = (cv2.dilate(cv2.Canny(a, 40, 120), k) > 0) & mask
    edges_b = (cv2.dilate(cv2.Canny(b, 40, 120), k) > 0) & mask
    # In an additive build almost everything drawn in `a` is still there in `b`
    # (a moving mouse pointer accounts for the small allowance).
    lost = np.count_nonzero(edges_a & ~edges_b) / max(1, np.count_nonzero(edges_a))
    return lost < 0.04 and np.count_nonzero(edges_b) >= np.count_nonzero(edges_a)


def analyze(path: str, p: Params) -> Analysis:
    thumbs, times, ptss, W, H, duration, tb, start_pts = _sample_thumbs(path, p)
    masks = _masks(thumbs, p)
    segs = _segments(thumbs, times, masks, p)

    slides: list[Slide] = []
    for s in segs:
        med = np.median(thumbs[s.i0:s.i1 + 1], axis=0).astype(np.uint8)
        mask = masks[s.i0:s.i1 + 1].all(axis=0)
        if not mask.any() or med[mask].std() < 4:          # blank / black / single-colour frame
            continue
        dup = None
        for sl in slides:                # slide shown again later -> same slide
            both = mask & sl.mask
            # Compare only if enough is visible in both (or they mask the same area).
            if both.mean() < min(0.4, mask.mean(), sl.mask.mean()):
                continue
            if _diff(med, sl.thumb, both, p.pixel_thresh) <= p.change_thresh:
                dup = sl
                break
        if dup:
            dup.segments.append(s)
            if (s.t1 - s.t0) > (dup.best.t1 - dup.best.t0):
                dup.best, dup.thumb, dup.mask = s, med, mask
        else:
            slides.append(Slide(segments=[s], thumb=med, best=s, mask=mask))

    if p.collapse_builds and len(slides) > 1:
        kept: list[Slide] = []
        for i, sl in enumerate(slides):
            nxt = slides[i + 1] if i + 1 < len(slides) else None
            if nxt is not None and _is_build_of(sl.thumb, nxt.thumb, sl.mask & nxt.mask, p):
                nxt.segments = sl.segments + nxt.segments
                continue
            kept.append(sl)
        slides = kept

    slides.sort(key=lambda s: s.first_time)
    return Analysis(times=times, pts=ptss, slides=slides, width=W, height=H,
                    duration=duration, time_base=tb, start_pts=start_pts)
