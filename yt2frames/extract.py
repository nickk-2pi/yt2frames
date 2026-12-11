"""Pass 2: render each slide at full resolution.

For every slide several frames from its stable segment are decoded at full
resolution and fused:

* ``median`` (default) - per-pixel temporal median. Compression noise,
  shimmer around text and a moving mouse pointer are removed, and the
  static slide content is kept sharp.
* ``sharpest`` - the single frame with the most fine detail.
* ``middle``   - just the frame in the middle of the segment.
"""

from __future__ import annotations

import sys

import av
import cv2
import numpy as np

from .analyze import Analysis, Segment, crop_rect


class FrameGrabber:
    """Fetches frames by exact pts, seeking only when it has to."""

    SEEK_GAP_S = 8.0

    def __init__(self, path: str, crop=None):
        self.c = av.open(path)
        self.s = self.c.streams.video[0]
        self.s.thread_type = "AUTO"
        self.tb = float(self.s.time_base)
        self.start_pts = self.s.start_time or 0
        rate = float(self.s.average_rate or 30)
        self.half_frame = 0.5 / rate / self.tb
        self.crop = crop
        self._it = None
        self._last = None
        self._cs = None

    def close(self):
        self.c.close()

    def _seek(self, pts: int):
        self.c.seek(int(pts), stream=self.s, backward=True, any_frame=False)
        self._it = self.c.decode(self.s)
        self._last = None

    def _to_rgb(self, frame) -> np.ndarray:
        if self._cs is None:
            # Untagged HD video is almost always BT.709; swscale would assume 601.
            tagged = getattr(frame, "colorspace", 2) not in (2, None)
            self._cs = None if tagged else ("ITU709" if frame.height >= 720 else "ITU601")
        kw = {"format": "rgb24", "interpolation": "LANCZOS"}
        if self._cs:
            kw["src_colorspace"] = self._cs
        try:
            arr = frame.to_ndarray(**kw)
        except Exception:
            arr = frame.to_ndarray(format="rgb24")
        if self.crop:
            x, y, w, h = crop_rect(arr.shape[1], arr.shape[0], self.crop)
            arr = arr[y:y + h, x:x + w]
        return arr

    def grab(self, times: list[float]) -> list[np.ndarray]:
        """Return the frame shown at each time (seconds from stream start)."""
        wanted = sorted(self.start_pts + t / self.tb - self.half_frame for t in times)
        gap = self.SEEK_GAP_S / self.tb
        if self._it is None or self._last is None or wanted[0] <= self._last or wanted[0] - self._last > gap:
            self._seek(int(wanted[0]))
        out: list[np.ndarray] = []
        j = 0
        for frame in self._it:
            if frame.pts is None:
                continue
            self._last = frame.pts
            arr = None
            while j < len(wanted) and frame.pts >= wanted[j]:
                if arr is None:
                    arr = self._to_rgb(frame)
                out.append(arr)
                j += 1
            if j == len(wanted):
                break
        return out


def sharpness(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def temporal_median(frames: list[np.ndarray]) -> np.ndarray:
    if len(frames) == 1:
        return frames[0]
    stack = np.stack(frames)
    out = np.empty_like(frames[0])
    rows = stack.shape[1]
    for r in range(0, rows, 128):        # chunked to keep memory bounded on 4K
        out[r:r + 128] = np.median(stack[:, r:r + 128], axis=0).round().astype(np.uint8)
    return out


def pick_samples(seg: Segment, an: Analysis, k: int) -> list[float]:
    """Choose up to k evenly spaced sample times inside the segment, skipping the
    first/last sample (the slide may still be settling after a transition)."""
    idx = list(range(seg.i0, seg.i1 + 1))
    if len(idx) > 3:
        idx = idx[1:-1]
    if len(idx) > k:
        sel = np.linspace(0, len(idx) - 1, k).round().astype(int)
        idx = [idx[i] for i in sel]
    return [float(an.times[i]) for i in idx]


def render_slides(path: str, an: Analysis, method: str = "median", k: int = 5,
                  crop=None, on_slide=None):
    grabber = FrameGrabber(path, crop=crop)
    order = sorted(range(len(an.slides)), key=lambda i: an.slides[i].best.t0)
    try:
        for n, i in enumerate(order, 1):
            sl = an.slides[i]
            sys.stderr.write(f"\rRendering slide {n}/{len(order)}")
            sys.stderr.flush()
            if method == "middle":
                pts = pick_samples(sl.best, an, 1)
            else:
                pts = pick_samples(sl.best, an, k)
            frames = grabber.grab(pts)
            if not frames:
                continue
            if method == "median":
                img = temporal_median(frames)
            elif method == "sharpest":
                img = max(frames, key=sharpness)
            else:
                img = frames[len(frames) // 2]
            on_slide(i, img)
    finally:
        grabber.close()
        sys.stderr.write("\n")
