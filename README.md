# yt2frames

Extracts the slides from YouTube tutorial or lecture videos (or local video files) as high-quality, de-duplicated images, plus a PDF and a timestamped index.

## How it works

1. **Download** (yt-dlp): the best *video-only* stream (highest resolution, SDR preferred; audio isn't needed). A small 480p **proxy** stream is downloaded too.
2. **Detect** (proxy, fast): sample about 2 frames per second as small blurred grayscale thumbnails. A new slide starts when more than `--sensitivity` of the pixels change, compared with both the previous sample and the start of the segment. Segments shorter than `--min-duration` (transitions, talking-head motion) are dropped. Moving regions (a webcam inset) are masked out automatically, and the mask follows a webcam that changes position or size. A slide that comes back later is merged with its earlier copy, and blank or black frames are skipped.
3. **Render** (full quality): for each slide, decode around 5 frames from the middle of its stable segment in the 4K/1080p stream and take a **per-pixel temporal median**. This removes compression shimmer and a moving mouse pointer while keeping the static content sharp.
4. **Transcript**: captions are downloaded in the same yt-dlp call (human-made subtitles first, then YouTube's auto-generated ones, in `--sub-lang`, else the video's original language). They're saved as `transcript.txt` (readable paragraphs with timestamps) and `transcript.srt`. Each slide also gets **the text spoken while it was on screen**.
5. **Export**: lossless PNGs, `slides.pdf` (PNGs embedded without re-compression), `index.md` (each slide with clickable YouTube timestamps and its narration), and `slides.json`.

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e .
```

YouTube needs a JavaScript runtime for yt-dlp (Deno, or Node, which is detected automatically).

## Usage

```powershell
yt2frames https://youtu.be/BxAj3bl00-o
yt2frames -i sources.txt                     # one URL per line ("1. https://..." is fine)
yt2frames video.mp4                          # local file
```

Output goes to `output/<title> [<id>]/` (`slides/`, `slides.pdf`, `index.md`, `slides.json`, `transcript.txt`, `transcript.srt`). For local files, a caption file next to the video (`video.srt`, `video.en.vtt`, ...) is picked up automatically. Downloads are cached in `output/_downloads/`.

### Useful options

| Option | When |
|---|---|
| `--transcript-only` | Just the transcript (no video download) |
| `--sub-lang de,en` / `--no-transcript` | Caption language preference / skip captions |
| `--collapse-builds` | Bullets appear one at a time and you only want each slide's final state |
| `--sensitivity 0.001` | Small changes are being missed (raise it, e.g. `0.005`, if you get too many near-duplicates) |
| `--min-duration 3` | Ignore anything shown for less than 3 s |
| `--crop 0,0,70%,100%` | Slides fill only part of the frame; the output is cropped too |
| `--mask 75%,70%,25%,30%` | Ignore a region (e.g. a webcam) during detection |
| `--fuse sharpest` / `middle` | Use one frame instead of the median |
| `--start 5:00 --end 20:00` | Process only part of the video |
| `--cookies-from-browser edge` | Age-restricted or members-only videos |
| `--no-proxy` | Analyse the full stream (slower; for local files there is no proxy anyway) |
