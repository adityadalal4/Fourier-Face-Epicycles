"""Fourier epicycle face drawing.

Turns a photo of a face into an animated GIF in which a chain of rotating circles
(epicycles) redraws the face's edges, one continuous stroke at a time.

Pipeline
--------
1. Find the largest face (OpenCV Haar cascade) and crop to it with a margin for hair and chin.
   With --portrait, also mask everything outside a head-shaped region and boost contrast.
2. Smooth with an edge-preserving bilateral filter, then detect edges with Canny.
3. Trace the edges into contours and chain them into a single path with a greedy
   nearest-neighbor tour. The "pen-up" jumps between contours are kept in the path
   (the circles must travel them) but are not drawn.
4. Resample the path uniformly by arc length and treat it as a complex signal
   z(t) = x(t) + i·y(t).
5. Take the discrete Fourier transform. Each coefficient c_k is a circle of radius |c_k|
   spinning at k turns per cycle; chained tip to tail, they trace z(t).
6. Render the circles and the growing trace frame by frame, then crossfade from the finished
   drawing into the original color photo, and save a GIF.

Usage
-----
    python epicycles.py face.jpg -o face.gif
    python epicycles.py face.jpg -o face.gif --terms 600 --frames 300 --size 512
    python epicycles.py selfie.jpg -o selfie.gif --portrait     # busy background
    python epicycles.py face.jpg -o face.gif --no-fade          # end on the line drawing
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

BG = (23, 17, 13)          # #0d1117 in BGR
CIRCLE = (60, 66, 74)      # dim gray (BGR)
ARM = (150, 160, 170)      # light gray (BGR)
TRACE = (191, 197, 92)     # #5cc5bf teal in BGR
TIP = (255, 255, 255)


# --------------------------------------------------------------------------- 1. face
Box = tuple  # (x, y, w, h) face box in pixels


def find_face(gray: np.ndarray) -> Box | None:
    """Largest frontal face found by OpenCV's Haar cascade, or None."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3])) if len(faces) else None


def load_face(path: str, crop: bool = True, size: int = 480, return_box: bool = False,
              color: bool = False):
    """Load an image, crop to the largest detected face, resize so the longer side is
    `size` pixels. Returns grayscale; with `color=True`, returns (gray, BGR color crop).

    With `return_box=True`, also returns the face box in the output image's pixels
    (None if no face was found), which `portrait_mask` uses.
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    box = find_face(gray)
    if box is None:
        print("No face found; using the whole image.")
    elif crop:
        x, y, w, h = box
        H, W = gray.shape
        # Haar boxes are tight around eyes-to-mouth: widen for ears, raise for hair, lower for chin.
        x0, y0 = max(0, int(x - 0.30 * w)), max(0, int(y - 0.45 * h))
        x1, y1 = min(W, int(x + 1.30 * w)), min(H, int(y + 1.30 * h))
        gray, img = gray[y0:y1, x0:x1], img[y0:y1, x0:x1]
        box = (x - x0, y - y0, w, h)

    scale = size / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out = (gray, cv2.resize(img, gray.shape[::-1], interpolation=cv2.INTER_AREA)) if color else gray
    if not return_box:
        return out
    return out, (None if box is None else tuple(v * scale for v in box))


def portrait_mask(shape: tuple, box: Box) -> np.ndarray:
    """Head-shaped region around a face box: an ellipse covering hair, ears and chin,
    narrowed to the neck below the chin. Used to drop busy backgrounds."""
    x, y, w, h = box
    mask = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(mask, (int(x + w / 2), int(y + 0.40 * h)), (int(0.60 * w), int(0.86 * h)), 0, 0, 360, 1, -1)
    neck_y = int(y + 0.98 * h)
    mask[neck_y:, : max(0, int(x + 0.18 * w))] = 0
    mask[neck_y:, int(x + 0.82 * w):] = 0
    return mask.astype(bool)


# --------------------------------------------------------------------------- 2. edges
def detect_edges(gray: np.ndarray, low: float | None = None, high: float | None = None,
                 detail: float = 0.05, mask: np.ndarray | None = None,
                 enhance: bool = False) -> np.ndarray:
    """Bilateral-filtered Canny.

    Without explicit thresholds, searches for the high threshold (with low = 0.4 × high)
    that marks about `detail` of the pixels as edges. Fixed thresholds break across photos
    with different lighting and contrast; a target edge density does not.

    mask:    keep only edges inside this boolean region; the density is measured inside it.
    enhance: boost local contrast (CLAHE) first, which brings out low-contrast features
             such as glasses, nose and lips.
    """
    if enhance:
        gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    smooth = cv2.bilateralFilter(gray, d=9, sigmaColor=50, sigmaSpace=7)
    region = np.ones(gray.shape, bool) if mask is None else mask

    if low is None or high is None:
        lo_t, hi_t = 5.0, 400.0
        for _ in range(18):                  # binary search: higher threshold, fewer edges
            mid = (lo_t + hi_t) / 2
            density = (cv2.Canny(smooth, 0.4 * mid, mid, L2gradient=True)[region] > 0).mean()
            lo_t, hi_t = (mid, hi_t) if density > detail else (lo_t, mid)
        low, high = 0.4 * hi_t, hi_t

    edges = cv2.Canny(smooth, low, high, L2gradient=True)
    edges[~region] = 0
    return edges


# --------------------------------------------------------------------------- 3. path
@dataclass
class Path:
    points: np.ndarray  # (N, 2) float x, y
    pen: np.ndarray     # (N,) bool, True where the segment ending at this point is drawn


def edges_to_path(edges: np.ndarray, min_length: int = 20) -> Path:
    """Chain edge contours into one path with a greedy nearest-neighbor tour.

    Each contour from findContours is a closed loop around its edge pixels, so the tour
    may enter it at any point: it is rotated to start at the point closest to the pen.
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = [c[:, 0, :].astype(float) for c in contours if len(c) >= min_length]
    if not contours:
        raise ValueError("No edges long enough; try lower thresholds or a smaller --min-length.")

    # Start with the longest contour (usually the face outline).
    contours.sort(key=len, reverse=True)
    remaining = contours[1:]
    first = np.vstack([contours[0], contours[0][:1]])
    pts, pen = [first], [np.r_[False, np.ones(len(first) - 1, bool)]]
    cur = first[-1]

    while remaining:
        # Nearest point over all remaining contours.
        best_i, best_j, best_d = 0, 0, np.inf
        for i, c in enumerate(remaining):
            d = np.einsum("ij,ij->i", c - cur, c - cur)
            j = int(d.argmin())
            if d[j] < best_d:
                best_i, best_j, best_d = i, j, d[j]
        c = remaining.pop(best_i)
        c = np.roll(c, -best_j, axis=0)
        c = np.vstack([c, c[:1]])            # close the loop
        pts.append(c)
        pen.append(np.r_[False, np.ones(len(c) - 1, bool)])  # jump into it is pen-up
        cur = c[-1]

    # Close the whole tour back to the start with a pen-up move, so the signal is periodic.
    pts.append(pts[0][:1])
    pen.append(np.array([False]))
    return Path(np.vstack(pts), np.concatenate(pen))


def resample(path: Path, n: int) -> Path:
    """Resample to `n` points evenly spaced by arc length (jumps included, so the circles
    move at constant speed)."""
    seg = np.linalg.norm(np.diff(path.points, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(t, s, path.points[:, 0])
    y = np.interp(t, s, path.points[:, 1])
    seg_idx = np.clip(np.searchsorted(s, t, side="right"), 1, len(path.points) - 1)
    return Path(np.c_[x, y], path.pen[seg_idx])


# --------------------------------------------------------------------------- 4–5. Fourier
@dataclass
class Epicycles:
    coef: np.ndarray   # complex coefficients, sorted by radius (DC term first)
    freq: np.ndarray   # integer frequency of each coefficient (turns per cycle)

    def positions(self, t: np.ndarray | float) -> np.ndarray:
        """Cumulative circle centers at times t in [0, 1): shape (len(t), K+1), complex.
        The last column is the drawing tip."""
        t = np.atleast_1d(t)[:, None]
        terms = self.coef[None, :] * np.exp(2j * np.pi * self.freq[None, :] * t)
        return np.concatenate([np.zeros((len(t), 1), complex), np.cumsum(terms, axis=1)], axis=1)


def fourier(points: np.ndarray, terms: int) -> Epicycles:
    """DFT of the path as a complex signal; keep the `terms` largest circles."""
    z = points[:, 0] + 1j * points[:, 1]
    n = len(z)
    coef = np.fft.fft(z) / n
    freq = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    order = np.argsort(-np.abs(coef))
    order = np.r_[0, order[order != 0]][: terms + 1]   # DC (the center) first, then by size
    return Epicycles(coef[order], freq[order])


# --------------------------------------------------------------------------- 6. render
def render(epi: Epicycles, pen: np.ndarray, size: tuple[int, int], frames: int = 240,
           hold: int = 30, max_circles: int = 120, ss: int = 2,
           photo: np.ndarray | None = None, fade: int = 45) -> list[Image.Image]:
    """Draw the animation. Renders at `ss`× resolution and downsamples for smooth lines.

    With `photo` (a BGR image of the output `size`), the finished drawing then crossfades
    into the photo over `fade` frames, holds, and fades out to the background for a clean loop.
    """
    w, h = size
    n = len(pen)
    sample_t = np.arange(n) / n
    tip = epi.positions(sample_t)[:, -1] * ss      # reconstructed path at every sample
    tip_xy = np.c_[tip.real, tip.imag]

    images = []
    trace = np.full((h * ss, w * ss, 3), BG, np.uint8)
    drawn = 0
    for f in range(frames + 1):
        upto = min(n, int(round(f / frames * n)))
        for k in range(max(drawn, 1), upto):     # extend the trace incrementally
            if pen[k]:
                cv2.line(trace, tuple(np.round(tip_xy[k - 1]).astype(int)),
                         tuple(np.round(tip_xy[k]).astype(int)), TRACE, ss, cv2.LINE_AA)
        drawn = upto

        canvas = trace.copy()
        if f < frames:
            centers = epi.positions(f / frames)[0] * ss
            for k in range(1, min(len(centers), max_circles + 1)):
                c0, c1 = centers[k - 1], centers[k]
                r = abs(epi.coef[k - 1]) * ss if k > 1 else 0   # skip the DC "circle"
                p0 = (int(round(c0.real)), int(round(c0.imag)))
                p1 = (int(round(c1.real)), int(round(c1.imag)))
                if r >= 1.5:
                    cv2.circle(canvas, p0, int(round(r)), CIRCLE, 1, cv2.LINE_AA)
                if k > 1:
                    cv2.line(canvas, p0, p1, ARM, 1, cv2.LINE_AA)
            last = centers[min(len(centers), max_circles + 1) - 1]
            end = centers[-1]
            cv2.line(canvas, (int(last.real), int(last.imag)), (int(end.real), int(end.imag)), ARM, 1, cv2.LINE_AA)
            cv2.circle(canvas, (int(end.real), int(end.imag)), 3 * ss, TIP, -1, cv2.LINE_AA)

        small = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA)
        images.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

    images.extend([images[-1]] * hold)   # pause on the finished drawing
    if photo is not None:
        images += crossfade(images[-1], photo, fade, hold * 2)
    return images


def crossfade(drawing: Image.Image, photo: np.ndarray, fade: int = 45, hold: int = 60) -> list[Image.Image]:
    """Frames that dissolve the finished drawing into the color photo, hold on it, then
    fade to the background so the GIF loops back to the empty canvas smoothly."""
    a = np.asarray(drawing, np.float32)
    b = cv2.cvtColor(photo, cv2.COLOR_BGR2RGB).astype(np.float32)
    bg = np.array(BG[::-1], np.float32)
    ease = lambda u: u * u * (3 - 2 * u)           # smoothstep: gentle start and finish
    out = [a + (b - a) * ease(i / fade) for i in range(1, fade + 1)]
    out += [b] * hold
    out += [b + (bg - b) * ease(i / (fade // 3)) for i in range(1, fade // 3 + 1)]
    return [Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)) for f in out]


def place_photo(img: np.ndarray, size: tuple[int, int], pad: int) -> np.ndarray:
    """Put a BGR image on a background canvas of `size`, offset by the drawing's margin."""
    canvas = np.full((size[1], size[0], 3), BG, np.uint8)
    h, w = img.shape[:2]
    canvas[pad:pad + h, pad:pad + w] = img
    return canvas


def save_gif(images: list[Image.Image], path: str, fps: int = 30, photo_from: int | None = None) -> None:
    """Save frames as a looping GIF.

    Frames from index `photo_from` on contain the photo. The shared palette then also covers
    the photo's colors, and those frames are kept at half the frame rate (each shown twice as
    long, so timing is unchanged): smooth color frames cost far more bytes than line art.
    """
    ms = 1000 / fps
    if photo_from is None:
        pal = images[-1].convert("P", palette=Image.ADAPTIVE, colors=64)
        durations = [ms] * len(images)
    else:
        line_art, photo = images[photo_from - 1], images[photo_from + (len(images) - photo_from) // 2]
        sheet = Image.new("RGB", (line_art.width * 2, line_art.height))
        sheet.paste(line_art, (0, 0))
        sheet.paste(photo, (line_art.width, 0))
        pal = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        images = images[:photo_from] + images[photo_from::2]
        durations = [ms] * photo_from + [2 * ms] * (len(images) - photo_from)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[round(d) for d in durations],
                   loop=0, optimize=True)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Draw a face with Fourier epicycles.")
    ap.add_argument("image", help="input photo")
    ap.add_argument("-o", "--output", default="epicycles.gif", help="output GIF (default: epicycles.gif)")
    ap.add_argument("--size", type=int, default=480, help="longer side of the face crop, px (default 480)")
    ap.add_argument("--no-crop", action="store_true", help="use the whole image instead of the detected face")
    ap.add_argument("--low", type=float, help="Canny low threshold (default: automatic)")
    ap.add_argument("--high", type=float, help="Canny high threshold (default: automatic)")
    ap.add_argument("--portrait", action="store_true",
                    help="keep only the head (drops busy backgrounds) and boost facial contrast")
    ap.add_argument("--detail", type=float,
                    help="fraction of pixels kept as edges when thresholds are automatic "
                         "(default 0.05, or 0.08 inside the head with --portrait)")
    ap.add_argument("--min-length", type=int, default=20, help="drop edge contours shorter than this, px")
    ap.add_argument("--samples", type=int, default=6000, help="points along the path (default 6000)")
    ap.add_argument("--terms", type=int, default=800, help="number of epicycles (default 800)")
    ap.add_argument("--frames", type=int, default=240, help="drawing frames (default 240)")
    ap.add_argument("--fps", type=int, default=30, help="GIF frame rate (default 30)")
    ap.add_argument("--circles", type=int, default=120, help="largest circles drawn on screen (default 120)")
    ap.add_argument("--no-fade", action="store_true", help="end on the drawing; skip the fade into the photo")
    ap.add_argument("--edges-out", help="also save the edge map as a PNG")
    args = ap.parse_args(argv)

    (gray, img), box = load_face(args.image, crop=not args.no_crop, size=args.size, return_box=True, color=True)
    mask = None
    if args.portrait:
        if box is None:
            print("Portrait mode needs a detectable face; continuing without the head mask.")
        else:
            mask = portrait_mask(gray.shape, box)
    detail = args.detail if args.detail is not None else (0.08 if args.portrait else 0.05)
    edges = detect_edges(gray, args.low, args.high, detail, mask=mask, enhance=args.portrait)
    if args.edges_out:
        cv2.imwrite(args.edges_out, edges)

    path = resample(edges_to_path(edges, args.min_length), args.samples)
    epi = fourier(path.points, args.terms)
    pad = 16
    epi.coef[0] += pad + 1j * pad                  # shift the drawing inside a margin
    size = (gray.shape[1] + 2 * pad, gray.shape[0] + 2 * pad)

    photo = None if args.no_fade else place_photo(img, size, pad)
    images = render(epi, path.pen, size, frames=args.frames, max_circles=args.circles, photo=photo)
    hold = 30
    save_gif(images, args.output, args.fps, photo_from=None if photo is None else args.frames + 1 + hold)
    print(f"Saved {args.output}: {len(images)} frames, {args.terms} epicycles, "
          f"{int(path.pen.sum())}/{len(path.pen)} samples drawn")


if __name__ == "__main__":
    main()
