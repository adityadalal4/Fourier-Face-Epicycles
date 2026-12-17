# Fourier Face Epicycles

**Draw any face with spinning circles.** Give it a photo; it finds the face, extracts its edges,
and renders an animated GIF in which a chain of rotating circles (Fourier epicycles) redraws the
portrait as one continuous stroke, then the line art dissolves into the original color photo.

<p align="center">
  <img src="examples/astronaut.gif" alt="Rotating circles drawing an astronaut's face" width="420">
  <img src="examples/astronaut_edges.png" alt="Edge map used for the drawing" width="300">
</p>

## Quick start

```bash
pip install -r requirements.txt
python epicycles.py examples/astronaut.jpg -o face.gif
python epicycles.py selfie.jpg -o selfie.gif --portrait   # busy background
```

Takes a couple of seconds on a laptop CPU and needs no GPU.

## How it works

```
photo ─► face crop ─► bilateral filter + Canny ─► contours ─► one tour ─► DFT ─► epicycles ─► fade to photo ─► GIF
```

1. **Face crop.** An OpenCV Haar cascade finds the largest face. The box is widened for the ears and
   extended up for hair and down for the chin, then resized.
2. **Edges.** A bilateral filter smooths skin texture while keeping strong edges, then Canny finds them.
   Instead of fixed thresholds, a binary search picks the threshold that keeps a target fraction of
   pixels as edges (`--detail`, 5% by default), so different photos and lighting work without tuning.

   **Portrait mode** (`--portrait`) is for selfies and photos with a busy background. It first boosts
   local contrast with CLAHE, so soft features such as eyes, nose and mouth survive. It then keeps only
   edges inside a head-shaped mask: an ellipse around the detected face, narrowed to the neck below the
   chin. The edge density is measured inside the mask, and `--detail` defaults to 8%.
3. **One continuous path.** Edge contours are chained with a greedy nearest-neighbor tour, starting
   from the longest (usually the face outline). Each contour is entered at its point nearest the pen.
   The jumps between contours are flagged *pen-up*: the circles still travel them, but they are not drawn.
4. **Fourier series.** The path is resampled evenly by arc length and read as a complex signal
   $z(t) = x(t) + i\,y(t)$. Its discrete Fourier transform gives coefficients $c_k$, and

   $$z(t) \approx \sum_{k} c_k \, e^{2\pi i k t}$$

   Each term is a circle of radius $|c_k|$ spinning $k$ times per cycle, starting at angle $\arg c_k$.
   Chained tip to tail, the circles trace the face. The largest `--terms` circles are kept.
5. **Animation.** Each frame draws the circles and arms at time $t$ and extends the trace. The image is
   rendered at 2× resolution and downsampled for smooth lines, and the final frame is held for a second.
6. **Fade to the photo.** The finished drawing dissolves into the color face crop (smoothstep easing),
   holds for two seconds, then fades to the background so the loop restarts on an empty canvas.
   The GIF palette is built from both the line art and the photo. The color frames run at half the
   frame rate with doubled durations, which keeps the timing and roughly halves their size.

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `-o, --output` | `epicycles.gif` | Output GIF path |
| `--size` | 480 | Longer side of the face crop, in pixels |
| `--no-crop` | off | Use the whole image instead of the detected face |
| `--portrait` | off | Mask out the background around the head and boost facial contrast |
| `--detail` | 0.05 (0.08 with `--portrait`) | Fraction of pixels kept as edges (more = more detail, longer drawing) |
| `--low`, `--high` | automatic | Fixed Canny thresholds, overriding `--detail` |
| `--min-length` | 20 | Drop edge contours shorter than this, in pixels (removes speckle) |
| `--samples` | 6000 | Points along the path |
| `--terms` | 800 | Number of epicycles; fewer gives a smoother, more abstract drawing |
| `--frames` | 240 | Frames for one full drawing |
| `--fps` | 30 | GIF frame rate |
| `--circles` | 120 | How many of the largest circles are shown on screen |
| `--no-fade` | off | End on the drawing instead of fading into the color photo (smaller GIF) |
| `--edges-out` | none | Also save the edge map as a PNG |

## Tips

- **Busy background** (room, crowd, foliage)? Add `--portrait`.
- **Too busy?** Lower `--detail` (e.g. `0.03`) or raise `--min-length`.
- **Too sparse?** Raise `--detail` (e.g. `0.08`), and raise `--samples` and `--terms` to keep up.
- **Dreamy, abstract look:** try `--terms 100`.
- **Not a face?** Use `--no-crop` to draw any image: logos, line art, pets.
- **Smaller GIF:** add `--no-fade` (about a third smaller), or lower `--size` or `--frames`.

## Using it from Python

```python
import epicycles as ep

gray, color = ep.load_face("me.jpg", color=True)
edges = ep.detect_edges(gray, detail=0.05)
path  = ep.resample(ep.edges_to_path(edges), 6000)
epi   = ep.fourier(path.points, terms=800)
size  = gray.shape[::-1]
frames = ep.render(epi, path.pen, size, photo=ep.place_photo(color, size, pad=0))
ep.save_gif(frames, "me.gif", photo_from=240 + 1 + 30)   # drawing frames + final frame + hold

# Portrait mode: face box -> head mask, plus CLAHE contrast boost
gray, box = ep.load_face("me.jpg", return_box=True)
edges = ep.detect_edges(gray, detail=0.08, mask=ep.portrait_mask(gray.shape, box), enhance=True)
```

## Credits

Example photo: astronaut Eileen Collins, NASA (public domain), as distributed with
[scikit-image](https://scikit-image.org/). Built with OpenCV, NumPy and Pillow.

## Author

**Aditya Dalal** · [Portfolio](https://adityadalal4.github.io) · [GitHub](https://github.com/adityadalal4)
