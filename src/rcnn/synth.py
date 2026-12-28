"""A synthetic root-in-soil image generator.

Why synthetic: see the README. No openly licensed, bounding-box-annotated corn root
dataset was reachable from the environment this was built in, so the demo generates its
own scenes. The point of the generator is not to be beautiful but to be *hard in the ways
a real soil image is hard*, while keeping an exact ground truth:

  * roots are thin, curved and tapering, so an axis-aligned box is a loose fit and IoU is
    unforgiving - the same geometry problem real root detection has;
  * live roots and dead residue differ mainly in tone and edge roughness, not shape, so a
    detector cannot win on shape alone;
  * stones and soil cracks are drawn but never labelled, so the background class contains
    objects that genuinely look like something. Cracks are kept thinner than any residue
    fragment, so a detector can tell them apart on evidence rather than having to guess:
    labelling two identical-looking things differently would put a ceiling on precision
    that no model could pass;
  * roots are partly buried, with soil texture composited back over them, so boundaries are
    soft and some objects are barely visible.

Every scene is reproducible from its seed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterator

import numpy as np

CLASSES = ("root", "residue")          # 0 is reserved for background
CLASS_TO_ID = {c: i + 1 for i, c in enumerate(CLASSES)}


@dataclass
class SceneConfig:
    size: int = 320
    n_roots: tuple = (2, 5)            # live roots per scene
    n_residue: tuple = (1, 3)          # dead root fragments per scene
    n_stones: tuple = (2, 6)           # unlabelled distractors
    n_cracks: tuple = (1, 4)           # unlabelled distractors
    root_width: tuple = (2.5, 6.0)     # px diameter at the thick end
    root_length: tuple = (70, 210)     # px, along the centreline
    residue_width: tuple = (3.5, 7.0)
    residue_length: tuple = (50, 150)
    min_visible_px: int = 60           # pixels that must actually differ from the soil
    min_contrast: int = 14             # grey levels, object against the soil it covers
    burial: tuple = (0.45, 1.0)        # alpha range: 1.0 is fully exposed
    min_box: int = 8                   # px, smaller boxes are dropped


def _fractal_noise(rng, size: int, octaves: int = 5) -> np.ndarray:
    """Sum of upsampled random grids: cheap 1/f noise for soil texture."""
    out = np.zeros((size, size), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = max(2, size >> (octaves - o))
        g = rng.random((n, n)).astype(np.float32)
        yi = np.linspace(0, n - 1, size)
        xi = np.linspace(0, n - 1, size)
        y0 = np.clip(yi.astype(int), 0, n - 2)
        x0 = np.clip(xi.astype(int), 0, n - 2)
        fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
        up = (g[np.ix_(y0, x0)] * (1 - fy) * (1 - fx) + g[np.ix_(y0 + 1, x0)] * fy * (1 - fx)
              + g[np.ix_(y0, x0 + 1)] * (1 - fy) * fx + g[np.ix_(y0 + 1, x0 + 1)] * fy * fx)
        out += amp * up
        amp *= 0.55
    out -= out.min()
    return out / (out.max() + 1e-9)


def _soil(rng, size: int) -> np.ndarray:
    """A brown, grainy background with darker and lighter patches."""
    base = 0.6 * _fractal_noise(rng, size, 5) + 0.4 * _fractal_noise(rng, size, 7)
    dark = np.array([54, 38, 26], np.float32)
    light = np.array([146, 112, 78], np.float32)
    img = dark + (light - dark) * base[..., None]
    img += rng.normal(0, 9.0, (size, size, 3))           # grain
    speck = rng.random((size, size)) < 0.010             # sand grains
    img[speck] = np.clip(img[speck] + rng.uniform(40, 90), 0, 255)
    return np.clip(img, 0, 255)


def _centreline(rng, size: int, length: float) -> np.ndarray:
    """A smoothly curving path, as a root follows the path of least resistance."""
    n = max(16, int(length))          # one stamp per pixel, so thin tubes stay continuous
    x0, y0 = rng.uniform(0.08, 0.92, 2) * size
    theta = rng.uniform(0, 2 * np.pi)
    curl = rng.normal(0, 0.016)
    pts, x, y = [], x0, y0
    step = length / n
    for _ in range(n):
        theta += curl + rng.normal(0, 0.012)
        x += step * np.cos(theta)
        y += step * np.sin(theta)
        pts.append((x, y))
    return np.asarray(pts, np.float32)


def _stamp(alpha: np.ndarray, pts: np.ndarray, widths: np.ndarray, rough: float, rng) -> None:
    """Paint soft discs along the centreline, in place, giving a tapering tube."""
    size = alpha.shape[0]
    for (cx, cy), w in zip(pts, widths):
        # jitter is scaled by radius: a 1 px root must not break into dashes
        r = 0.5 * w * (1 + rough * min(1.0, w / 5.0) * rng.normal(0, 0.18))
        if r <= 0.35:
            continue
        lo_y, hi_y = int(max(0, cy - r - 2)), int(min(size, cy + r + 3))
        lo_x, hi_x = int(max(0, cx - r - 2)), int(min(size, cx + r + 3))
        if lo_y >= hi_y or lo_x >= hi_x:
            continue
        yy = np.arange(lo_y, hi_y)[:, None] - cy
        xx = np.arange(lo_x, hi_x)[None, :] - cx
        d = np.sqrt(yy ** 2 + xx ** 2)
        a = np.clip((r - d) / 0.9 + 0.55, 0, 1)          # ~1px soft edge
        np.maximum(alpha[lo_y:hi_y, lo_x:hi_x], a, out=alpha[lo_y:hi_y, lo_x:hi_x])


def _draw_object(rng, size: int, length: float, width: float, rough: float) -> np.ndarray:
    """Alpha mask of one tapering, possibly branching, root-like object."""
    alpha = np.zeros((size, size), np.float32)
    pts = _centreline(rng, size, length)
    taper = np.linspace(1.0, rng.uniform(0.25, 0.6), len(pts))
    _stamp(alpha, pts, width * taper, rough, rng)
    for _ in range(rng.integers(0, 3)):                  # lateral branches
        i = rng.integers(len(pts) // 5, max(len(pts) // 5 + 1, len(pts) - 2))
        bl = length * rng.uniform(0.15, 0.4)
        bp = _centreline(rng, size, bl)
        bp = bp - bp[0] + pts[i]
        bw = width * taper[i] * rng.uniform(0.4, 0.7)
        _stamp(alpha, bp, bw * np.linspace(1.0, 0.3, len(bp)), rough, rng)
    return alpha


def _box_from_alpha(alpha: np.ndarray, thresh: float = 0.35):
    ys, xs = np.nonzero(alpha > thresh)
    if ys.size == 0:
        return None, 0
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), int(ys.size)


def make_scene(seed: int, cfg: SceneConfig = SceneConfig()) -> dict:
    """One image with its boxes and labels. Deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    size = cfg.size
    img = _soil(rng, size)
    boxes, labels = [], []

    # unlabelled distractors first, so objects can lie on top of them
    for _ in range(rng.integers(*cfg.n_stones)):
        cx, cy = rng.uniform(0, size, 2)
        r = rng.uniform(4, 13)
        yy = np.arange(size)[:, None] - cy
        xx = np.arange(size)[None, :] - cx
        a = np.clip((r - np.sqrt(yy ** 2 + (xx * rng.uniform(0.7, 1.4)) ** 2)) / 1.5, 0, 1)
        tone = rng.uniform(95, 165)
        img = img * (1 - a[..., None]) + a[..., None] * (tone + rng.normal(0, 10, 3))
    for _ in range(rng.integers(*cfg.n_cracks)):
        a = _draw_object(rng, size, rng.uniform(70, 200), rng.uniform(0.9, 1.7), 0.0)
        img = img * (1 - a[..., None] * 0.8) + (a[..., None] * 0.8) * rng.uniform(18, 45)

    def place(kind: str, length, width, rough, colour, alpha_scale):
        """Draw one object, and label it only if it is genuinely visible where it landed.

        A dark fragment on dark soil can have a perfectly good alpha mask and still be
        invisible. Labelling it would ask the detector to find something no one can see, so
        visibility is measured after compositing: how many pixels actually changed, and by
        how much.
        """
        a = _draw_object(rng, size, rng.uniform(*length), rng.uniform(*width), rough) * alpha_scale
        if a.max() < 0.2:
            return
        col = np.array(colour, np.float32) + rng.normal(0, 9, 3)
        shade = 0.75 + 0.5 * _fractal_noise(rng, size, 3)       # uneven lighting on the object
        tex = np.clip(col[None, None, :] * shade[..., None], 0, 255)
        blended = img * (1 - a[..., None]) + a[..., None] * tex
        diff = np.abs(blended - img).mean(axis=2)
        np.copyto(img, blended)

        visible = (diff > cfg.min_contrast) & (a > 0.35)
        n_px = int(visible.sum())
        if n_px < cfg.min_visible_px:
            return                                              # drawn, but not labelled
        ys, xs = np.nonzero(visible)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        if box[2] - box[0] < cfg.min_box or box[3] - box[1] < cfg.min_box:
            return
        boxes.append(box)
        labels.append(CLASS_TO_ID[kind])

    for _ in range(rng.integers(*cfg.n_roots)):
        place("root", cfg.root_length, cfg.root_width, 0.10, (214, 203, 176),
              rng.uniform(*cfg.burial))
    for _ in range(rng.integers(*cfg.n_residue)):
        place("residue", cfg.residue_length, cfg.residue_width, 0.55, (46, 33, 22),
              rng.uniform(0.75, 1.0))

    # a thin film of soil over everything, so edges are not surgically clean
    film = _fractal_noise(rng, size, 4)[..., None]
    img = img * (1 - 0.16 * film) + 0.16 * film * np.array([70, 52, 36], np.float32)
    img += rng.normal(0, 4.0, (size, size, 3))

    return {"image": np.clip(img, 0, 255).astype(np.uint8),
            "boxes": np.asarray(boxes, np.float32).reshape(-1, 4),
            "labels": np.asarray(labels, np.int64),
            "seed": seed}


def make_dataset(n: int, seed0: int = 0, cfg: SceneConfig = SceneConfig()) -> Iterator[dict]:
    for i in range(n):
        yield make_scene(seed0 + i, cfg)


def config_dict(cfg: SceneConfig) -> dict:
    return asdict(cfg)
