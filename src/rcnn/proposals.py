"""Selective Search region proposals (Uijlings et al., 2013), as used by the original R-CNN.

R-CNN is a *proposal classifier*: it never looks at the whole image, so whatever these
boxes miss is lost for good. That makes proposal recall the ceiling on everything
downstream, and `recall()` below is the first number the pipeline reports.

The implementation is the standard one: over-segment the image, then repeatedly merge the
most similar neighbouring regions, recording the bounding box of every region that ever
exists. Similarity combines colour, texture, size and how well a merged pair fills its own
bounding box, so long thin objects - which is what a root is - are merged along their
length before they are merged with the soil beside them.
"""
from __future__ import annotations

import numpy as np
from skimage.segmentation import felzenszwalb

COLOUR_BINS, TEXTURE_BINS, ORIENTATIONS = 25, 10, 8


def _colour_hist(pixels: np.ndarray) -> np.ndarray:
    h = np.concatenate([np.histogram(pixels[:, c], COLOUR_BINS, (0, 256))[0] for c in range(3)])
    return h / max(h.sum(), 1)


def _texture_hist(grad_mag: np.ndarray, grad_ori: np.ndarray, mask_idx) -> np.ndarray:
    """Gradient magnitude histograms, one per orientation bin per channel."""
    out = []
    for c in range(3):
        m, o = grad_mag[c][mask_idx], grad_ori[c][mask_idx]
        for k in range(ORIENTATIONS):
            sel = o == k
            out.append(np.histogram(m[sel], TEXTURE_BINS, (0, 1))[0] if sel.any()
                       else np.zeros(TEXTURE_BINS))
    h = np.concatenate(out).astype(np.float64)
    return h / max(h.sum(), 1)


def _gradients(img: np.ndarray):
    f = img.astype(np.float32) / 255.0
    gy, gx = np.gradient(f, axis=(0, 1))
    mag = np.clip(np.sqrt(gx ** 2 + gy ** 2), 0, 1).transpose(2, 0, 1)
    ori = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * ORIENTATIONS).astype(int) % ORIENTATIONS
    return mag, ori.transpose(2, 0, 1)


def _regions_from_segmentation(img, seg, grad_mag, grad_ori):
    labels = np.unique(seg)
    regions = {}
    for lab in labels:
        idx = np.nonzero(seg == lab)
        ys, xs = idx
        regions[int(lab)] = {
            "size": int(ys.size),
            "box": np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32),
            "colour": _colour_hist(img[idx]),
            "texture": _texture_hist(grad_mag, grad_ori, idx),
        }
    return regions


def _neighbours(seg) -> set:
    pairs = set()
    a, b = seg[:, :-1].ravel(), seg[:, 1:].ravel()
    pairs.update(map(tuple, np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)))
    a, b = seg[:-1].ravel(), seg[1:].ravel()
    pairs.update(map(tuple, np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)))
    return {(int(i), int(j)) for i, j in pairs if i != j}


def _merged_box(b1, b2):
    return np.array([min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])], np.float32)


def _similarity(r1, r2, im_size, weights):
    s_colour = np.minimum(r1["colour"], r2["colour"]).sum()
    s_texture = np.minimum(r1["texture"], r2["texture"]).sum()
    s_size = 1.0 - (r1["size"] + r2["size"]) / im_size
    bb = _merged_box(r1["box"], r2["box"])
    bb_size = max((bb[2] - bb[0]) * (bb[3] - bb[1]), 1.0)
    s_fill = 1.0 - (bb_size - r1["size"] - r2["size"]) / im_size
    wc, wt, ws, wf = weights
    return wc * s_colour + wt * s_texture + ws * s_size + wf * s_fill


def _hierarchical(img, seg, grad_mag, grad_ori, weights):
    """Greedy merging; every region that exists at any point contributes a box."""
    regions = _regions_from_segmentation(img, seg, grad_mag, grad_ori)
    im_size = img.shape[0] * img.shape[1]
    pairs = {p: _similarity(regions[p[0]], regions[p[1]], im_size, weights)
             for p in _neighbours(seg) if p[0] in regions and p[1] in regions}
    boxes = [r["box"] for r in regions.values()]
    next_label = max(regions) + 1
    while pairs:
        (i, j), _ = max(pairs.items(), key=lambda kv: kv[1])
        ri, rj = regions.pop(i), regions.pop(j)
        n = next_label
        next_label += 1
        total = ri["size"] + rj["size"]
        regions[n] = {
            "size": total,
            "box": _merged_box(ri["box"], rj["box"]),
            "colour": (ri["colour"] * ri["size"] + rj["colour"] * rj["size"]) / total,
            "texture": (ri["texture"] * ri["size"] + rj["texture"] * rj["size"]) / total,
        }
        boxes.append(regions[n]["box"])
        touched = {k for k in pairs if i in k or j in k}
        partners = {(a if b in (i, j) else b) for a, b in touched} - {i, j}
        for k in touched:
            pairs.pop(k)
        for p in partners:
            if p in regions:
                key = (min(p, n), max(p, n))
                pairs[key] = _similarity(regions[p], regions[n], im_size, weights)
    return boxes


def selective_search(img: np.ndarray, scales=(50, 150, 350), sigma: float = 0.7,
                     min_size: int = 25, min_box: int = 8, max_boxes: int = 400,
                     weights=(1.0, 1.0, 1.0, 1.0)) -> np.ndarray:
    """Region proposals for one RGB uint8 image, as an (N, 4) array of xyxy boxes."""
    grad_mag, grad_ori = _gradients(img)
    all_boxes = []
    for scale in scales:
        seg = felzenszwalb(img, scale=scale, sigma=sigma, min_size=min_size)
        all_boxes.extend(_hierarchical(img, seg, grad_mag, grad_ori, weights))
    if not all_boxes:
        return np.zeros((0, 4), np.float32)
    b = np.unique(np.asarray(all_boxes, np.float32).round(1), axis=0)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    keep = (w >= min_box) & (h >= min_box) & (w < img.shape[1]) & (h < img.shape[0])
    b = b[keep]
    if len(b) > max_boxes:                       # keep a spread of sizes, not just small ones
        order = np.argsort(-(w[keep] * h[keep]))
        b = b[order[np.linspace(0, len(b) - 1, max_boxes).astype(int)]]
    return b


def recall(proposals: np.ndarray, gt: np.ndarray, thresh: float = 0.5) -> float:
    """Share of ground-truth boxes matched by at least one proposal at the given IoU."""
    from .boxes import iou_matrix
    if len(gt) == 0:
        return float("nan")
    if len(proposals) == 0:
        return 0.0
    return float((iou_matrix(gt, proposals).max(axis=1) >= thresh).mean())
