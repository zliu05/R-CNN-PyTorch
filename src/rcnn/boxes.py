"""Box geometry: overlap, non-maximum suppression, and the R-CNN box parameterisation."""
from __future__ import annotations

import numpy as np


def area(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    return np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union; shape (len(a), len(b))."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.3) -> np.ndarray:
    """Greedy non-maximum suppression; returns kept indices, highest score first."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return np.empty(0, int)
    order = np.argsort(-np.asarray(scores, np.float32))
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i: i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= thresh]
    return np.asarray(keep, int)


def encode(proposals: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The R-CNN regression targets: scale-invariant centre shift and log size ratio.

    t_x = (G_x - P_x) / P_w,  t_y = (G_y - P_y) / P_h,
    t_w = log(G_w / P_w),     t_h = log(G_h / P_h)
    """
    p = np.asarray(proposals, np.float32).reshape(-1, 4)
    g = np.asarray(targets, np.float32).reshape(-1, 4)
    pw, ph = np.maximum(p[:, 2] - p[:, 0], 1e-3), np.maximum(p[:, 3] - p[:, 1], 1e-3)
    px, py = p[:, 0] + 0.5 * pw, p[:, 1] + 0.5 * ph
    gw, gh = np.maximum(g[:, 2] - g[:, 0], 1e-3), np.maximum(g[:, 3] - g[:, 1], 1e-3)
    gx, gy = g[:, 0] + 0.5 * gw, g[:, 1] + 0.5 * gh
    return np.stack([(gx - px) / pw, (gy - py) / ph, np.log(gw / pw), np.log(gh / ph)], 1)


def decode(proposals: np.ndarray, deltas: np.ndarray, max_log: float = 1.0) -> np.ndarray:
    """Apply regression deltas to proposals. Log ratios are clipped so a wild prediction
    cannot produce a box many times the image size."""
    p = np.asarray(proposals, np.float32).reshape(-1, 4)
    d = np.asarray(deltas, np.float32).reshape(-1, 4)
    pw, ph = np.maximum(p[:, 2] - p[:, 0], 1e-3), np.maximum(p[:, 3] - p[:, 1], 1e-3)
    px, py = p[:, 0] + 0.5 * pw, p[:, 1] + 0.5 * ph
    gx, gy = d[:, 0] * pw + px, d[:, 1] * ph + py
    gw = pw * np.exp(np.clip(d[:, 2], -max_log, max_log))
    gh = ph * np.exp(np.clip(d[:, 3], -max_log, max_log))
    return np.stack([gx - 0.5 * gw, gy - 0.5 * gh, gx + 0.5 * gw, gy + 0.5 * gh], 1)


def clip_to_image(boxes: np.ndarray, size: int) -> np.ndarray:
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, size)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, size)
    return b


def iou_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise IoU of two equal-length box arrays (a[i] against b[i])."""
    a = np.asarray(a, np.float32).reshape(-1, 4)
    b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) != len(b):
        raise ValueError("iou_pairs needs equal-length arrays")
    lt = np.maximum(a[:, :2], b[:, :2])
    rb = np.minimum(a[:, 2:], b[:, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, 0] * wh[:, 1]
    union = area(a) + area(b) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
