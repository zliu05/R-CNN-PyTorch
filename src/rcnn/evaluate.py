"""Detection metrics: VOC-style average precision with all-point interpolation."""
from __future__ import annotations

import numpy as np

from .boxes import iou_matrix


def average_precision(pred_boxes, pred_scores, pred_images, gt_boxes, gt_images,
                      iou_thresh: float = 0.5):
    """AP for one class. Each ground-truth box may be matched at most once; later
    detections on the same object count as false positives, as in the VOC protocol."""
    n_gt = len(gt_boxes)
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    if len(pred_boxes) == 0:
        return 0.0, np.zeros(1), np.zeros(1)
    order = np.argsort(-np.asarray(pred_scores))
    pred_boxes = np.asarray(pred_boxes, np.float32)[order]
    pred_images = np.asarray(pred_images)[order]
    gt_images = np.asarray(gt_images)
    gt_boxes = np.asarray(gt_boxes, np.float32)
    taken = np.zeros(n_gt, bool)
    tp = np.zeros(len(pred_boxes))
    fp = np.zeros(len(pred_boxes))
    by_image = {im: np.flatnonzero(gt_images == im) for im in np.unique(gt_images)}
    for i, (box, im) in enumerate(zip(pred_boxes, pred_images)):
        cand = by_image.get(im, np.empty(0, int))
        if len(cand) == 0:
            fp[i] = 1
            continue
        ious = iou_matrix(box[None], gt_boxes[cand])[0]
        j = int(ious.argmax())
        if ious[j] >= iou_thresh and not taken[cand[j]]:
            taken[cand[j]] = True
            tp[i] = 1
        else:
            fp[i] = 1
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):          # make precision monotone decreasing
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    ap = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    return ap, recall, precision


def evaluate(detections: list[dict], dataset: list[dict], n_classes: int,
             iou_thresh: float = 0.5, class_names=None) -> dict:
    """mAP over classes, plus per-class AP and the curve points."""
    out = {"iou_thresh": iou_thresh, "per_class": {}}
    aps = []
    for c in range(1, n_classes + 1):
        pb, ps, pi = [], [], []
        gb, gi = [], []
        for i, (det, sample) in enumerate(zip(detections, dataset)):
            m = det["labels"] == c
            pb.extend(det["boxes"][m])
            ps.extend(det["scores"][m])
            pi.extend([i] * int(m.sum()))
            gm = sample["labels"] == c
            gb.extend(sample["boxes"][gm])
            gi.extend([i] * int(gm.sum()))
        ap, rec, prec = average_precision(pb, ps, pi, gb, gi, iou_thresh)
        name = class_names[c - 1] if class_names else str(c)
        out["per_class"][name] = {"ap": round(float(ap), 4), "n_gt": len(gb),
                                  "n_pred": len(pb),
                                  "curve": {"recall": rec.tolist(), "precision": prec.tolist()}}
        if not np.isnan(ap):
            aps.append(ap)
    out["mAP"] = round(float(np.mean(aps)), 4) if aps else float("nan")
    return out
