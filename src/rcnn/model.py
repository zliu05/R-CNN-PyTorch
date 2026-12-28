"""The R-CNN detector: proposals, a CNN, per-class linear SVMs, per-class box regressors.

The three stages are trained separately and on deliberately different definitions of a
positive example, which is one of the details that makes R-CNN work and is easy to lose:

  CNN fine-tuning   positive if IoU >= 0.5 with a ground-truth box of that class.
                    A loose rule, which gives the network many jittered views of each
                    object and keeps it from overfitting the handful of exact boxes.
  SVM training      positive only for ground-truth boxes themselves; negative below
                    IoU 0.3; anything between is discarded. A strict rule, because the
                    SVM decides the final score and must not be taught that a sloppy
                    box is a good detection.
  Box regression    trained only on proposals already close to an object (IoU >= 0.6).
                    A regressor fitted on distant proposals is asked to extrapolate, and
                    the linear model cannot.

Scores at test time come from the SVMs, not the softmax, which is how the original was
built. `use_svm=False` falls back to the softmax so the two can be compared.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVC

from . import features as F
from .boxes import clip_to_image, decode, encode, iou_matrix, nms
from .proposals import selective_search


@dataclass
class RCNNConfig:
    n_classes: int = 2                  # foreground classes; background is added internally
    # proposal labelling
    cnn_pos_iou: float = 0.5
    cnn_neg_iou: float = 0.3
    svm_neg_iou: float = 0.3
    reg_pos_iou: float = 0.6
    # training
    crops_per_image: int = 110
    epochs: int = 6
    batch_size: int = 64
    lr: float = 1e-3
    svm_C: float = 1e-3
    hard_negative_rounds: int = 1
    ridge_alpha: float = 1000.0
    # inference. The default keeps every proposal: average precision is computed over a
    # ranked list, so a fixed cut-off only removes recall, and a cut-off of 0 would mean
    # two different things for an SVM margin and a softmax probability - it would discard
    # the SVM's entire low-confidence tail while keeping all of the softmax's, which makes
    # the two look different for a reason that has nothing to do with either model.
    score_thresh: float = float("-inf")
    nms_iou: float = 0.3
    max_detections: int = 50
    seed: int = 0
    proposal_kwargs: dict = field(default_factory=dict)


def label_proposals(proposals: np.ndarray, gt_boxes: np.ndarray, gt_labels: np.ndarray,
                    pos_iou: float, neg_iou: float):
    """Assign a class to each proposal, plus the ground-truth box it is matched to.

    Returns (labels, matched_gt_index, best_iou). Label 0 is background; -1 means the
    proposal falls in the ignore band between the two thresholds.
    """
    n = len(proposals)
    if len(gt_boxes) == 0:
        return np.zeros(n, np.int64), np.full(n, -1), np.zeros(n, np.float32)
    ious = iou_matrix(proposals, gt_boxes)
    best = ious.argmax(1)
    best_iou = ious.max(1)
    labels = np.full(n, -1, np.int64)
    labels[best_iou < neg_iou] = 0
    pos = best_iou >= pos_iou
    labels[pos] = gt_labels[best[pos]]
    return labels, np.where(pos, best, -1), best_iou


class RCNN:
    def __init__(self, cfg: RCNNConfig = RCNNConfig()):
        self.cfg = cfg
        self.cnn = None
        self.svms: dict[int, LinearSVC] = {}
        self.regressors: dict[int, Ridge] = {}
        self.image_size = None

    # ---------------------------------------------------------------- proposals
    def propose(self, image: np.ndarray) -> np.ndarray:
        return selective_search(image, **self.cfg.proposal_kwargs)

    # ---------------------------------------------------------------- training
    def fit(self, dataset, proposals_per_image, log=print):
        """`dataset` is a list of dicts with image/boxes/labels; `proposals_per_image` a
        matching list of proposal arrays (cached, because selective search is the slow part)."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        self.image_size = dataset[0]["image"].shape[0]

        log("stage 1/4  building the CNN training set")
        crops, labels = [], []
        for sample, props in zip(dataset, proposals_per_image):
            lab, _, _ = label_proposals(props, sample["boxes"], sample["labels"],
                                        cfg.cnn_pos_iou, cfg.cnn_neg_iou)
            # ground-truth boxes are added as positives: with few objects per image the
            # proposals alone give the network very little clean foreground to learn from
            boxes = np.vstack([props, sample["boxes"]]) if len(sample["boxes"]) else props
            lab = np.concatenate([lab, sample["labels"]]) if len(sample["boxes"]) else lab
            keep = np.flatnonzero(lab >= 0)
            if len(keep) > cfg.crops_per_image:
                pos = keep[lab[keep] > 0]
                neg = keep[lab[keep] == 0]
                n_neg = max(0, cfg.crops_per_image - len(pos))
                keep = np.concatenate([pos, rng.choice(neg, min(n_neg, len(neg)), replace=False)])
            crops.append(F.warp_crops(sample["image"], boxes[keep]))
            labels.append(lab[keep])
        crops = np.concatenate(crops)
        labels = np.concatenate(labels)
        log(f"           {len(crops):,} warped windows "
            f"({int((labels > 0).sum()):,} foreground, {int((labels == 0).sum()):,} background)")

        log("stage 2/4  fine-tuning the CNN")
        self.cnn = F.train_cnn(crops, labels, cfg.n_classes + 1, epochs=cfg.epochs,
                               batch_size=cfg.batch_size, lr=cfg.lr, seed=cfg.seed, log=log)
        del crops

        log("stage 3/4  extracting features and training one linear SVM per class")
        feats, svm_labels, reg_rows = [], [], []
        for sample, props in zip(dataset, proposals_per_image):
            boxes = np.vstack([props, sample["boxes"]]) if len(sample["boxes"]) else props
            f = F.extract(self.cnn, F.warp_crops(sample["image"], boxes))
            feats.append(f)
            n_prop = len(props)
            # SVM labels: ground truth positive, far-away proposals negative, rest ignored
            lab = np.full(len(boxes), -1, np.int64)
            if len(sample["boxes"]):
                ious = iou_matrix(props, sample["boxes"])
                lab[:n_prop][ious.max(1) < cfg.svm_neg_iou] = 0
                lab[n_prop:] = sample["labels"]
            else:
                lab[:] = 0
            svm_labels.append(lab)
            # box-regression targets from proposals that already overlap an object well
            if len(sample["boxes"]):
                rlab, midx, biou = label_proposals(props, sample["boxes"], sample["labels"],
                                                   cfg.reg_pos_iou, cfg.svm_neg_iou)
                sel = np.flatnonzero((rlab > 0) & (biou >= cfg.reg_pos_iou))
                if len(sel):
                    reg_rows.append((f[:n_prop][sel], rlab[sel],
                                     encode(props[sel], sample["boxes"][midx[sel]])))
        feats = np.concatenate(feats)
        svm_labels = np.concatenate(svm_labels)

        for c in range(1, cfg.n_classes + 1):
            pos = feats[svm_labels == c]
            neg = feats[svm_labels == 0]
            svm = self._fit_svm(pos, neg, rng)
            self.svms[c] = svm
            log(f"           class {c}: {len(pos)} positives, {len(neg)} negatives")

        log("stage 4/4  training one bounding-box regressor per class")
        for c in range(1, cfg.n_classes + 1):
            X = np.concatenate([r[0][r[1] == c] for r in reg_rows if (r[1] == c).any()]) \
                if any((r[1] == c).any() for r in reg_rows) else np.zeros((0, feats.shape[1]), np.float32)
            Y = np.concatenate([r[2][r[1] == c] for r in reg_rows if (r[1] == c).any()]) \
                if len(X) else np.zeros((0, 4), np.float32)
            if len(X) >= 10:
                self.regressors[c] = Ridge(alpha=cfg.ridge_alpha).fit(X, Y)
                log(f"           class {c}: fitted on {len(X)} proposals")
            else:
                log(f"           class {c}: only {len(X)} proposals above IoU "
                    f"{cfg.reg_pos_iou}, regressor skipped")
        return self

    def _fit_svm(self, pos: np.ndarray, neg: np.ndarray, rng) -> LinearSVC:
        """Train, then re-train on the negatives the first model got wrong.

        Hard negative mining is in R-CNN because the negative set is enormous and almost
        all of it is trivially easy; a model trained on a random sample of it spends its
        capacity on windows it already classifies correctly.
        """
        cfg = self.cfg
        svm = LinearSVC(C=cfg.svm_C, class_weight="balanced", max_iter=5000, dual="auto")
        if len(pos) == 0 or len(neg) == 0:
            svm.fit(np.vstack([pos, neg, np.zeros((2, pos.shape[1] if len(pos) else neg.shape[1]))]),
                    np.array([1] * len(pos) + [0] * len(neg) + [0, 1]))
            return svm
        sub = neg if len(neg) <= 20000 else neg[rng.choice(len(neg), 20000, replace=False)]
        svm.fit(np.vstack([pos, sub]), np.array([1] * len(pos) + [0] * len(sub)))
        for _ in range(cfg.hard_negative_rounds):
            scores = svm.decision_function(neg)
            hard = neg[scores > -1.0]
            if len(hard) < 10:
                break
            if len(hard) > 20000:
                hard = hard[rng.choice(len(hard), 20000, replace=False)]
            svm = LinearSVC(C=cfg.svm_C, class_weight="balanced", max_iter=5000, dual="auto")
            svm.fit(np.vstack([pos, hard]), np.array([1] * len(pos) + [0] * len(hard)))
        return svm

    # ---------------------------------------------------------------- inference
    def detect(self, image: np.ndarray, proposals: np.ndarray | None = None,
               use_svm: bool = True, use_bbox_reg: bool = True) -> dict:
        cfg = self.cfg
        props = self.propose(image) if proposals is None else proposals
        if len(props) == 0:
            return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32),
                    "labels": np.zeros(0, np.int64)}
        crops = F.warp_crops(image, props)
        if use_svm:
            feats = F.extract(self.cnn, crops)
            scores = np.stack([self.svms[c].decision_function(feats)
                               for c in range(1, cfg.n_classes + 1)], 1)
        else:
            feats = F.extract(self.cnn, crops) if use_bbox_reg else None
            scores = F.softmax_scores(self.cnn, crops)[:, 1:]

        out_b, out_s, out_l = [], [], []
        for ci in range(cfg.n_classes):
            c = ci + 1
            s = scores[:, ci]
            keep = np.flatnonzero(s > cfg.score_thresh)
            if len(keep) == 0:
                continue
            b = props[keep]
            if use_bbox_reg and c in self.regressors:
                b = clip_to_image(decode(b, self.regressors[c].predict(feats[keep])),
                                  image.shape[0])
            k = nms(b, s[keep], cfg.nms_iou)[: cfg.max_detections]
            out_b.append(b[k])
            out_s.append(s[keep][k])
            out_l.append(np.full(len(k), c, np.int64))
        if not out_b:
            return {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32),
                    "labels": np.zeros(0, np.int64)}
        return {"boxes": np.concatenate(out_b), "scores": np.concatenate(out_s),
                "labels": np.concatenate(out_l)}

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def bbox_regression_diagnostic(model: "RCNN", dataset, proposals, iou_min: float = 0.6) -> dict:
    """Does the box regressor actually tighten the boxes it is applied to?

    mAP alone cannot answer this: a regressor could be improving most boxes and ruining a
    few, or doing nothing at all, and the headline number would look similar either way.
    This measures IoU against the matched ground truth, before and after the correction,
    on exactly the proposals the regressor was designed for.
    """
    from . import features as F
    from .boxes import clip_to_image, decode, iou_pairs

    before, after = [], []
    for sample, props in zip(dataset, proposals):
        if len(sample["boxes"]) == 0 or len(props) == 0:
            continue
        lab, midx, biou = label_proposals(props, sample["boxes"], sample["labels"],
                                          iou_min, model.cfg.svm_neg_iou)
        sel = np.flatnonzero((lab > 0) & (biou >= iou_min))
        if len(sel) == 0:
            continue
        feats = F.extract(model.cnn, F.warp_crops(sample["image"], props[sel]))
        for c in np.unique(lab[sel]):
            if c not in model.regressors:
                continue
            m = lab[sel] == c
            gt = sample["boxes"][midx[sel][m]]
            new = clip_to_image(decode(props[sel][m], model.regressors[c].predict(feats[m])),
                                sample["image"].shape[0])
            before.extend(iou_pairs(props[sel][m], gt).tolist())
            after.extend(iou_pairs(new, gt).tolist())
    if not before:
        return {"n": 0}
    before, after = np.asarray(before), np.asarray(after)
    return {"n": int(len(before)),
            "mean_iou_before": round(float(before.mean()), 4),
            "mean_iou_after": round(float(after.mean()), 4),
            "share_improved": round(float((after > before).mean()), 4)}
