"""Faster R-CNN on the same scenes, as a comparison with the classic pipeline.

torchvision's implementation with a ResNet-18 FPN backbone and no pretrained weights.
The test scenes, the AP code and the NMS threshold are the ones classic R-CNN uses.
The schedule comes from the config and is not chosen by looking at the test set; the
validation scenes are only for watching training, and the last epoch is what gets tested.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

from .evaluate import evaluate
from .synth import CLASSES, SceneConfig, make_scene

VAL_SEED0 = 20_000      # disjoint from training (0..) and test (10_000..)


def _group_norm(channels: int) -> nn.GroupNorm:
    # torchvision defaults to frozen batch norm, which only makes sense with pretrained
    # weights; group norm also behaves well at a batch size of 4.
    return nn.GroupNorm(32, channels)


def build_model(n_classes: int, image_size: int = 320, nms_iou: float = 0.3) -> FasterRCNN:
    """`n_classes` counts object classes only; background is added here."""
    backbone = resnet_fpn_backbone(backbone_name="resnet18", weights=None,
                                   norm_layer=_group_norm, trainable_layers=5)
    levels = 5
    anchors = AnchorGenerator(sizes=tuple((s,) for s in (16, 32, 64, 128, 256)),
                              aspect_ratios=((0.33, 1.0, 3.0),) * levels)
    return FasterRCNN(backbone, num_classes=n_classes + 1,
                      min_size=image_size, max_size=image_size,
                      rpn_anchor_generator=anchors,
                      rpn_pre_nms_top_n_train=600, rpn_post_nms_top_n_train=300,
                      rpn_pre_nms_top_n_test=600, rpn_post_nms_top_n_test=300,
                      box_batch_size_per_image=128,
                      box_score_thresh=0.0,      # AP ranks the whole list
                      box_nms_thresh=nms_iou, box_detections_per_img=100)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0


def flip(image: np.ndarray, boxes: np.ndarray, horizontal: bool, vertical: bool):
    """Mirror an image and its xyxy boxes together."""
    h, w = image.shape[:2]
    boxes = np.array(boxes, np.float32, copy=True).reshape(-1, 4)
    if horizontal:
        image = image[:, ::-1]
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    if vertical:
        image = image[::-1]
        boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
    return image, boxes


@torch.no_grad()
def detect(model: FasterRCNN, image: np.ndarray) -> dict:
    model.eval()
    out = model([to_tensor(image)])[0]
    return {k: out[k].numpy() for k in ("boxes", "scores", "labels")}


def score(model, split, n_classes: int) -> dict:
    dets = [detect(model, s["image"]) for s in split]
    res = evaluate(dets, split, n_classes, 0.5, CLASSES)
    res["mAP75"] = evaluate(dets, split, n_classes, 0.75, CLASSES)["mAP"]
    res["detections"] = dets
    return res


def train_model(model, train, val, *, epochs: int, batch_size: int, lr: float,
                seed: int, val_every: int, log=print) -> list[dict]:
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = int(np.ceil(len(train) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t, losses = time.time(), []
        order = rng.permutation(len(train))
        for b in range(steps):
            images, targets = [], []
            for i in order[b * batch_size:(b + 1) * batch_size]:
                s = train[i]
                img, boxes = flip(s["image"], s["boxes"], rng.random() < 0.5, rng.random() < 0.5)
                images.append(to_tensor(img))
                targets.append({"boxes": torch.from_numpy(boxes),
                                "labels": torch.as_tensor(s["labels"], dtype=torch.int64)})
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss became {float(loss.detach())} at epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
               "seconds": round(time.time() - t, 1)}
        if val and (epoch % val_every == 0 or epoch == epochs):
            row["val_mAP"] = score(model, val, len(CLASSES))["mAP"]
        history.append(row)
        log("  " + "  ".join(f"{k}={v}" for k, v in row.items()))
    return history


def run(config: str | Path, outdir: str | Path, log=print) -> dict:
    raw = yaml.safe_load(Path(config).read_text())
    scene_cfg = SceneConfig(**raw.get("scene", {}))
    cfg = raw["faster_rcnn"]
    n_train, n_test = raw["data"]["n_train"], raw["data"]["n_test"]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])

    train = [make_scene(i, scene_cfg) for i in range(n_train)]
    val = [make_scene(VAL_SEED0 + i, scene_cfg) for i in range(cfg["n_val"])]
    test = [make_scene(10_000 + i, scene_cfg) for i in range(n_test)]

    model = build_model(len(CLASSES), scene_cfg.size, cfg["nms_iou"])
    t = time.time()
    history = train_model(model, train, val, epochs=cfg["epochs"],
                          batch_size=cfg["batch_size"], lr=cfg["lr"], seed=cfg["seed"],
                          val_every=cfg["val_every"], log=log)
    train_s = round(time.time() - t, 1)

    t = time.time()
    res = score(model, test, len(CLASSES))
    infer_s = round(time.time() - t, 1)

    report = {"model": "Faster R-CNN, ResNet-18 FPN, no pretrained weights",
              "config": cfg, "n_train": n_train, "n_val": cfg["n_val"], "n_test": n_test,
              "n_parameters": int(sum(p.numel() for p in model.parameters())),
              "mAP": res["mAP"], "mAP75": res["mAP75"],
              "per_class": {c: {k: d[k] for k in ("ap", "n_gt", "n_pred")}
                            for c, d in res["per_class"].items()},
              "history": history,
              "timings_s": {"train_s": train_s, "inference_s": infer_s}}
    (out / "faster_report.json").write_text(json.dumps(report, indent=2))
    torch.save(model.state_dict(), out / "faster_rcnn.pt")

    from . import plotting

    (out / "figures").mkdir(exist_ok=True)
    plotting.detection_grid(test, res["detections"], out / "figures" / "faster_detections.png",
                            CLASSES, max_per_image=4,
                            title=f"Faster R-CNN detections, mAP@0.5 = {res['mAP']:.2f}")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train and test Faster R-CNN on the root scenes.")
    ap.add_argument("--config", default="config/demo.yaml")
    ap.add_argument("--outdir", default="run")
    a = ap.parse_args(argv)
    rep = run(a.config, a.outdir, log=lambda m: print(m, flush=True))
    print(json.dumps({k: rep[k] for k in ("mAP", "mAP75", "per_class", "timings_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
