"""End-to-end demo: build the data, run selective search, train R-CNN, run the ablation.

The ablation is the experiment. R-CNN's own paper reported that replacing the fine-tuned
softmax with per-class SVMs, and then adding box regression, each raised mAP; this repeats
that comparison on a dataset small enough to run on a laptop CPU.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from . import plotting
from .evaluate import evaluate
from .model import RCNN, RCNNConfig, bbox_regression_diagnostic
from .proposals import recall as proposal_recall
from .proposals import selective_search
from .synth import CLASSES, SceneConfig, make_scene


def build_split(n: int, seed0: int, scene_cfg: SceneConfig) -> list[dict]:
    return [make_scene(seed0 + i, scene_cfg) for i in range(n)]


def cached_proposals(split: list[dict], cache: Path, tag: str, kwargs: dict, log=print):
    """Selective search is the slowest stage, so results are cached on disk.

    The key covers the images themselves and the proposal settings, not just the split
    size: a cache keyed on size alone would silently serve boxes belonging to a different
    dataset after any change to the scene generator.
    """
    import hashlib

    cache.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(repr(sorted(kwargs.items())).encode())
    for s in split:
        h.update(s["image"].tobytes())
    f = cache / f"proposals_{tag}_{len(split)}_{h.hexdigest()[:12]}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        log(f"  reusing cached proposals: {f.name}")
        return [z[k] for k in sorted(z.files, key=lambda s: int(s.split("_")[1]))]
    t = time.time()
    props = []
    for i, s in enumerate(split):
        props.append(selective_search(s["image"], **kwargs))
        if (i + 1) % 25 == 0:
            log(f"  selective search {i + 1}/{len(split)}  ({(time.time() - t) / (i + 1):.2f} s/image)")
    np.savez_compressed(f, **{f"p_{i}": p for i, p in enumerate(props)})
    return props


def run(config: str | Path, outdir: str | Path, log=print) -> dict:
    raw = yaml.safe_load(Path(config).read_text())
    scene_cfg = SceneConfig(**raw.get("scene", {}))
    rcnn_cfg = RCNNConfig(n_classes=len(CLASSES), **raw.get("rcnn", {}))
    n_train, n_test = raw["data"]["n_train"], raw["data"]["n_test"]
    out = Path(outdir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timings = {}

    log(f"building {n_train} training and {n_test} test scenes")
    train = build_split(n_train, 0, scene_cfg)
    test = build_split(n_test, 10_000, scene_cfg)

    log("running selective search")
    t = time.time()
    p_train = cached_proposals(train, out / "cache", "train", rcnn_cfg.proposal_kwargs, log)
    p_test = cached_proposals(test, out / "cache", "test", rcnn_cfg.proposal_kwargs, log)
    timings["proposals_s"] = round(time.time() - t, 1)

    rec = {f"recall@{thr}": round(float(np.nanmean(
        [proposal_recall(p, s["boxes"], thr) for p, s in zip(p_test, test)])), 4)
        for thr in (0.5, 0.7)}
    n_props = float(np.mean([len(p) for p in p_test]))
    log(f"  {n_props:.0f} proposals/image; test {rec}")

    log("training")
    t = time.time()
    model = RCNN(rcnn_cfg).fit(train, p_train, log=log)
    timings["train_s"] = round(time.time() - t, 1)

    log("checking whether box regression tightens the boxes it is applied to")
    diag = {"train": bbox_regression_diagnostic(model, train, p_train),
            "test": bbox_regression_diagnostic(model, test, p_test)}
    for split, d in diag.items():
        if d.get("n"):
            log(f"  {split}: IoU {d['mean_iou_before']:.3f} -> {d['mean_iou_after']:.3f} "
                f"on {d['n']} proposals, {d['share_improved']:.0%} improved")

    log("evaluating the three variants")
    variants = [("CNN softmax, no box regression", dict(use_svm=False, use_bbox_reg=False)),
                ("per-class SVM, no box regression", dict(use_svm=True, use_bbox_reg=False)),
                ("per-class SVM + box regression", dict(use_svm=True, use_bbox_reg=True))]
    results, detections = {}, {}
    t = time.time()
    for name, kw in variants:
        dets = [model.detect(s["image"], p, **kw) for s, p in zip(test, p_test)]
        results[name] = evaluate(dets, test, rcnn_cfg.n_classes, 0.5, CLASSES)
        results[name]["AP50_95_style_mAP75"] = evaluate(
            dets, test, rcnn_cfg.n_classes, 0.75, CLASSES)["mAP"]
        detections[name] = dets
        log(f"  {name}: mAP@0.5 = {results[name]['mAP']:.3f}  mAP@0.75 = "
            f"{results[name]['AP50_95_style_mAP75']:.3f}")
    timings["inference_s"] = round(time.time() - t, 1)

    best = variants[-1][0]
    plotting.scene_examples(test, out / "figures" / "dataset.png", CLASSES,
                            title="Synthetic root-in-soil scenes with their ground-truth boxes")
    plotting.detection_grid(test, detections[best], out / "figures" / "detections.png",
                            CLASSES, max_per_image=4,
                            title=f"Detections from the full pipeline, mAP@0.5 = {results[best]['mAP']:.2f}")
    plotting.pr_curves({k.replace(", no box regression", "").replace("per-class ", ""): v
                        for k, v in results.items()},
                       out / "figures" / "pr_curves.png",
                       "Precision against recall, per class, at IoU 0.5")
    rows = [{"variant": "proposal recall (ceiling)", "mAP": rec["recall@0.5"], "ceiling": True}]
    rows += [{"variant": k.replace("per-class ", ""), "mAP": v["mAP"]} for k, v in results.items()]
    plotting.ablation_bars(rows, out / "figures" / "ablation.png",
                           "Each stage of R-CNN, on the same proposals")

    timings["total_s"] = round(time.time() - t0, 1)
    report = {"config_file": str(config), "classes": list(CLASSES),
              "n_train": n_train, "n_test": n_test,
              "proposals": {"mean_per_image": round(n_props, 1), **rec},
              "scene_config": {k: list(v) if isinstance(v, tuple) else v
                               for k, v in scene_cfg.__dict__.items()},
              "rcnn_config": model.config_dict(),
              "bbox_regression_diagnostic": diag,
              "results": {k: {kk: vv for kk, vv in v.items() if kk != "per_class"} |
                          {"per_class": {c: {"ap": d["ap"], "n_gt": d["n_gt"], "n_pred": d["n_pred"]}
                                         for c, d in v["per_class"].items()}}
                          for k, v in results.items()},
              "timings_s": timings}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    import pickle

    import torch
    torch.save(model.cnn.state_dict(), out / "cnn.pt")
    with open(out / "heads.pkl", "wb") as fh:
        pickle.dump({"svms": model.svms, "regressors": model.regressors, "cfg": model.cfg}, fh)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the R-CNN root-detection demo.")
    ap.add_argument("--config", default="config/demo.yaml")
    ap.add_argument("--outdir", default="run")
    a = ap.parse_args(argv)
    rep = run(a.config, a.outdir)
    print(json.dumps({"results": {k: v["mAP"] for k, v in rep["results"].items()},
                      "proposals": rep["proposals"], "timings_s": rep["timings_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
