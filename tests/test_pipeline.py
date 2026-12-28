"""End-to-end run on a tiny configuration, with the claims the README makes."""
import json
from pathlib import Path

import pytest

from rcnn.pipeline import run

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    return run(ROOT / "config" / "ci_tiny.yaml", out, log=lambda *a: None), out


def test_outputs_exist(report):
    rep, out = report
    assert (out / "report.json").exists()
    for f in ("dataset.png", "detections.png", "pr_curves.png", "ablation.png"):
        assert (out / "figures" / f).exists(), f
    assert json.loads((out / "report.json").read_text())["results"]


def test_proposal_recall_is_the_ceiling(report):
    """Every variant's mAP must sit at or below the recall of the proposals it ran on."""
    rep, _ = report
    ceiling = rep["proposals"]["recall@0.5"]
    assert ceiling > 0.7
    for name, res in rep["results"].items():
        assert res["mAP"] <= ceiling + 1e-9, name


def test_every_variant_produced_a_number(report):
    rep, _ = report
    assert len(rep["results"]) == 3
    for res in rep["results"].values():
        assert 0.0 <= res["mAP"] <= 1.0
        assert set(res["per_class"]) == {"root", "residue"}
        assert res["mAP"] >= res["AP50_95_style_mAP75"] - 1e-9   # a stricter IoU cannot score higher


def test_the_svm_stage_beats_the_softmax(report):
    """R-CNN's own ablation: scoring with per-class SVMs beats the fine-tuned softmax."""
    rep, _ = report
    softmax = rep["results"]["CNN softmax, no box regression"]["mAP"]
    svm = rep["results"]["per-class SVM, no box regression"]["mAP"]
    assert svm > softmax


def test_proposal_cache_is_keyed_on_the_images(tmp_path):
    """A cache keyed only on split size would serve the wrong boxes after any data change."""
    from rcnn.proposals import selective_search
    from rcnn.pipeline import cached_proposals
    from rcnn.synth import SceneConfig, make_scene
    cfg = SceneConfig(size=128)
    a = [make_scene(1, cfg)]
    b = [make_scene(2, cfg)]
    pa = cached_proposals(a, tmp_path, "t", {"max_boxes": 60}, log=lambda *x: None)
    pb = cached_proposals(b, tmp_path, "t", {"max_boxes": 60}, log=lambda *x: None)
    assert len(list(tmp_path.glob("*.npz"))) == 2
    assert not (len(pa[0]) == len(pb[0]) and (pa[0] == pb[0]).all())
    again = cached_proposals(a, tmp_path, "t", {"max_boxes": 60}, log=lambda *x: None)
    assert (again[0] == pa[0]).all()
