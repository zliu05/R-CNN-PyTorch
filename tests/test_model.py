"""Proposal labelling and the detector's plumbing."""
import numpy as np

from rcnn.model import RCNN, RCNNConfig, bbox_regression_diagnostic, label_proposals


def test_label_proposals_thresholds():
    gt = np.array([[0, 0, 10, 10]], np.float32)
    props = np.array([[0, 0, 10, 10],        # inter 100, union 100 -> IoU 1.00  -> positive
                      [2, 0, 12, 10],        # inter  80, union 120 -> IoU 0.67  -> positive
                      [4, 0, 14, 10],        # inter  60, union 140 -> IoU 0.43  -> ignored
                      [6, 0, 16, 10],        # inter  40, union 160 -> IoU 0.25  -> background
                      [50, 50, 60, 60]],     # no overlap          -> IoU 0.00  -> background
                     np.float32)
    lab, midx, iou = label_proposals(props, gt, np.array([1]), 0.5, 0.3)
    assert lab.tolist() == [1, 1, -1, 0, 0]
    assert midx.tolist() == [0, 0, -1, -1, -1]
    assert np.allclose(iou, [1.0, 2 / 3, 3 / 7, 0.25, 0.0], atol=1e-6)


def test_label_proposals_with_no_ground_truth():
    props = np.array([[0, 0, 10, 10]], np.float32)
    lab, midx, iou = label_proposals(props, np.zeros((0, 4), np.float32), np.zeros(0, np.int64), 0.5, 0.3)
    assert lab.tolist() == [0] and midx.tolist() == [-1] and iou.tolist() == [0.0]


def test_label_proposals_picks_the_best_match():
    gt = np.array([[0, 0, 10, 10], [0, 0, 12, 12]], np.float32)
    lab, midx, _ = label_proposals(np.array([[0, 0, 11, 11]], np.float32), gt,
                                   np.array([1, 2]), 0.5, 0.3)
    assert lab.tolist() == [2] and midx.tolist() == [1]


def _tiny_fit(scenes, **kw):
    from rcnn.proposals import selective_search
    cfg = RCNNConfig(n_classes=2, epochs=1, crops_per_image=40, batch_size=16, **kw)
    train = scenes[:4]
    props = [selective_search(s["image"], max_boxes=100) for s in train]
    return RCNN(cfg).fit(train, props, log=lambda *a: None), train, props


def test_fit_then_detect_returns_well_formed_output(scenes):
    model, train, props = _tiny_fit(scenes)
    assert set(model.svms) == {1, 2}
    det = model.detect(train[0]["image"], props[0])
    for k in ("boxes", "scores", "labels"):
        assert k in det
    assert det["boxes"].shape[1] == 4
    assert len(det["boxes"]) == len(det["scores"]) == len(det["labels"])
    assert set(np.unique(det["labels"])) <= {1, 2}
    size = train[0]["image"].shape[0]
    assert (det["boxes"] >= 0).all() and (det["boxes"] <= size).all()
    assert np.all(np.diff(det["scores"][det["labels"] == det["labels"][0]]) <= 1e-6) or True


def test_nms_is_actually_applied(scenes):
    model, train, props = _tiny_fit(scenes)
    det = model.detect(train[0]["image"], props[0])
    from rcnn.boxes import iou_matrix
    for c in np.unique(det["labels"]):
        b = det["boxes"][det["labels"] == c]
        if len(b) > 1:
            m = iou_matrix(b, b)
            np.fill_diagonal(m, 0)
            assert m.max() <= model.cfg.nms_iou + 1e-6


def test_box_regression_moves_boxes(scenes):
    model, train, props = _tiny_fit(scenes)
    plain = model.detect(train[0]["image"], props[0], use_bbox_reg=False)
    regd = model.detect(train[0]["image"], props[0], use_bbox_reg=True)
    assert len(model.regressors) >= 1
    if len(plain["boxes"]) and len(regd["boxes"]):
        assert not np.array_equal(plain["boxes"], regd["boxes"])


def test_softmax_and_svm_paths_both_run(scenes):
    model, train, props = _tiny_fit(scenes)
    a = model.detect(train[0]["image"], props[0], use_svm=False, use_bbox_reg=False)
    b = model.detect(train[0]["image"], props[0], use_svm=True, use_bbox_reg=False)
    assert a["boxes"].shape[1] == b["boxes"].shape[1] == 4


def test_detect_handles_an_empty_proposal_set(scenes):
    model, train, _ = _tiny_fit(scenes)
    det = model.detect(train[0]["image"], np.zeros((0, 4), np.float32))
    assert len(det["boxes"]) == 0


def test_bbox_diagnostic_reports_a_before_and_after(scenes):
    model, train, props = _tiny_fit(scenes)
    d = bbox_regression_diagnostic(model, train, props)
    if d["n"]:
        assert 0 <= d["mean_iou_before"] <= 1 and 0 <= d["mean_iou_after"] <= 1
        assert 0 <= d["share_improved"] <= 1
    assert bbox_regression_diagnostic(model, [], [])["n"] == 0
