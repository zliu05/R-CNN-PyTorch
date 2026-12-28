"""Average precision, checked against cases whose answer can be written down."""
import numpy as np

from rcnn.evaluate import average_precision, evaluate


def test_perfect_and_empty():
    ap, _, _ = average_precision([[0, 0, 10, 10]], [0.9], [0], [[0, 0, 10, 10]], [0])
    assert ap == 1.0
    ap, _, _ = average_precision([], [], [], [[0, 0, 10, 10]], [0])
    assert ap == 0.0
    assert np.isnan(average_precision([[0, 0, 1, 1]], [1.0], [0], [], [])[0])


def test_duplicate_detection_is_a_false_positive():
    """Two boxes on one object: the second cannot be a second true positive."""
    preds = [[0, 0, 10, 10], [0, 0, 10, 10]]
    ap, rec, prec = average_precision(preds, [0.9, 0.8], [0, 0], [[0, 0, 10, 10]], [0])
    assert rec.tolist() == [1.0, 1.0]
    assert prec.tolist() == [1.0, 0.5]
    assert ap == 1.0                       # all recall is reached before the duplicate


def test_ranking_matters():
    """One hit and one miss: AP is higher when the hit is scored above the miss."""
    gt, gi = [[0, 0, 10, 10], [50, 50, 60, 60]], [0, 0]
    good, _, _ = average_precision([[0, 0, 10, 10], [90, 90, 99, 99]], [0.9, 0.1], [0, 0], gt, gi)
    bad, _, _ = average_precision([[0, 0, 10, 10], [90, 90, 99, 99]], [0.1, 0.9], [0, 0], gt, gi)
    assert good == 0.5
    assert bad < good


def test_iou_threshold_bites():
    pred = [[0, 0, 10, 10]]
    gt = [[2, 0, 12, 10]]                  # IoU = 8/12
    assert average_precision(pred, [0.9], [0], gt, [0], 0.5)[0] == 1.0
    assert average_precision(pred, [0.9], [0], gt, [0], 0.75)[0] == 0.0


def test_detections_do_not_cross_images():
    """A perfect box in the wrong image is a false positive, not a hit."""
    ap, _, _ = average_precision([[0, 0, 10, 10]], [0.9], [1], [[0, 0, 10, 10]], [0])
    assert ap == 0.0


def test_evaluate_aggregates_per_class():
    ds = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32),
           "labels": np.array([1, 2])}]
    det = [{"boxes": np.array([[0, 0, 10, 10]], np.float32), "scores": np.array([0.9]),
            "labels": np.array([1])}]
    res = evaluate(det, ds, 2, 0.5, ("root", "residue"))
    assert res["per_class"]["root"]["ap"] == 1.0
    assert res["per_class"]["residue"]["ap"] == 0.0
    assert res["mAP"] == 0.5
