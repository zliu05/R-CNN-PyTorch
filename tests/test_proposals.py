"""Selective search: the pieces, and the recall that caps everything downstream."""
import numpy as np

from rcnn.boxes import iou_matrix
from rcnn.proposals import _merged_box, _neighbours, recall, selective_search


def test_neighbour_pairs():
    seg = np.array([[0, 0, 1], [0, 2, 1], [2, 2, 1]])
    pairs = _neighbours(seg)
    assert (0, 1) in pairs and (0, 2) in pairs and (1, 2) in pairs
    assert all(i < j for i, j in pairs)


def test_merged_box_is_the_union():
    assert _merged_box([1, 2, 5, 6], [4, 0, 7, 3]).tolist() == [1, 0, 7, 6]


def test_proposals_are_valid_and_varied(scenes):
    p = selective_search(scenes[0]["image"], max_boxes=120)
    assert 10 < len(p) <= 120
    assert (p[:, 2] > p[:, 0]).all() and (p[:, 3] > p[:, 1]).all()
    assert (p >= 0).all()
    areas = (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])
    assert areas.max() / areas.min() > 4           # a range of scales, not one size


def test_proposals_cover_the_objects(scenes):
    """Recall is the ceiling on the detector: whatever is missed here is lost for good."""
    rs = [recall(selective_search(s["image"]), s["boxes"], 0.5) for s in scenes[:3]]
    assert np.mean(rs) >= 0.85


def test_recall_edge_cases():
    assert recall(np.zeros((0, 4)), np.array([[0, 0, 10, 10]], np.float32)) == 0.0
    assert np.isnan(recall(np.array([[0, 0, 10, 10]], np.float32), np.zeros((0, 4))))
    assert recall(np.array([[0, 0, 10, 10]], np.float32),
                  np.array([[0, 0, 10, 10]], np.float32)) == 1.0


def test_deterministic(scenes):
    a = selective_search(scenes[1]["image"])
    b = selective_search(scenes[1]["image"])
    assert np.array_equal(a, b)
