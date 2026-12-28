"""Box maths, checked against values worked out by hand."""
import numpy as np
import pytest

from rcnn.boxes import area, clip_to_image, decode, encode, iou_matrix, iou_pairs, nms


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30], [0, 0, 20, 10]], np.float32)
    got = iou_matrix(a, b)[0]
    # overlap 25, union 175 -> 1/7 for the second box; 100/200 for the fourth
    assert np.allclose(got, [1.0, 25 / 175, 0.0, 0.5], atol=1e-6)
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 4)
    assert area(b).tolist() == [100, 100, 100, 200]


def test_iou_is_symmetric_and_bounded(scenes):
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 100, (20, 2))
    boxes = np.hstack([a, a + rng.uniform(1, 40, (20, 2))]).astype(np.float32)
    m = iou_matrix(boxes, boxes)
    assert np.allclose(m, m.T, atol=1e-6)
    assert (m >= 0).all() and (m <= 1 + 1e-6).all()
    assert np.allclose(np.diag(m), 1.0, atol=1e-6)


def test_encode_decode_roundtrip():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 80, (50, 2))
    props = np.hstack([p, p + rng.uniform(5, 50, (50, 2))]).astype(np.float32)
    g = rng.uniform(0, 80, (50, 2))
    gt = np.hstack([g, g + rng.uniform(5, 50, (50, 2))]).astype(np.float32)
    assert np.allclose(decode(props, encode(props, gt), max_log=10), gt, atol=1e-3)


def test_encode_is_scale_invariant():
    """The same relative shift on a big and a small box must give the same target."""
    small = np.array([[10, 10, 20, 20]], np.float32)
    big = np.array([[100, 100, 200, 200]], np.float32)
    t_small = encode(small, np.array([[11, 10, 21, 20]], np.float32))     # shifted 10% of width
    t_big = encode(big, np.array([[110, 100, 210, 200]], np.float32))
    assert np.allclose(t_small, t_big, atol=1e-6)


def test_decode_clips_runaway_predictions():
    p = np.array([[0, 0, 10, 10]], np.float32)
    out = decode(p, np.array([[0, 0, 50, 50]], np.float32), max_log=1.0)
    assert (out[0, 2] - out[0, 0]) <= 10 * np.e + 1e-3


def test_nms_suppresses_and_orders():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.3)
    assert keep.tolist() == [0, 2]                      # the near-duplicate is dropped
    assert nms(boxes, np.array([0.1, 0.8, 0.7]), 0.3).tolist() == [1, 2]
    assert nms(np.zeros((0, 4)), np.zeros(0)).size == 0
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.99).tolist() == [0, 1, 2]


def test_clip():
    out = clip_to_image(np.array([[-5, -5, 400, 400]], np.float32), 320)
    assert out.tolist() == [[0, 0, 320, 320]]


def test_iou_pairs_matches_the_diagonal_of_the_matrix():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 50, (12, 2))
    a = np.hstack([p, p + rng.uniform(2, 30, (12, 2))]).astype(np.float32)
    q = rng.uniform(0, 50, (12, 2))
    b = np.hstack([q, q + rng.uniform(2, 30, (12, 2))]).astype(np.float32)
    assert np.allclose(iou_pairs(a, b), np.diag(iou_matrix(a, b)), atol=1e-6)
    with pytest.raises(ValueError):
        iou_pairs(a, b[:3])
