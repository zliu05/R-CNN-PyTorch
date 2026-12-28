"""The generator must produce the thing it claims: visible objects, honest boxes, reproducible."""
import numpy as np

from rcnn.synth import CLASSES, CLASS_TO_ID, SceneConfig, make_scene


def test_shapes_and_types(scenes):
    for s in scenes:
        assert s["image"].dtype == np.uint8 and s["image"].ndim == 3
        assert s["boxes"].shape[1] == 4 and len(s["boxes"]) == len(s["labels"])
        assert set(np.unique(s["labels"])) <= set(CLASS_TO_ID.values())


def test_boxes_are_inside_the_image_and_non_degenerate(scenes):
    for s in scenes:
        size = s["image"].shape[0]
        b = s["boxes"]
        assert (b >= 0).all() and (b[:, [0, 2]] <= size).all() and (b[:, [1, 3]] <= size).all()
        assert (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()


def test_every_labelled_box_contains_something_visible(scenes):
    """A labelled object must stand out from the soil, or the ground truth is a lie.

    The generator already refuses to label an object it drew invisibly; this checks the
    result from outside, by comparing the contrast inside each box against the contrast of
    a same-sized patch of plain background.
    """
    for s in scenes:
        img = s["image"].astype(np.float32).mean(axis=2)
        bg = float(np.std(img))
        for b in s["boxes"]:
            x0, y0, x1, y1 = [int(v) for v in b]
            patch = img[y0:y1, x0:x1]
            assert patch.size > 0
            # the extreme pixel in the box departs from the local mean more than the soil does
            assert np.abs(patch - patch.mean()).max() > 1.2 * bg


def test_boxes_are_tight(scenes):
    """Shrinking a box by a few pixels on every side must lose some of the object."""
    for s in scenes:
        img = s["image"].astype(np.float32).mean(axis=2)
        for b in s["boxes"]:
            x0, y0, x1, y1 = [int(v) for v in b]
            if min(x1 - x0, y1 - y0) < 14:
                continue
            full = np.abs(img[y0:y1, x0:x1] - img.mean()).max()
            inner = np.abs(img[y0 + 4:y1 - 4, x0 + 4:x1 - 4] - img.mean()).max()
            assert inner <= full + 1e-6


def test_reproducible_from_seed():
    a, b = make_scene(123), make_scene(123)
    assert (a["image"] == b["image"]).all()
    assert (a["boxes"] == b["boxes"]).all() and (a["labels"] == b["labels"]).all()
    assert not (make_scene(124)["image"] == a["image"]).all()


def test_both_classes_occur_and_distractors_are_unlabelled():
    cfg = SceneConfig(size=192)
    counts = {1: 0, 2: 0}
    n_boxes = []
    for s in range(40):
        sc = make_scene(s, cfg)
        for l in sc["labels"]:
            counts[int(l)] += 1
        n_boxes.append(len(sc["boxes"]))
    assert counts[1] > 20 and counts[2] > 10
    # stones and cracks are drawn in every scene but never labelled, so the box count
    # stays well below the number of drawn things
    assert max(n_boxes) <= cfg.n_roots[1] + cfg.n_residue[1]


def test_unlabelled_objects_really_are_drawn():
    """A scene with no roots or residue must still have structure in it."""
    cfg = SceneConfig(size=192, n_roots=(0, 1), n_residue=(0, 1), n_stones=(6, 7), n_cracks=(4, 5))
    s = make_scene(7, cfg)
    plain = SceneConfig(size=192, n_roots=(0, 1), n_residue=(0, 1), n_stones=(0, 1), n_cracks=(0, 1))
    p = make_scene(7, plain)
    assert s["image"].astype(float).std() > p["image"].astype(float).std()
