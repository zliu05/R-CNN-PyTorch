"""The warping and the CNN stage."""
import numpy as np
import torch

from rcnn.features import CONTEXT, WARP, SmallConvNet, extract, softmax_scores, to_tensor, warp_crops


def test_warp_shape_and_context(scenes):
    img = scenes[0]["image"]
    boxes = np.array([[10, 10, 40, 80], [0, 0, 20, 20], [150, 150, 190, 190]], np.float32)
    crops = warp_crops(img, boxes)
    assert crops.shape == (3, WARP, WARP, 3) and crops.dtype == np.uint8


def test_warp_ignores_aspect_ratio():
    """A tall box and a wide box of the same content must both fill the square."""
    img = np.zeros((100, 100, 3), np.uint8)
    img[40:60, 10:90] = 255
    tall = warp_crops(img, np.array([[45, 10, 55, 90]], np.float32), context=0)[0]
    wide = warp_crops(img, np.array([[10, 45, 90, 55]], np.float32), context=0)[0]
    assert tall.shape == wide.shape == (WARP, WARP, 3)
    assert tall.mean() > 0 and wide.mean() > 0


def test_warp_clamps_to_the_image_edges():
    img = np.full((50, 50, 3), 128, np.uint8)
    crops = warp_crops(img, np.array([[-20, -20, 10, 10], [45, 45, 80, 80]], np.float32))
    assert crops.shape == (2, WARP, WARP, 3)
    assert np.isfinite(crops).all()


def test_context_margin_changes_the_crop():
    img = np.zeros((100, 100, 3), np.uint8)
    img[20:40, 20:40] = 200
    box = np.array([[20, 20, 40, 40]], np.float32)
    assert not np.array_equal(warp_crops(img, box, context=0), warp_crops(img, box, context=CONTEXT))


def test_normalisation_is_roughly_centred(scenes):
    x = to_tensor(warp_crops(scenes[0]["image"], np.array([[10, 10, 60, 60]], np.float32)))
    assert x.shape == (1, 3, WARP, WARP)
    assert abs(float(x.mean())) < 4.0


def test_network_shapes_and_eval_determinism():
    torch.manual_seed(0)
    m = SmallConvNet(3).eval()
    crops = np.random.default_rng(0).integers(0, 256, (5, WARP, WARP, 3), dtype=np.uint8)
    f = extract(m, crops)
    assert f.shape == (5, 256)
    assert np.allclose(f, extract(m, crops), atol=1e-6)      # eval mode is deterministic
    p = softmax_scores(m, crops)
    assert p.shape == (5, 3)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)


def test_cnn_learns_a_separable_toy_problem():
    """Bright crops are class 1, dark crops class 0: the network must get this nearly right."""
    from rcnn.features import train_cnn
    rng = np.random.default_rng(0)
    n = 160
    dark = rng.integers(0, 90, (n, WARP, WARP, 3), dtype=np.uint8)
    bright = rng.integers(165, 256, (n, WARP, WARP, 3), dtype=np.uint8)
    crops = np.concatenate([dark, bright])
    labels = np.array([0] * n + [1] * n)
    model = train_cnn(crops, labels, 2, epochs=2, batch_size=32, seed=0,
                      pos_fraction=0.5, log=lambda *a: None)
    pred = softmax_scores(model, crops).argmax(1)
    assert (pred == labels).mean() > 0.9
