import numpy as np
import pytest
import torch

from rcnn.faster import build_model, detect, flip, to_tensor


def test_flip_moves_boxes_with_the_pixels():
    img = np.zeros((10, 20, 3), np.uint8)
    img[2:5, 3:9] = 255                          # box x 3..9, y 2..5
    for h, v, want in [(True, False, [11, 2, 17, 5]),
                       (False, True, [3, 5, 9, 8]),
                       (True, True, [11, 5, 17, 8])]:
        out, boxes = flip(img, np.array([[3, 2, 9, 5]], np.float32), h, v)
        assert boxes[0].tolist() == want
        x0, y0, x1, y1 = want
        assert (out[y0:y1, x0:x1] == 255).all()
        assert out.sum() == img.sum()


def test_flip_does_not_modify_its_input():
    boxes = np.array([[3, 2, 9, 5]], np.float32)
    flip(np.zeros((10, 20, 3), np.uint8), boxes, True, True)
    assert boxes[0].tolist() == [3, 2, 9, 5]


def test_to_tensor_is_channels_first_in_unit_range():
    t = to_tensor(np.full((4, 6, 3), 255, np.uint8))
    assert t.shape == (3, 4, 6) and t.dtype == torch.float32 and float(t.max()) == 1.0


def test_model_trains_one_step_and_detects_in_range():
    torch.manual_seed(0)
    model = build_model(2, image_size=128)
    img = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    model.train()
    losses = model([to_tensor(img)], [{"boxes": torch.tensor([[10.0, 20, 60, 90]]),
                                       "labels": torch.tensor([1])}])
    total = sum(losses.values())
    total.backward()
    assert len(losses) == 4 and bool(torch.isfinite(total))
    out = detect(model, img)
    assert set(out["labels"].tolist()) <= {1, 2}
    if len(out["boxes"]):
        assert out["boxes"].min() >= 0 and out["boxes"].max() <= 128
        assert out["scores"].max() <= 1


def test_model_has_no_frozen_batch_norm():
    from torchvision.ops import FrozenBatchNorm2d

    assert not any(isinstance(m, FrozenBatchNorm2d) for m in build_model(2).modules())
