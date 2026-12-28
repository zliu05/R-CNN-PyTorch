"""The mask-to-box adapter, including the cases where the conversion loses information."""
import numpy as np
import pytest

from rcnn.realdata import boxes_from_mask, load_mask_dataset, tile_image


def test_boxes_from_a_simple_mask():
    m = np.zeros((100, 100), np.uint8)
    m[10:30, 20:60] = 1
    m[70:95, 10:25] = 255
    b = boxes_from_mask(m)
    assert len(b) == 2
    assert sorted(map(list, b.tolist())) == [[10.0, 70.0, 25.0, 95.0], [20.0, 10.0, 60.0, 30.0]]


def test_small_components_are_dropped():
    m = np.zeros((50, 50), np.uint8)
    m[10:14, 10:14] = 1                      # 16 px, below the default min_area
    assert len(boxes_from_mask(m, min_area=40)) == 0
    assert len(boxes_from_mask(m, min_area=10, min_side=3)) == 1


def test_touching_objects_merge_into_one_box():
    """The documented limitation: connectivity decides, not biology."""
    m = np.zeros((60, 60), np.uint8)
    m[10:20, 10:30] = 1
    m[10:20, 30:50] = 1                      # abuts the first, so they are one component
    assert len(boxes_from_mask(m)) == 1
    m2 = m.copy()
    m2[:, 29:31] = 0                         # a two-pixel gap separates them again
    assert len(boxes_from_mask(m2)) == 2


def test_empty_mask():
    assert boxes_from_mask(np.zeros((40, 40), np.uint8)).shape == (0, 4)


def test_tiling_covers_and_keeps_shape():
    img = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    mask = np.zeros((200, 200), np.uint8)
    tiles = list(tile_image(img, mask, 100))
    assert len(tiles) == 4
    assert all(t[0].shape == (100, 100, 3) for t in tiles)


def test_loader_round_trip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    img = np.full((320, 320, 3), 60, np.uint8)
    mask = np.zeros((320, 320), np.uint8)
    mask[100:160, 40:200] = 255
    cv2.imwrite(str(tmp_path / "images" / "a.png"), img)
    cv2.imwrite(str(tmp_path / "masks" / "a.png"), mask)
    ds = load_mask_dataset(tmp_path, tile=320)
    assert len(ds) == 1
    assert ds[0]["boxes"].tolist() == [[40.0, 100.0, 200.0, 160.0]]
    assert ds[0]["labels"].tolist() == [1]
    assert ds[0]["image"].shape == (320, 320, 3)


def test_loader_errors_without_the_expected_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mask_dataset(tmp_path)
