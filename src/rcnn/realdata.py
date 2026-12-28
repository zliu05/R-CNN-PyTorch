"""Adapter for real root images, so the pipeline can be pointed at a downloaded dataset.

Root datasets are almost always published as *segmentation* masks, not detection boxes,
because that is what root phenotyping needs. This turns masks into the boxes R-CNN wants:
split a binary mask into connected components, and take each component's bounding box as
one object.

That conversion is lossy, and the loss is worth understanding before trusting any number
it produces. Two roots that touch anywhere become one component and therefore one box; one
root crossed by another is split into several. For a crown of fine roots the result is not
really "one box per root" but "one box per connected piece of root". It is still a
reasonable detection target, and it is how most root-detection benchmarks are built, but
it is a modelling decision rather than ground truth handed down from the annotation.

Expected layout, which matches the usual image/mask pairing:

    root/
      images/   img001.png img002.png ...
      masks/    img001.png img002.png ...   (0 = background, non-zero = root)

Usage:
    from rcnn.realdata import load_mask_dataset
    data = load_mask_dataset("root", tile=320)
    # then exactly as the synthetic demo: proposals -> RCNN().fit(data, proposals)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def boxes_from_mask(mask: np.ndarray, min_area: int = 40, min_side: int = 6,
                    connectivity: int = 8) -> np.ndarray:
    """Bounding box of every connected component of a binary mask."""
    import cv2

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    out = []
    for i in range(1, n):                       # component 0 is the background
        x, y, w, h, a = stats[i]
        if a >= min_area and w >= min_side and h >= min_side:
            out.append([x, y, x + w, y + h])
    return np.asarray(out, np.float32).reshape(-1, 4)


def tile_image(image: np.ndarray, mask: np.ndarray, tile: int, stride: int | None = None):
    """Cut a large image into square tiles.

    Minirhizotron and shovelomics images run to several thousand pixels a side. Selective
    search on a whole one is slow and produces proposals far larger than any root, so the
    demo works on tiles of roughly the size the synthetic scenes use.
    """
    stride = stride or tile
    h, w = image.shape[:2]
    for y in range(0, max(h - tile + 1, 1), stride):
        for x in range(0, max(w - tile + 1, 1), stride):
            yield (image[y:y + tile, x:x + tile],
                   mask[y:y + tile, x:x + tile] if mask is not None else None)


def load_mask_dataset(root: str | Path, tile: int | None = 320, stride: int | None = None,
                      label: int = 1, min_area: int = 40, drop_empty: bool = True,
                      limit: int | None = None) -> list[dict]:
    """Load image/mask pairs into the same dict format the synthetic generator produces."""
    import cv2

    root = Path(root)
    img_dir, mask_dir = root / "images", root / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir} and {mask_dir}")
    out = []
    for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        candidates = [mask_dir / (img_path.stem + s) for s in IMAGE_SUFFIXES]
        mask_path = next((c for c in candidates if c.exists()), None)
        if mask_path is None:
            continue
        image = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        pieces = tile_image(image, mask, tile, stride) if tile else [(image, mask)]
        for im, mk in pieces:
            if im.shape[0] < 16 or im.shape[1] < 16:
                continue
            boxes = boxes_from_mask(mk, min_area=min_area)
            if drop_empty and len(boxes) == 0:
                continue
            out.append({"image": np.ascontiguousarray(im), "boxes": boxes,
                        "labels": np.full(len(boxes), label, np.int64),
                        "source": str(img_path)})
            if limit and len(out) >= limit:
                return out
    return out
