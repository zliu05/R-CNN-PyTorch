"""The CNN stage: warp a proposal to a fixed square, and learn a feature vector for it.

The original R-CNN took a CNN pre-trained on ImageNet and fine-tuned it on warped
proposals. No pre-trained weights were reachable from the environment this was built in,
and in any case soil images look nothing like ImageNet, so this trains a small network
from scratch. The structure of the stage is unchanged: a softmax classifier supervises the
representation, and the layer below it is what the SVMs and box regressors later consume.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WARP = 64          # proposals are warped to this square, ignoring aspect ratio, as in R-CNN
CONTEXT = 16       # px of surrounding image kept around each proposal, as in R-CNN


def warp_crops(image: np.ndarray, boxes: np.ndarray, size: int = WARP,
               context: int = CONTEXT) -> np.ndarray:
    """Crop each box with a fixed context margin and resize to `size` x `size`.

    R-CNN warps anisotropically on purpose: the aspect ratio of a proposal is thrown away,
    so a long thin root and a short fat one land on the same grid. The context margin is
    what stops a tight box from losing the object's surroundings entirely.
    """
    import cv2

    h, w = image.shape[:2]
    out = np.empty((len(boxes), size, size, 3), np.uint8)
    for i, b in enumerate(np.asarray(boxes, np.float32).reshape(-1, 4)):
        x0 = int(np.clip(np.floor(b[0]) - context, 0, w - 1))
        y0 = int(np.clip(np.floor(b[1]) - context, 0, h - 1))
        x1 = int(np.clip(np.ceil(b[2]) + context, x0 + 1, w))
        y1 = int(np.clip(np.ceil(b[3]) + context, y0 + 1, h))
        out[i] = cv2.resize(image[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LINEAR)
    return out


class SmallConvNet(nn.Module):
    """Four stride-2 blocks to a 256-d embedding, then a linear classifier."""

    def __init__(self, n_classes: int, embed: int = 256):
        super().__init__()
        chans = [3, 32, 64, 128, 128]
        blocks = []
        for i in range(4):
            blocks += [nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                       nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True),
                       nn.Conv2d(chans[i + 1], chans[i + 1], 3, padding=1, bias=False),
                       nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
        self.body = nn.Sequential(*blocks)
        self.embed = nn.Sequential(nn.Flatten(), nn.Linear(chans[-1] * 4 * 4, embed),
                                   nn.BatchNorm1d(embed), nn.ReLU(inplace=True))
        self.head = nn.Linear(embed, n_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(self.body(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


MEAN = torch.tensor([0.45, 0.38, 0.30]).view(1, 3, 1, 1)
STD = torch.tensor([0.22, 0.20, 0.18]).view(1, 3, 1, 1)


def to_tensor(crops: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def train_cnn(crops: np.ndarray, labels: np.ndarray, n_classes: int, epochs: int = 6,
              batch_size: int = 64, lr: float = 1e-3, seed: int = 0,
              pos_fraction: float = 0.25, log=print) -> SmallConvNet:
    """Fine-tuning stage. Each batch is built with a fixed share of foreground windows,
    because proposals are overwhelmingly background and an unbalanced batch collapses to
    predicting background for everything."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallConvNet(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_idx = np.flatnonzero(labels > 0)
    neg_idx = np.flatnonzero(labels == 0)
    n_pos = max(1, int(batch_size * pos_fraction))
    n_neg = batch_size - n_pos
    steps = max(1, len(labels) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    y_all = torch.from_numpy(labels.astype(np.int64))
    for ep in range(epochs):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for _ in range(steps):
            idx = np.concatenate([rng.choice(pos_idx, n_pos, replace=len(pos_idx) < n_pos),
                                  rng.choice(neg_idx, n_neg, replace=len(neg_idx) < n_neg)])
            x = to_tensor(crops[idx])
            y = y_all[idx]
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += int((logits.argmax(1) == y).sum())
            tot += len(idx)
        log(f"  epoch {ep + 1}/{epochs}  loss {loss_sum / tot:.4f}  balanced-batch acc {correct / tot:.3f}")
    model.eval()
    return model


@torch.no_grad()
def extract(model: SmallConvNet, crops: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Embeddings for a stack of warped crops."""
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        out.append(model.features(to_tensor(crops[i: i + batch_size])).numpy())
    return np.concatenate(out) if out else np.zeros((0, 256), np.float32)


@torch.no_grad()
def softmax_scores(model: SmallConvNet, crops: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        out.append(torch.softmax(model(to_tensor(crops[i: i + batch_size])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features), np.float32)
