# R-CNN-PyTorch

The original R-CNN (Girshick et al., 2014) implemented from scratch in PyTorch — selective
search, a CNN, per-class linear SVMs, per-class box regression — and demonstrated on
detecting roots in soil images. That demo runs on a CPU in about twelve minutes. A
[Faster R-CNN comparison](#compared-with-faster-r-cnn) on the same scenes takes about 40 more.

The main pipeline is deliberately *not* `torchvision`'s Faster R-CNN. The point is to
have each of R-CNN's four stages visible and separately measurable, including the two the
paper argued about: whether SVMs beat the fine-tuned softmax, and whether box regression
helps.

## About the data

The brief was corn roots in field or soil images. **No openly licensed, bounding-box
annotated corn-root dataset was reachable from the environment this was built in**, so the
demo generates its own scenes and says so everywhere it reports a number.

What was looked for and why it was not used:

| Source | Why not |
|---|---|
| [Hydroponic maize root images (Zenodo, 2026)](https://zenodo.org/records/20158020) | maize, annotated, open — but the host was unreachable from the build environment |
| Maize crown roots, Iowa State DataShare (Kelley et al.) | field-grown maize, but segmentation masks, and the host was unreachable |
| [`Minirhizotron_images_RootPainterDemo`](https://github.com/BenjaminDelory/Minirhizotron_images_RootPainterDemo) | real roots in soil and reachable, but grassland rather than maize, and the repository carries no licence, so the images cannot be redistributed here |

If you can reach any of them, `src/rcnn/realdata.py` loads image/mask pairs and converts
masks into detection boxes, and the rest of the pipeline is unchanged. See
[Using real data](#using-real-data).

### What the generator makes

Synthetic data is only worth anything if it is hard in the ways the real problem is hard.
The generator aims at that rather than at looking pretty, and the ground truth is exact:

* **roots are thin, curved and tapering**, so an axis-aligned box is a loose fit and IoU is
  unforgiving — the geometry problem real root detection has;
* **two classes that differ in tone, not shape** — live `root` (pale) and dead `residue`
  (dark) — so shape alone cannot separate them;
* **stones and soil cracks are drawn and never labelled**, so the background class contains
  things that look like something. Cracks are kept strictly thinner than any residue
  fragment: labelling two identical-looking objects differently would put a ceiling on
  precision that no model could pass;
* **objects are partly buried**, with a film of soil composited back over everything;
* **an object is labelled only if it is actually visible.** Visibility is measured after
  compositing — how many pixels changed, and by how much — because a dark fragment on dark
  soil can have a perfect alpha mask and still be invisible. Asking a detector to find
  something no one can see is a bug in the data, not a hard example.

![Synthetic scenes with ground-truth boxes](results/demo/figures/dataset.png)

## The pipeline

| Stage | What it does | Where |
|---|---|---|
| 1. Region proposals | selective search: Felzenszwalb over-segmentation at three scales, then greedy merging by colour, texture, size and fill | `proposals.py` |
| 2. CNN | each proposal warped to 64×64 with 16 px of context, a small conv net trained from scratch, 256-d embedding | `features.py` |
| 3. Classification | one linear SVM per class on those embeddings, with hard negative mining | `model.py` |
| 4. Localisation | one ridge regressor per class predicting the standard (dx, dy, log dw, log dh) correction | `model.py` |

Three details that are easy to lose and that the code calls out explicitly:

* **the three stages use different definitions of a positive.** CNN fine-tuning takes
  IoU ≥ 0.5 (loose, for many jittered views); the SVMs take only ground-truth boxes as
  positives and IoU < 0.3 as negatives (strict, because the SVM sets the final score); the
  regressors train only on proposals already at IoU ≥ 0.6, since a linear model asked to
  extrapolate from a distant proposal cannot;
* **no pre-trained weights.** R-CNN started from an ImageNet network; none was reachable
  here, and soil looks nothing like ImageNet anyway, so the CNN is trained from scratch;
* **scores are not thresholded at evaluation time.** Average precision is computed over a
  ranked list, so a fixed cut-off only removes recall — and a cut-off of 0 means two
  different things for an SVM margin and a softmax probability.

## Results

120 training scenes, 40 test scenes, 320×320, two classes, 287 proposals per image, one
run on two CPU cores: 190 s for selective search, 612 s to train, 64 s to evaluate.
Full output in [`results/demo/`](results/demo/). New to terms such as IoU or mAP? See the
[guide to reading the results](docs/results-guide.md).

| Variant | mAP @ IoU 0.5 | mAP @ IoU 0.75 | root AP | residue AP |
|---|---|---|---|---|
| proposal recall (the ceiling) | 0.968 | — | — | — |
| CNN softmax, no box regression | 0.668 | 0.293 | 0.649 | 0.687 |
| per-class SVM, no box regression | **0.667** | **0.313** | 0.627 | 0.707 |
| per-class SVM + box regression | 0.660 | 0.297 | 0.619 | 0.702 |

![Ablation](results/demo/figures/ablation.png)

**Proposals are not the bottleneck.** Selective search finds 96.8% of objects at IoU 0.5
and still 91.3% at IoU 0.7, so the gap between 0.97 and 0.67 is entirely the classifier's.

**The SVMs did not beat the softmax here**, unlike in the paper — 0.667 against 0.668 at
IoU 0.5. They are slightly ahead at the stricter IoU 0.75 (0.313 against 0.293), which fits
the idea that the SVM's harder positives make it fussier about box quality, but on two
classes and 40 test images this is not a difference worth defending.

**Box regression made things slightly worse**, which is the opposite of the paper's result,
so the pipeline measures *why* rather than just reporting it. On the proposals it is
applied to, mean IoU against the matched ground truth goes:

| | before | after | share improved |
|---|---|---|---|
| training set | 0.843 | 0.842 | 48% |
| test set | 0.835 | 0.827 | 39% |

The regressor fails to improve IoU **even on the data it was fitted to**. That rules out
overfitting and points at the representation: proposals are warped anisotropically to a
square, which throws away exactly the aspect-ratio and scale information needed to predict
a box correction. For the compact objects in PASCAL VOC enough survives the warp; for a
thin diagonal curve, where the box is decided by where the curve's extremes fall, it does
not. Proposals at IoU ≥ 0.6 already sit at 0.84, so there is little headroom and what
remains is the hardest part to predict.

<p>
<img src="results/demo/figures/detections.png" width="100%">
</p>

![Precision-recall](results/demo/figures/pr_curves.png)

## Compared with Faster R-CNN

`torchvision`'s Faster R-CNN with a ResNet-18 FPN backbone, **no pretrained weights**,
trained for 30 epochs on the same 120 scenes and scored on the same 40 test scenes with
the same AP code and NMS threshold (`src/rcnn/faster.py`).

| | classic R-CNN (SVM + box regression) | Faster R-CNN |
|---|---|---|
| mAP @ IoU 0.5 | 0.660 | **0.861** |
| mAP @ IoU 0.75 | 0.297 | **0.527** |
| root AP @ 0.5 | 0.619 | 0.866 |
| residue AP @ 0.5 | 0.702 | 0.855 |
| network parameters | 1.1 M (CNN only) | 28.3 M |
| training time, two CPU cores | about 10 min | about 40 min |
| inference per image | about 1.7 s, proposals included | about 0.27 s |

**This does not isolate the method.** Faster R-CNN here also has a far larger network,
trains longer and uses random flips, which classic R-CNN does not. The table says which
model to use, not how much of the gap each of those explains.

The number of epochs was fixed in the config beforehand, and the last epoch is the one
tested. Twenty separate validation scenes were used only to watch training: their mAP was
0.86 at epoch 20, 0.84 at 25 and 0.81 at 30, so expect a few points of noise from a set
this small. It is one run with one seed.

<p>
<img src="results/faster/detections.png" width="100%">
</p>

Full output, including the loss history, is in [`results/faster/report.json`](results/faster/report.json).

## Running it

```bash
pip install -e ".[dev]"                     # or: pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pytest                                      # ~60 s, 60 tests
python -m rcnn.pipeline --config config/ci_tiny.yaml --outdir run    # ~40 s
python -m rcnn.pipeline --config config/demo.yaml   --outdir run     # ~12 min
python -m rcnn.faster   --config config/demo.yaml   --outdir run     # ~40 min
```

Selective search is cached on disk, keyed on the images and the proposal settings, so a
second run of the same config skips it.

## Using real data

```python
from rcnn.realdata import load_mask_dataset
from rcnn.proposals import selective_search
from rcnn.model import RCNN, RCNNConfig

data = load_mask_dataset("root", tile=320)          # root/images/*.png and root/masks/*.png
props = [selective_search(s["image"]) for s in data]
model = RCNN(RCNNConfig(n_classes=1)).fit(data[:80], props[:80])
```

Root datasets are published as segmentation masks, so `boxes_from_mask` takes each
connected component as one object. That conversion is lossy in a way worth knowing about:
two roots that touch become one box, and one root crossed by another becomes several. It
is how most root-detection benchmarks are built, but it is a modelling decision, not ground
truth.

## Layout

```
src/rcnn/synth.py      the scene generator and its visibility rule
src/rcnn/proposals.py  selective search, and the recall that caps everything
src/rcnn/boxes.py      IoU, NMS, the box parameterisation
src/rcnn/features.py   warping and the CNN stage
src/rcnn/model.py      SVMs, box regressors, inference, the regression diagnostic
src/rcnn/evaluate.py   VOC-style average precision
src/rcnn/realdata.py   mask-to-box adapter for real datasets
src/rcnn/pipeline.py   the classic R-CNN experiment end to end
src/rcnn/faster.py     the Faster R-CNN comparison
```

60 tests, mostly checking things against values worked out by hand rather than against the
code's own output: IoU on boxes whose overlap is written out in the test, AP on cases where
the answer is obvious (a duplicate detection is a false positive; a perfect box in the
wrong image is a false positive; a stricter IoU threshold cannot raise AP), the box
encoding's scale invariance, and that every labelled object in a generated scene really
does stand out from the soil around it.

## What this is not

* **Not corn root data, and not any real data.** No conclusion here says anything about
  roots. The objects were drawn by `numpy`.
* **Not fast.** R-CNN runs the CNN once per proposal — roughly 287 forward passes an image.
  That is the specific inefficiency Fast R-CNN and then Faster R-CNN set out to remove,
  and seeing it is part of the point.
* **Not a strong detector.** Two classes, 120 training images, a CNN trained from scratch,
  about 0.66 mAP. A modern one-stage detector with a pre-trained backbone would do better
  with less effort.
* **The synthetic/real gap is real.** Soil texture here is fractal noise, roots are smooth
  parametric curves, and nothing is out of focus, occluded by a tube wall or lit unevenly
  in the ways a minirhizotron image is.
