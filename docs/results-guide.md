# How to read the results

Every term used in the result tables, figures and `report.json` files, in plain words.

* [The task](#the-task)
* [Scoring a detector](#scoring-a-detector)
* [Classic R-CNN](#classic-r-cnn)
* [Faster R-CNN](#faster-r-cnn)
* [Training terms](#training-terms)
* [The data](#the-data)
* [Field-by-field: report.json](#field-by-field-reportjson)
* [The figures](#the-figures)
* [What to be careful about](#what-to-be-careful-about)

## The task

**Object detection** means finding each object in an image, drawing a box around it and
naming its class. It differs from *classification* (one label per image) and
*segmentation* (a label per pixel).

**Class.** The kind of object. Here there are two: `root` (pale, alive) and `residue`
(dark, dead plant material). **Background** is everything else.

**Bounding box.** An upright rectangle, stored as `x0, y0, x1, y1` in pixels: the left,
top, right and bottom edges.

**Ground truth.** The correct boxes and classes, known here because the images were
generated. `n_gt` counts them.

**Detection** (or **prediction**). A box, a class and a score that the model outputs.

**Score.** How strongly the model backs a detection. It is only used to *rank* detections.
The scales differ: a softmax or Faster R-CNN score lies between 0 and 1, while an SVM
score is a distance from a decision boundary and can be negative or above 1.

## Scoring a detector

### IoU (intersection over union)

How well two boxes overlap: the area they share divided by the area they cover together.
1 is a perfect match and 0 is no overlap. Two 10×10 boxes offset sideways by 5 pixels
share 50 pixels and cover 150, so their IoU is 0.33.

A detection counts as correct only if its class is right and its IoU with a ground-truth
box reaches a threshold. **IoU 0.5** is the lenient, common choice. **IoU 0.75** asks for a
much tighter box.

### True positives, false positives, precision, recall

* **True positive:** a correct detection.
* **False positive:** a wrong one. A second detection of an object that is already matched
  is also a false positive.
* **Precision:** of the detections made, the share that are correct.
* **Recall:** of the real objects, the share that were found.

Keeping more low-scoring detections can raise recall but usually lowers precision.

### AP and mAP

**AP (average precision)** summarises that trade-off for one class. Detections are sorted
by score, precision and recall are recomputed as each one is added, and AP is the area
under the resulting curve. This repo uses the all-point method from the PASCAL VOC
benchmark, which first removes the curve's dips.

**mAP (mean average precision)** is the plain average of the classes' AP. `root` and
`residue` weigh equally, although there are 124 roots and only 55 residue fragments in the
test set.

`mAP @ 0.5` and `mAP @ 0.75` are mAP at those IoU thresholds. The report key
`AP50_95_style_mAP75` is a poor name: it holds **mAP at IoU 0.75** only. It is *not* the
COCO benchmark's AP50:95, which averages over ten thresholds.

## Classic R-CNN

"Region-based convolutional neural network" (Girshick et al., 2014). It guesses where
objects might be, then judges each guess separately.

**1. Region proposals.** Candidate boxes that may contain an object, without a class yet.

* **Selective search** produces them by cutting the image into small patches of similar
  colour and merging neighbours step by step, keeping a box around each result. Merging
  favours patches that are alike in colour and texture, small, and fit together well.
* **Felzenszwalb segmentation** is the method that makes the starting patches.
* **Proposal recall** is the share of real objects that at least one proposal covers at a
  given IoU, averaged over images. It is a **ceiling**: an object with no proposal near it
  cannot be detected later. It was measured at IoU 0.5 and 0.7.

**2. CNN features.**

* **CNN (convolutional neural network):** a network that learns small image filters and
  stacks them to recognise patterns.
* **Warping:** each proposal, plus a 16-pixel margin of surroundings (**context**), is
  stretched to 64×64. Because the stretch ignores proportions (**anisotropic**), a long
  thin box and a square one look alike to the network.
* **Embedding** (or **features**): the 256 numbers the CNN produces to describe a crop.
* **Softmax:** turns the CNN's outputs into probabilities across background, root and
  residue. "CNN softmax" means these probabilities are the scores.

**3. Classification with SVMs.**

* **Linear SVM (support vector machine):** a classifier that draws a flat boundary between
  two groups with as wide a gap as possible. There is one per class ("this class or not"),
  trained on the embeddings.
* **Hard negative mining:** there is far more background than object. After a first fit,
  the SVM is trained again on the background crops it scored too close to "object".

**4. Box regression.**

* **Ridge regression:** linear regression with a penalty that keeps the coefficients small.
* **Bounding-box regression:** one ridge model per class that nudges a proposal towards the
  true box. It predicts four **deltas**: the shift of the centre (`dx`, `dy`, as fractions
  of the box's width and height) and the change in width and height (`dw`, `dh`, as
  logarithms of ratios).

**NMS (non-maximum suppression).** Several proposals usually fire on one object. NMS keeps
the highest-scoring box and drops others of the same class that overlap it with IoU above
0.3, then repeats.

**Ablation.** Switching parts on and off to see what each contributes. The three rows
"CNN softmax", "SVM" and "SVM + box regression" are the ablation.

**Which proposals count as examples.** Each stage is trained with its own rule.

| Stage | Positive example | Negative example | The rest |
|---|---|---|---|
| CNN | IoU ≥ 0.5 with a true box, plus the true boxes | IoU < 0.3 | ignored |
| SVM | the true boxes only | IoU < 0.3 | ignored |
| Box regression | IoU ≥ 0.6 | none | ignored |

## Faster R-CNN

A later design in the same family, taken here from `torchvision`. It is one network,
trained all at once.

* **Backbone:** the part that turns the whole image into feature maps, once. Here it is
  **ResNet-18**, an 18-layer network whose "residual" shortcuts make training easier.
* **FPN (feature pyramid network):** combines feature maps at several resolutions, to help
  with small and large objects.
* **RPN (region proposal network):** a small network that replaces selective search.
* **Anchors:** preset boxes of several sizes and shapes at every position, which the RPN
  scores and adjusts.
* **RoI (region of interest) head:** classifies each proposal and refines its box, using
  features cut from the shared maps.
* **Pretrained weights:** values learned earlier on a large image collection. **None were
  used**, so the network started from random values.
* **Parameters:** the numbers a network learns. Faster R-CNN here has 28.3 million and the
  classic CNN about 1.1 million.

## Training terms

| Term | Meaning |
|---|---|
| training / validation / test set | images used to fit the model / to watch progress / to score it at the end. Here 120 / 20 / 40 scenes; classic R-CNN uses no validation set |
| epoch | one pass over the training data |
| batch size | how many examples are used for each update |
| learning rate (`lr`) | how large each update is |
| AdamW | the optimiser: the rule that applies the updates |
| OneCycle | a schedule that raises the learning rate, then lowers it |
| loss | the error that training tries to reduce. Faster R-CNN's is a sum of four parts (RPN and RoI, each for class and box), so it is not comparable with the classic CNN's |
| augmentation | showing altered copies of training images; here random flips, in Faster R-CNN only |
| group normalisation | a step inside the network that keeps values in a stable range, and works with small batches |
| seed | the starting point of the random number generator; a fixed seed repeats the same choices |
| overfitting | doing well on training images but worse on new ones |
| inference | using a trained model to make detections |

## The data

All images are synthetic. A **scene** is one generated 320×320 image.

| `scene_config` key | Meaning |
|---|---|
| `n_roots`, `n_residue` | how many of each are drawn, per scene; the upper number is excluded, so `[2, 5]` means 2 to 4 |
| `n_stones`, `n_cracks` | **distractors**: drawn, never labelled; same range rule |
| `root_width`, `root_length`, and the same for residue | size ranges in pixels |
| `burial` | how strongly a root shows through the soil: 1.0 is fully exposed, lower is more buried (residue uses a fixed 0.75 to 1.0) |
| `min_contrast` | how much a pixel must change the soil to count as visible |
| `min_visible_px` | how many visible pixels an object needs to be labelled |
| `min_box` | boxes narrower or shorter than this are not labelled |

## Field-by-field: report.json

### `results/demo/report.json` (classic R-CNN)

| Field | Meaning |
|---|---|
| `proposals.mean_per_image` | average number of proposals per test image (287) |
| `proposals.recall@0.5`, `recall@0.7` | proposal recall at those IoU thresholds |
| `rcnn_config.cnn_pos_iou`, `cnn_neg_iou`, `svm_neg_iou`, `reg_pos_iou` | the IoU rules in the table above |
| `crops_per_image` | cap on training crops taken from one image |
| `svm_C` | SVM setting: smaller means a smoother, more constrained boundary |
| `ridge_alpha` | strength of the ridge penalty |
| `hard_negative_rounds` | how many times the SVMs are retrained on hard negatives |
| `score_thresh` | detections scoring below this are dropped; `-Infinity` keeps all |
| `nms_iou` | the NMS overlap limit |
| `max_detections` | most detections kept per class per image |
| `bbox_regression_diagnostic.n` | proposals the check was run on (IoU ≥ 0.6) |
| `mean_iou_before`, `mean_iou_after` | their average IoU with the true box, without and with box regression |
| `share_improved` | share whose IoU went up |
| `results.*.per_class.*.ap`, `n_gt`, `n_pred` | AP, true objects, detections scored |
| `timings_s` | seconds per step |

`n_pred` is 2000 in every classic row because each of 40 images reached the cap of 50.

`proposals_s` is 0.1 because the saved run reused cached proposals. Computing them took
about 190 s, which `total_s` therefore does not include.

### `results/faster/report.json` (Faster R-CNN)

| Field | Meaning |
|---|---|
| `mAP`, `mAP75` | mAP at IoU 0.5 and 0.75 on the test set |
| `n_parameters` | size of the network |
| `history[].loss` | average training loss in that epoch |
| `history[].val_mAP` | mAP at IoU 0.5 on the 20 validation scenes, every fifth epoch |
| `history[].seconds` | training time of that epoch, without the validation check |

## The figures

| Figure | How to read it |
|---|---|
| `results/demo/figures/dataset.png` | sample scenes with their true boxes |
| `results/demo/figures/detections.png`, `results/faster/detections.png` | dashed white boxes are the truth; solid coloured boxes are the four highest-scoring detections per image, labelled with class and score. A dashed box without a match may have a lower-ranked detection that is not drawn |
| `results/demo/figures/pr_curves.png` | precision against recall for each class and variant at IoU 0.5; higher and further right is better. Solid lines are `root`, dashed are `residue` |
| `results/demo/figures/ablation.png` | mAP at IoU 0.5 for each variant. The grey bar is proposal recall, a ceiling and not an mAP |

## What to be careful about

* **Small differences are noise.** This is one run with one seed. With 55 residue
  fragments, one more or one fewer found moves recall by almost two points. 0.667 and
  0.668 are a tie.
* **The two detectors are not a controlled comparison.** Faster R-CNN has a larger network,
  trains longer and uses flips. It also keeps up to 100 detections per image, while classic
  R-CNN keeps up to 50 per class.
* **Synthetic data only.** None of these numbers says how well either model would find real
  corn roots.
