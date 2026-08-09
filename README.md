# leakaudit

**Is your test set actually unseen? Measure it.**

If an image in your test set is a near-duplicate of one in your training set, your model
isn't recognising it - it's remembering it. Your reported accuracy is part measurement,
part memorisation, and nothing in your pipeline tells you the ratio.

`leakaudit` finds train/test contamination in image datasets, **calibrates its own
thresholds against a measured false-positive budget**, and re-scores your model with the
contaminated samples removed so you can see what the contamination was worth in accuracy
points.

![Threshold calibration](screenshots/02_threshold_calibration.png)

## Status: honest accounting

This tool exists to argue that people overstate their results, so here is exactly what is
and isn't finished.

| Component | State |
|---|---|
| Two-stage detection (perceptual hash + embeddings) | working, tested |
| Threshold calibration from a false-positive budget | working, tested |
| Threshold sweeps / instant re-thresholding | working, tested |
| Accuracy-inflation measurement + bootstrap CIs | working, tested |
| Human verification workflow + precision CIs | working |
| HTML report, browser UI | working |
| **Verified contamination rate for any dataset** | **none yet** |
| Group / video-level analysis | **not implemented** |

70 tests, lint clean. **No contamination figure is published here**, because none has been
through human verification yet. See "What CIFAR-10 taught me" below - that restraint is
the point, not modesty.

## The problem in one picture

A student gets a practice sheet, then an exam, and scores 94%. Later you find that 15% of
the exam questions were copied verbatim from the practice sheet. Throw those out, re-grade
the rest, and the student scores 89.7%.

94.2% was never the student's ability. 89.7% is.

Train set = practice sheet. Test set = exam. That gap is what this tool measures.

It happens constantly and mostly invisibly:

- **Video frames** - consecutive frames are nearly identical; a random split puts frame
  100 in train and frame 101 in test.
- **Web-scraped datasets** - the same product photo appears on five listings.
- **Augmentation before splitting** - the original lands in train, the rotated copy in test.
- **Capture rigs** - several shots of one physical object, split at random.

## Install

```bash
pip install leakaudit          # core
pip install "leakaudit[app]"   # + browser UI
```

## Use

```bash
leakaudit audit --train data/train --test data/test --report audit.html
leakaudit app-ui               # browser UI: point it at any folders and run
```

```python
from leakaudit import load_split_pair, audit, measure_inflation

train, test = load_split_pair("data/train", "data/test")
result = audit(test, train)

print(result.recommend_thresholds(budget=0.01))   # calibrate, don't guess
print(result.calibrated_rate(budget=0.01))        # per-stage and combined

report = measure_inflation(result, predictions, labels)
print(report)
```

```
  reported score:      94.20%  [93.75, 94.66]
  corrected score:     89.70%  [89.05, 90.31]
  delta:               -4.50 pts  [-5.12, -3.91]

  score on contaminated subset: 99.10%
```

`measure_inflation` takes **predictions**, not a model, so it works with any framework -
and the delta can't be blamed on our training recipe. The interval is a **paired
bootstrap**: the clean set is a subset of the full set, so the two scores are dependent
and are resampled together.

## How it works

**Stage 1 - perceptual hashing.** Catches exact copies, re-encodings, crops, mild colour
edits. Fast, runs first as a prefilter. Will *not* catch the same object from a new angle.

**Stage 2 - embedding retrieval.** A pretrained backbone maps the same physical instance
close together even when pixels differ. Cosine similarity over a faiss index (or a chunked
torch matmul without faiss).

**Calibration.** Each test image is compared against every reference image, so with
50,000 references a per-pair false-match probability of just 1e-5 puts ~39% of the test set
at risk of a spurious hit. `leakaudit` measures the score distribution between unrelated
pairs on *your* data, then picks the loosest threshold whose **upper confidence bound** on
that probability keeps the predicted false-positive rate inside your budget. If no
threshold qualifies, it says so and refuses the stage.

Backbone choice matters more than any threshold. ImageNet-supervised features are trained
to *collapse* instances into categories - the opposite of what we want. On visually
homogeneous data this gets bad enough that unrelated images score *higher* similarity than
genuine duplicates (`test_flat_images_collapse_in_imagenet_feature_space` pins it).
`resnet50` is the default because its weights are versioned; `dinov2` judges instance
identity far better - set `leakaudit.embeddings.DINOV2_REF` to a commit SHA before
publishing anything computed with it.

## What CIFAR-10 taught me

The first full run reported **3.87% contamination** against a published hand-verified
figure of ~3.2%. A 1.21x match. It looked like a pass.

It wasn't. **292 of the 387 flagged images came from the hash stage alone**, and the pair
grid showed those were nonsense - a plane matched to a bird, a car to a sheep. The
agreement with the literature was a coincidence: real signal buried in false positives that
happened to sum to roughly the right number.

Calibration explains why. At the old default of `hamming <= 8`, the predicted
false-positive rate on CIFAR-10 is **6.27%** - almost exactly the junk that was observed.
At calibrated thresholds the rate drops to 0.05%, which is now too *strict*: a
false-positive budget bounds precision and says nothing about recall.

So the honest position is that the true rate is bracketed, not known, and the validation
verdict is **withheld**. The script now requires the two stages to corroborate each other
rather than accepting a matching aggregate.

Three things came out of this, and all of them are in the code:

1. Thresholds are calibrated per dataset, never assumed.
2. The verdict checks stage agreement, not just the total.
3. Nothing is published without human verification.

## The hard part, stated plainly

Separating **"same object photographed twice"** (real leakage) from **"two different
objects that look alike"** (a homogeneous dataset) is genuinely hard, and an
over-aggressive detector produces impressive numbers that are wrong.

Four defences, all built in:

1. **No threshold without its curve** - sensitivity is published, not hidden.
2. **Calibration from a stated false-positive budget**, with upper confidence bounds
   rather than point estimates.
3. **Human verification as a real workflow.** `write_verification_sheet()` emits a
   self-contained HTML page sampling flagged pairs, asking for one of three verdicts:
   `same` (real leakage), `similar` (false positive), `unsure` (excluded, and counted).
   `verification_precision()` turns the labels into precision with a Wilson interval,
   broken down by similarity bucket; `apply_precision_correction()` scales the raw rate
   by it.
4. **Ground-truth validation** - with instance/video IDs, `result.group_id_scores()`
   scores the detector against known identity instead of trusting it.

![Verification sheet](screenshots/05_verification_sheet.png)

## Validation

```bash
python experiments/validate_cifar.py --dataset cifar10
```

CIFAR-10 and CIFAR-100 were hand-audited by Barz & Denzler
([arXiv:1902.00423](https://arxiv.org/abs/1902.00423)), who released the de-duplicated
ciFAIR splits.

`tests/` also builds datasets with injected, known contamination and measures recall,
false-positive rate, and retrieval ranking against that ground truth. Tests marked `slow`
load a pretrained backbone; `pytest -m "not slow"` skips them.

## Limitations

- **Calibration bounds false positives only - it says nothing about recall.** A threshold
  strict enough to keep spurious matches near zero will also miss genuine duplicates.
- **Instance vs. category similarity** is the core failure mode. On homogeneous datasets
  the feature space collapses and no threshold separates anything; the tool reports that
  rather than inventing a number.
- **`top_k` truncation can understate contamination.** `result.top_k_saturation()` reports
  how many images filled their slots; when non-zero the rate is a **lower bound**.
- **No group/video-level analysis yet.** Frames are treated as independent images. For
  video, subject, or capture-rig data the correct unit is the clip or the physical object,
  not the frame. Do not use this for video-dataset claims as it stands.
- **Backbone bias**: features inherit their pretraining. A natural-image backbone is a poor
  judge of similarity for X-rays or microscopy.
- **Detects image duplication only** - not label, temporal, or metadata leakage.
- **fp16 autocast is off by default.** Some GPUs return non-finite activations from fp16
  convolution paths for particular batch shapes (observed on a GTX 1650: a batch of 20 gave
  all-NaN features, a batch of 10 was fine). NaN features score as zero similarity, which
  would surface as "no contamination found". Batches are checked for finiteness regardless.

## Prior art

- [`imagededup`](https://github.com/idealo/imagededup),
  [`fastdup`](https://github.com/visual-layer/fastdup) - find duplicates within a
  collection. They do not reason about splits.
- [`cleanlab`](https://github.com/cleanlab/cleanlab) - finds label errors, a different
  problem.
- Barz & Denzler (2020) - hand-audited CIFAR specifically and released fixed splits.

**What `leakaudit` adds:** it is *split-aware* (test-vs-train, not within-set),
*self-calibrating* (thresholds derived from a measured false-positive budget rather than
assumed), and *metric-corrected* (it reports the accuracy delta with a confidence interval,
not just a duplicate count).

## Licence

MIT - see [LICENSE](LICENSE).
