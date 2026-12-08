# Line QC: catching stuck-together ice cream bars with ML

Counting and classifying wrapped ice cream sandwiches on a real production line, from video.
A hand-tuned OpenCV pipeline counts every bar that crosses a line on the belt. A machine-learning
classifier then handles the job the rules can't do: telling **two bars stuck together in one uncut
wrap** apart from **two separate bars that happen to be touching**.

CS 4320 Machine Learning (USU, Fall 2026) final project, vibe-coding track.

![Stuck-together examples](results/stuck_examples.jpg)

## Problem

At the wrapper exit, packages tumble onto a blue belt about 95 a minute. A known fault is the wrapper
failing to cut between two bars, so two bars leave still joined. Nobody records how often this happens.
The OpenCV counter ([`lineqc/`](lineqc/)) only sees each object's outline. A stuck pair and two loose
bars touching end to end have the same outline, so the rules flag both as `pair_review` and can't
separate them. That makes it a natural supervised classification problem.

## Data

- One 4.9-minute iPad clip of the wrapper exit (`IMG_0011_2.MOV`, 1920×1080, 30 fps, not included).
- The counter found **354 objects (462 bars)**. A crop of each object is in `data/IMG_0011_2/crops/`.
- Every crop was hand-labeled with a browser labeling tool built for this project (`data/IMG_0011_2/labels.csv`):

| single | sep2 (two separate) | stuck | sep3 (3+ separate) | damaged | not a bar |
|---|---|---|---|---|---|
| 247 | 89 | 10 | 4 | 3 | 1 |

## Method

| Step | What |
|---|---|
| Baseline | The existing OpenCV rule flags, mapped onto the same classes, plus a most-frequent dummy |
| Features | **Geometry**: length/area/width ratio to a normal bar, solidity, angle, aspect, estimated bars (already measured by the counter). **Colour + HOG**: HSV histogram + HOG edges of the crop. **CNN**: 1280-d embedding from an ImageNet-pretrained EfficientNet-B0, frozen (transfer learning) |
| Models | Logistic regression, random forest, histogram gradient boosting, RBF-SVM, all with balanced class weights |
| Validation | **Grouped 5-fold CV over contiguous blocks of video time.** Neighbouring frames are near-duplicates, so a random split would leak. Every object gets one out-of-fold prediction |

## Results

| Model | Accuracy | Macro-F1 (single/sep2/stuck) | Stuck recall | Stuck precision | Bar count (true 460) |
|---|---|---|---|---|---|
| Rules (OpenCV baseline) | 0.927 | 0.636 | 0.00 | – | 462 (+0.4%) |
| Dummy (most frequent) | 0.698 | 0.274 | 0.00 | – | 354 (−23%) |
| LogReg, geometry | 0.941 | 0.814 | 0.60 | 0.46 | 460 (0.0%) |
| Random forest, geometry | 0.958 | 0.744 | 0.20 | 0.50 | 465 (+1.1%) |
| **HistGradBoost, geometry** | **0.958** | **0.882** | **0.70** | **0.70** | 456 (−0.9%) |
| SVM, geometry + colour + HOG | 0.944 | 0.636 | 0.00 | – | 456 (−0.9%) |
| Random forest, geometry + colour + HOG | 0.944 | 0.633 | 0.00 | – | 459 (−0.2%) |
| LogReg, CNN (EfficientNet-B0) | 0.958 | 0.836 | 0.40 | 1.00 | 461 (+0.2%) |
| LogReg, CNN + geometry | 0.958 | 0.836 | 0.40 | 1.00 | 461 (+0.2%) |

![Model comparison](results/model_comparison.png)

- **Best model: gradient boosting on the geometry features.** It finds 7 of the 10 stuck pairs, where the rules find none.
  Its 3 false "stuck" calls are all rare odd objects (one damaged bar, one 3-bar clump, one trash bag
  at the belt edge). It never called a normal bar or a loose pair "stuck".
- **Per class (best model):** single F1 0.99, two separate 0.96, stuck 0.70. Damaged (3 examples),
  3+ clumps (4) and not-a-bar (1) are too rare to learn from a single clip.
- **Counting** was already solved by the rules (+0.4% vs. the hand-labeled 460 bars). ML keeps it within ±1%.
- **The CNN didn't win.** The frozen ImageNet features plus logistic regression were very precise on stuck
  (4 of 4 right) but missed 6 of 10. Simple outline ratios separated the classes better at this data size.
  Adding geometry to the CNN made no difference, because 7 features are swamped by 1280.
  Colour/HOG features hurt the SVM and random forest the same way.

Full numbers: [`results/metrics.json`](results/metrics.json), [`results/model_comparison.csv`](results/model_comparison.csv),
confusion matrices [`results/confusion_best.png`](results/confusion_best.png) and [`results/confusion_rule.png`](results/confusion_rule.png),
per-object predictions [`results/predictions.csv`](results/predictions.csv).

## Limitations

- **One clip, 10 stuck examples.** The stuck recall of 0.70 has a wide margin of error. 9 of the 10 stuck pairs
  came in the first 90 seconds, which looks like a real burst of wrapper mis-cuts. That makes the time-blocked CV hard
  (most stuck examples sit in one fold), but it's also a realistic test.
- Labels come from one person (me), with no second labeler to measure agreement.
- Same product (churro), lighting and camera angle throughout. Another product, station or camera would need new labels.
- Damaged, missing-top and flipped bars need many more examples, so they're out of scope here.

## Reproduce

```bash
pip install -r requirements.txt
./get_weights.sh                       # EfficientNet-B0 ImageNet weights (21 MB)

# (optional) regenerate events + crops from the video; needs IMG_0011_2.MOV
python3 lineqc/analyze.py IMG_0011_2.MOV --config lineqc/configs/wrapper_exit_allcrops.json --out data

# train + evaluate all models, then draw the figures (about 1 minute on a laptop CPU)
python3 -m ml.train_eval --run data/IMG_0011_2 --labels data/IMG_0011_2/labels.csv \
    --weights weights/efficientnet-b0-355c32eb.pth --out results
python3 ml/figures.py results data/IMG_0011_2

python3 -m pytest -q tests             # 12 unit tests
```

Or open [`lineqc_ml.ipynb`](lineqc_ml.ipynb), which runs the same steps and shows the results.

## Layout

```
lineqc/          OpenCV counter: analyze.py, calibrate.py, review.py, tools/, configs/
labeler/         build_labeler.py: single-page browser labeling tool (keys 1-6)
ml/              dataset.py (loading, rule baseline, time blocks), features.py, train_eval.py, figures.py
data/IMG_0011_2/ events.csv from the counter, crops/, labels.csv
results/         metrics, comparison table, confusion matrices, figures
tests/           pytest unit tests
docs/            one-page project report and AI usage summary
```

## AI use

Built with Claude (Anthropic) as a coding partner: the OpenCV counter, the labeling tool, the ML
pipeline and the tests. I chose the problem, recorded the footage, labeled every crop and checked the results.
See [`docs/ai_usage_summary.md`](docs/ai_usage_summary.md).
