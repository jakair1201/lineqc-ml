# Line QC: Detecting Stuck-Together Ice Cream Bars with Machine Learning
**James Irwin · CS 4320 Final Project · GitHub: https://github.com/jakair1201/lineqc-ml**

## Problem and motivation
I'm a line lead at an ice cream sandwich plant. At the wrapper exit, bars leave at about 95 per minute, and sometimes the wrapper fails to cut between two bars, so two leave stuck in one wrap. Nobody records how often this happens. A rule-based OpenCV counter I built first counts bars accurately, but it only sees outlines. A stuck pair and two loose bars touching end to end look the same to it. Telling them apart is a supervised classification problem.

## System / design overview
1. **Counter (OpenCV):** segments product from the belt, tracks each object, measures it at a count line against a learned "normal" bar, and saves a crop.
2. **Labeling:** a single-page browser tool showed all 354 crops from a 4.9-minute clip in shuffled order. I labeled each one: single, two separate, 3+ separate, stuck together, damaged, or not a bar.
3. **Models:** logistic regression, random forest, gradient boosting and SVM, trained on three feature sets: the counter's geometry measurements, colour histogram + HOG, and frozen EfficientNet-B0 ImageNet embeddings (transfer learning). Baselines were the original rules and a most-frequent dummy.
4. **Validation:** grouped 5-fold cross-validation over contiguous blocks of video time. Neighbouring frames are near-duplicates, so a random split would leak.

## How AI coding tools were used
Claude wrote most of the code from my descriptions: the counter, the labeling page, the training/evaluation pipeline, the figures and 12 unit tests. I set the problem and scope, recorded the footage, did all the labeling, and checked outputs against the video. Details are in the AI Use Summary.

## Results and evaluation
| | Rules | Best model (gradient boosting, geometry) |
|---|---|---|
| Accuracy (354 objects) | 0.927 | **0.958** |
| Macro-F1 (single / two separate / stuck) | 0.636 | **0.882** |
| Stuck-together recall / precision | 0 / – | **0.70 / 0.70** |
| Bar count vs. 460 hand-labeled | 462 (+0.4%) | 456 (−0.9%) |

The model found 7 of 10 stuck pairs, where the rules found none. Its 3 false alarms were all rare odd objects, never a normal bar or a loose pair. Per-class F1 was 0.99 single, 0.96 two separate, 0.70 stuck. The CNN features were precise (4 of 4) but missed more; with this little data, outline ratios generalized better. Counting was already accurate with the rules.

## Limitations and lessons learned
- One clip, one labeler, and only 10 stuck examples (9 of them in the first 90 seconds), so the recall figure has a wide margin of error. Damaged, flipped and missing-top bars were too rare to learn.
- Same product, lighting and camera throughout. A new station needs new labels.
- **Lessons:** build the non-ML baseline first, since it solved counting and showed where ML was needed. Split by time, not by frame. Accuracy hides rare classes, so report recall on the class you care about.
