# AI Usage Summary: Line QC
**James Irwin · CS 4320 Final Project · GitHub: https://github.com/jakair1201/lineqc-ml**

## AI tools used
- **Claude (Anthropic)**, in chat and in agent mode with access to my project folder. I used it for: the OpenCV counter (`lineqc/`), the browser labeling tool, the ML training/evaluation pipeline (`ml/`), the unit tests, the figures, and a first draft of the README and these documents.
- **Claude in Chrome**, to pull the course project requirements and materials from Canvas.

## Representative prompts / interactions
1. *Building the counter:* I described the line (bars at ~90/min, a blue belt at the wrapper exit, a silver take-off belt) and gave it three iPad clips. I asked for something that counts each bar once and flags odd ones. The result tracks objects across frames and counts them at a line. I checked the counts by eye using slit-scan images.
2. *Scoping the final project:* "I don't want to include any of the Raspberry Pi stuff, I just want to use the code we made and the test video we used as the basis for a final project." Claude pointed out that the existing code was rule-based OpenCV, not ML, and proposed using the counter's crops as a labeled dataset.
3. *Labeling:* My Mac kept disconnecting, so Claude built a one-file browser labeler (keys 1–6, shuffled order, copy-out CSV). I labeled all 354 crops in about 15 minutes and pasted the CSV back.
4. *Evaluation design:* I asked for a fair comparison against the rule baseline. Claude set up time-blocked cross-validation so near-duplicate frames couldn't leak between train and test.

## AI-generated work that was modified, corrected, or rejected
- **Rejected (scope):** the AI-written design doc included Raspberry Pi camera units, battery housings, a database and a dashboard. I cut all of that from this project and kept the camera hardware as a personal project.
- **Corrected (metric):** the first results reported plain macro-F1 across all six classes. Three classes had only 1–4 examples, which made every model look bad and hid the real result. We changed the headline metric to F1 over the three classes with real support, plus stuck-together recall/precision.
- **Corrected (code):** an AI-written unit test tried to set a read-only property on the counter's `Normal` class and failed. It was rewritten to set the learned reference directly.
- **Corrected (tooling):** the first transfer-learning attempt couldn't download torchvision's pretrained weights in the AI's environment. It switched to the EfficientNet-B0 ImageNet weights from the `efficientnet_pytorch` release.
- **Corrected (setup):** the AI's requirements file failed on my Mac. pip installed OpenCV 5.1, where the HOG feature function no longer exists in the standard package, and the training script crashed. The AI had been testing with the "contrib" build of OpenCV 5.0. We pinned `opencv-contrib-python>=5.0,<5.1`, and my rerun then matched the reported results exactly.
- **Kept human:** every label is mine. The AI's rule-based flags were never used as ground truth, since the whole point was that the rules couldn't see a stuck pair.
