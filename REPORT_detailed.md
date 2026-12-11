# Reproducing LipFD, a lip-sync deepfake detector, with an AI agent

Intelligent Systems, Homework 2 · Thangarupan Suseendran Saravanan · VILNIUS TECH · group DISfmu-26 · December 2026

## Summary

The paper's headline result can be reproduced, but it does not mean what the paper's title suggests. With the authors' released model I obtained almost exactly their accuracy. However, when I gave the model the wrong audio, its decisions hardly changed. The released detector judges mainly by how the video frames look, not by whether the lips match the sound.

| Question | Answer |
|---|---|
| Does the main result reproduce? | Yes: accuracy 95.30 % against 95.27 % in the paper |
| Does the detector use the audio? | Barely: with another video's audio, accuracy is still 93.39 % |
| Is it robust? | To pixelation yes; strong blur and strong noise break it |
| Is the published code correct? | No: it has bugs in the metrics, the input preparation and the training |
| What was not reproduced? | Everything that needs retraining, two extra datasets, and the video-call tests |

## Background

A **lip-sync deepfake** is a video in which the mouth of a real person has been regenerated so that they appear to say something they never said. The rest of the face and the video stay real, which makes this kind of fake harder to spot than a full face swap.

The idea behind LipFD is that generated lip movements do not follow the audio as naturally as real ones. A detector that looks at sound and picture together should notice the mismatch.

My Master's thesis is *Investigation of Audio-Visual Consistency Assessment Methods for Digital Humans*. A digital human is only convincing if its face and voice agree. A detector built on audio-visual mismatch is therefore a candidate method for measuring that agreement, which is why I chose this paper and why my additional experiment tests how much the audio really matters.

## The article

Liu, She, Liu, Li, Yao, Liang and Wang. *Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes.* NeurIPS 2024. arXiv:2401.15668. Code: github.com/AaronComo/LipFD.

The authors also built a dataset, AVLips, with fakes made by four lip-sync generators (MakeItTalk, Wav2Lip, TalkLip and SadTalker).

## How the method works

Each sample the model sees is a single picture, 2500 × 1000 pixels:

- **Top half:** a mel spectrogram, which is a picture of the sound, covering the same short moment as the frames.
- **Bottom half:** 5 consecutive video frames side by side, about 0.2 seconds of video.

The model then works in four steps:

1. A **global encoder** (CLIP ViT-L/14, kept frozen) looks at the whole picture and produces a summary of it. This is the only part that sees the audio.
2. Each frame is cropped at three sizes: the whole head, the face (0.65 of the size) and the lips (0.45).
3. A **ResNet-50** encodes each crop together with the global summary.
4. A small layer decides how much weight each crop size gets, and the model outputs one number: the probability that the sample is fake.

A sample counts as fake when this probability is 0.5 or higher.

## How to read the numbers

| Measure | Meaning |
|---|---|
| Accuracy | Share of all samples classified correctly. Guessing gives about 50 % |
| False positive rate (FPR) | Share of real samples wrongly called fake |
| False negative rate (FNR) | Share of fake samples that were missed |
| AUC | How well the model ranks fakes above real samples, independent of any threshold. 50 % is guessing, 100 % is perfect |
| AP (average precision) | Another ranking score. Its value depends strongly on whether it is computed from probabilities or from yes/no decisions |
| 95 % interval | The range the accuracy would likely fall in with a different sample of videos |

## The AI agent

### Which agent

I used **Claude Code** in the Claude desktop app, with the models Claude Haiku 5.5 (first setup) and Claude Sonnet 5.5 (everything after). It started helper agents to read the paper and to review the work plan. I had first prepared a written task brief in Claude chat.

### The task I gave it

Reproduce LipFD as far as my computing budget allows; fix bugs one at a time and record each one; run one experiment that is not in the paper; write the report; never invent a number.

### What the agent accomplished

- Downloaded the authors' code and read it, and read the paper to collect the reference numbers.
- Fixed two bugs in the evaluation code and verified the fix on an example worked out by hand.
- Wrote scripts to prepare the cloud machine, run the tests and compute the results.
- Checked that its input preparation produces exactly the same data as the authors' code.
- Ran 15 test conditions on a cloud GPU and saved one score for every sample.
- Shut the cloud machine down automatically when the runs ended.
- Produced the tables, figures and this report.

### Where I had to step in

| Moment | What I did |
|---|---|
| Setup | Installed the software for browser control and connected the agent to my browser |
| Access | Approved Google Drive access myself |
| Method | Suggested the Colab command-line tool instead of browser clicking, to use fewer tokens |
| Control | Stopped a run that showed no progress and asked for a clear plan, then approved the plan |
| Safety | Asked the agent to guarantee that the cloud machine would be shut down |

### Problems met on the way

| Problem | Solution |
|---|---|
| The agent clicked the wrong notebook in the browser | Went back and opened the right one. Nothing was changed |
| The command-line tool could not connect (missing certificates on my Mac) | Pointed it to the standard certificate bundle |
| The dataset archive had an extra folder level, so no images were found | Corrected the extraction path |
| The first run printed nothing and looked frozen | The new script prints progress and time left |
| Drive approval needed a key press in a terminal and failed several times | Succeeded after restarting the step |

## Software and hardware

| Item | Value |
|---|---|
| Cloud machine | Google Colab Pro |
| GPU | NVIDIA Tesla T4, 15 GB, driver 580.82.07 |
| Python | 3.13.18 |
| PyTorch and torchvision | 2.14.1 (CUDA 13.0) and 0.29.1 |
| scikit-learn, OpenCV, NumPy | 1.6.1, 4.14.0, 2.4.6 |
| Local computer | MacBook Air (Apple silicon), for code and analysis only |
| Authors' code | commit 3ed140a |
| Model weights | the authors' released checkpoint, 1.81 GB |

The authors' list of library versions (PyTorch 2.1, NumPy 1.25) no longer works on Colab, so the newer versions above were used.

## Data

I used the validation set released by the authors: **3406 samples, 1719 real and 1687 fake, taken from 838 videos.** The full AVLips dataset (about 60 GB) was not downloaded because no training was done.

## What was reproduced

| Result in the paper | Status | Reason |
|---|---|---|
| LipFD accuracy on AVLips (Table 1) | Reproduced | Model and data are public |
| Robustness tests (Table 5, Figures 5 and 10) | Partly | 3 of 7 distortion types, 3 of 5 strengths each |
| LipFD on FF++ and DFDC (Table 1) | Not reproduced | The authors built their own test samples from these datasets |
| Results per fake generator (Table 2) | Not reproduced | File names in the released set do not say which generator was used |
| Ablation study (Table 3) | Not reproduced | Requires retraining, and the training code does not run as published |
| Backbone comparison (Table 4) | Not reproduced | Requires retraining |
| Video-call and streaming tests (Table 6) | Not reproduced | Requires a modified Android phone and network control |
| Comparison with other detectors | Not reproduced | Outside the scope of this work |

## Experiment 1: the main result

**Procedure.** The released model scored all 3406 samples without any training. All measures were computed from the saved scores.

| Measure | Paper | My result |
|---|---|---|
| Accuracy | 95.27 % | **95.30 %** (95 % interval 94.2 to 96.3) |
| AP from yes/no decisions | 93.08 % | **93.11 %** |
| False positive rate | 0.04 | 0.046 |
| False negative rate | 0.04 | 0.048 |
| AP from probabilities | not given | 98.44 % |
| AUC from probabilities | not given | 98.78 % |

![Paper and reproduced results](figures/paper_vs_reproduced.png)

![Distribution of the predicted probabilities](figures/score_histogram.png)

**Comparison.** The difference is 0.03 points, which is negligible. Small differences of this size can come from newer library versions.

**Two cautions.**

- The paper says its evaluation used more than 20,000 samples. The released set has 3406, so it is probably not the identical test set, even though the numbers agree.
- The paper computes AP after turning probabilities into yes/no decisions. Computed the usual way it is 98.44 %, not 93.11 %. The paper's AP values should not be compared with AP values from other studies.

## Experiment 2: fixing the cropping bug

**The bug.** The five frames sit side by side, each 500 pixels wide. The code should cut at positions 0, 500, 1000, 1500 and 2000, but it cuts at 0, 1, 2, 3 and 4:

```
released:  img[:, 500:, i:i + 500]
intended:  img[:, 500:, i * 500:(i + 1) * 500]
```

So the detailed branch of the model sees almost the same first frame five times.

| Version | Accuracy | 95 % interval | AUC |
|---|---|---|---|
| As released | 95.30 % | 94.2 to 96.3 | 98.78 % |
| All five frames used | 95.83 % | 94.8 to 96.8 | 98.91 % |

**Interpretation.** Using all frames helps slightly, but the intervals overlap, so the gain is not clearly significant. A model that works almost as well from one frame as from five does not appear to depend much on how the lips move over time.

## Experiment 3: robustness to image distortion

**Procedure.** The video frames (not the spectrogram) were distorted, at strengths taken from the paper. To save computing time a fixed random set of 1000 samples was used (500 real, 500 fake). Without distortion this set gives 95.00 % accuracy and 98.18 % AUC.

| Distortion | Strength | Accuracy | AUC | Real called fake | Fakes missed |
|---|---|---|---|---|---|
| Gaussian blur, kernel size | 7 | 92.4 % | 98.2 % | 14.6 % | 0.6 % |
| Gaussian blur, kernel size | 13 | 79.0 % | 97.5 % | 42.0 % | 0.0 % |
| Gaussian blur, kernel size | 21 | 61.9 % | 93.3 % | 76.0 % | 0.2 % |
| Gaussian noise, variance | 0.001 | 91.8 % | 98.2 % | 4.4 % | 12.0 % |
| Gaussian noise, variance | 0.005 | 74.6 % | 94.3 % | 0.8 % | 50.0 % |
| Gaussian noise, variance | 0.05 | 51.9 % | 65.4 % | 6.2 % | 90.0 % |
| Pixelation, level | 2 | 95.0 % | 98.3 % | 7.0 % | 3.0 % |
| Pixelation, level | 4 | 94.9 % | 98.4 % | 8.6 % | 1.6 % |
| Pixelation, level | 6 | 92.6 % | 98.1 % | 4.6 % | 10.2 % |

![Accuracy and AUC under distortion](figures/robustness.png)

**Interpretation.**

- **Blur makes real videos look fake.** With strong blur, three of four real samples are rejected. AUC stays high, so the ranking is still good and a different threshold would recover much of the accuracy.
- **Noise hides the fakes.** With strong noise, nine of ten fakes pass as real.
- **Pixelation has little effect.**

**Comparison.** The paper reports only a moderate decline for these distortions, shown as figures of average AUC. My accuracy drops are much larger for strong blur and noise. The two are not directly comparable: the authors distort the original videos before preparing the samples, while I distorted the prepared samples.

## Additional experiment: does the detector listen to the audio?

This experiment is not in the paper.

**Question.** If the video stays exactly the same and only the audio changes, does the detector react? A detector of audio-visual mismatch should react strongly.

**Procedure.** All 3406 samples, changing only the spectrogram:

1. **Wrong audio:** replaced by the spectrogram of a random different video.
2. **No audio:** replaced by a black area.
3. **Shifted audio:** moved sideways by half its width, about 0.1 seconds out of sync.

| Condition | Accuracy | Real called fake | Fake called fake | Decisions changed, real | Decisions changed, fake |
|---|---|---|---|---|---|
| Correct audio | 95.30 % | 4.6 % | 95.2 % | – | – |
| Wrong audio | 93.39 % | 5.6 % | 92.4 % | 1.4 % | 4.0 % |
| No audio | 94.48 % | 8.4 % | 97.4 % | 3.8 % | 2.2 % |
| Shifted audio | 95.36 % | 4.6 % | 95.3 % | 0.1 % | 0.4 % |

![Share of samples called fake under each audio condition](figures/audio_experiment.png)

**Result.** A real video with completely wrong audio is still accepted as real in 94.4 % of cases. Shifting the audio changes almost nothing. With no audio at all, accuracy is still 94.5 %.

**Interpretation.** The model mainly recognises visual traces that lip-sync generators leave in the frames. It makes very little use of whether sound and lips agree. The paper's own ablation points the same way: removing the global encoder, the only part that sees the audio, reduced accuracy by only 0.2 points (95.27 % to 95.07 %).

**What it means for my thesis.** A good detection score is not proof that a method measures audio-visual consistency. Any method proposed for that purpose should first pass this simple test: give it the wrong audio and check that its score changes.

**Limits of this experiment.** Each sample contains only 0.2 seconds of audio, which leaves little to compare. The shift was applied to the spectrogram picture, not to the sound file. The conclusion applies to the released model on this dataset.

## Problems found in the authors' code

| Where | Problem | How it was checked |
|---|---|---|
| validate.py | False positive and false negative rates are swapped | Tested on an example worked out by hand |
| validate.py | AP is computed from yes/no decisions | Measured: 93.11 % against 98.44 % |
| data/datasets.py | Frames are cropped 1 pixel apart instead of 500 | Measured in Experiment 2 |
| data/datasets.py | A normalised input is computed and then never used. Applying it drops accuracy to 51.10 %, so the model was trained without it | Measured on 1000 samples |
| options/base_options.py | Training stops at start because options are missing | Read in the code |
| trainer/trainer.py | The trainer is not initialised correctly, so it crashes | Read in the code |
| trainer/trainer.py | All weights are frozen, so nothing can be learned | Read in the code |
| trainer/trainer.py | An unsuitable loss function is used for a single output | Read in the code |
| preprocess.py | Frame numbers above 255 overflow | Read in the code |
| utils.py | File names containing extra dots are mishandled | Read in the code |

The paper also contradicts itself in places: the main text names CLIP ViT-L/14 as the global encoder while an appendix mentions a ResNet with a Vision Transformer, and the number of distortion types is given as both six and seven.

## Conclusions

1. The headline accuracy of LipFD reproduces almost exactly with the released model.
2. The released model barely uses the audio, so the result does not show that it detects audio-visual mismatch.
3. It is fragile under blur and noise, which are common in real video.
4. The published code cannot retrain the model without several fixes.

**Limitations of this work.** No retraining was done. Only one dataset was used, and it is probably not the paper's exact test set. Robustness was tested on 1000 samples and three distortion types.

**Future work.** Repair the training code and retrain on a subset to test whether a model can be forced to use the audio; test longer audio windows; compare with a dedicated synchronisation model.

## Computing cost

| Test | Samples | Time on the T4 |
|---|---|---|
| Main result | 3406 | 9.5 min |
| Cropping fix | 3406 | 9.6 min |
| Wrong, no and shifted audio | 3406 each | 12.9, 9.9 and 9.8 min |
| Blur, three strengths | 1000 each | 2.9, 3.0 and 3.0 min |
| Noise, three strengths | 1000 each | 4.0, 4.0 and 3.9 min |
| Pixelation, three strengths | 1000 each | 2.7, 2.8 and 2.8 min |
| Normalisation check | 1000 | 3.3 min |

All work, including failed attempts, used about 2.6 Colab compute units.

## References

- Liu et al. Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes. NeurIPS 2024. arxiv.org/abs/2401.15668
- Authors' code, data and model: github.com/AaronComo/LipFD
