# Homework 2: Reproducing LipFD, a lip-sync deepfake detector, with an AI agent

Thangarupan Suseendran Saravanan · VILNIUS TECH · group DISfmu-26 · Intelligent Systems · December 2026

## Summary

- I reproduced the paper's main result on the authors' released validation set: **accuracy 95.30 %** (paper: 95.27 %) and **AP 93.11 %** (paper: 93.08 %).
- Additional experiment: when I replaced the audio with audio from a different video, accuracy only fell to 93.39 %. **The released detector barely uses the audio.**
- The released code has several bugs, including two in the input preparation.
- I did not retrain the model, so the paper's ablation and backbone tables are not reproduced.

## 1. The paper and its link to my thesis

**Article.** Liu, She, Liu, Li, Yao, Liang, Wang. *Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes.* NeurIPS 2024, arXiv:2401.15668. Code: github.com/AaronComo/LipFD.

**Method.** Each input is one picture: an audio spectrogram on top and 5 consecutive video frames below it. A CLIP ViT-L/14 encoder looks at the whole picture (the only part that sees the audio). A ResNet-50 looks at the frames cropped at three sizes (head, face, lips). A small layer weights the crops, and the output is one "fake" probability.

**Link to my thesis** (*Investigation of Audio-Visual Consistency Assessment Methods for Digital Humans*). LipFD claims to find lip-synced fakes through the mismatch between audio and lip movement. If that is true, it could serve as an audio-visual consistency measure for digital humans. The additional experiment tests exactly this.

## 2. AI agent: task, what it did, and where I intervened

**Agent.** Claude Code in the Claude desktop app (models Claude Haiku 5.5 for the first setup, then Claude Sonnet 5.5). It used helper agents for planning and for reading the paper. It ran experiments on Google Colab through the Colab command-line tool. I first prepared a task brief in Claude chat.

**Task I gave it.** The assignment text and the brief: reproduce LipFD, fix bugs one at a time with a record of each, run one additional experiment, write the report, never invent numbers, and keep compute use low.

**What the agent did.**

- Cloned the authors' code (commit 3ed140a) and read it.
- Fixed two bugs in the metric code and checked the fix on a hand-made example.
- Wrote the setup, evaluation and analysis scripts. Its evaluation script first checks that its input tensors are identical to the ones from the authors' code.
- Ran 15 test conditions on a Colab T4 GPU, saving one score per image.
- Computed all metrics and figures from those score files and wrote this report.
- Set up an automatic shutdown of the Colab machine after the runs.

**Where I intervened.**

- I chose the topic and gave the brief.
- I installed the software needed for browser control and connected the agent to my browser.
- I suggested using the Colab command-line tool instead of clicking through the browser, because it uses fewer tokens.
- I approved Google Drive access myself.
- I stopped one run because I could not tell what it was doing, and asked for a clear plan. I then approved that plan.
- I asked the agent to make sure the Colab machine is shut down at the end.

**Problems and wrong turns.**

- The first browser click opened the wrong notebook (nothing was changed).
- The command-line tool could not connect because Python on my Mac lacked a certificate bundle. The agent pointed it to the standard bundle.
- The validation archive contains an extra `val/` folder, so the first run found no images. The extraction path was fixed.
- The first notebook printed nothing during validation, so it looked frozen. The new script prints progress.
- The Drive approval step needed a key press in a terminal and failed a few times before it worked.

## 3. Software and hardware environment

| Item | Value |
|---|---|
| GPU machine | Google Colab Pro, NVIDIA Tesla T4 (15 GB), driver 580.82.07 |
| Python | 3.13.18 |
| PyTorch / torchvision | 2.14.1 (CUDA 13.0) / 0.29.1 |
| scikit-learn / OpenCV / NumPy | 1.6.1 / 4.14.0 / 2.4.6 |
| Model | authors' released checkpoint (1.81 GB), CLIP ViT-L/14 + ResNet-50 |
| Local machine | MacBook Air (Apple silicon), used for code and analysis only |

The authors pin PyTorch 2.1 and NumPy 1.25, which do not work on current Colab, so I used Colab's newer versions.

**Data.** The authors' released validation set: 3406 pictures (1719 real, 1687 fake) from 838 videos.

## 4. What was reproduced and what was not

| Paper result | Status | Reason |
|---|---|---|
| LipFD on AVLips (Table 1) | **Reproduced** | Released checkpoint and validation set are public |
| Robustness to perturbations (Table 5, Figures 5 and 10) | **Partly** | 3 of 7 perturbation types, at 3 of 5 levels. The paper gives these results only as figures |
| LipFD on FF++ and DFDC (Table 1) | Not done | The paper uses its own regenerated versions of these sets, which I did not have |
| Per-generator results (Table 2) | Not done | The released validation file names do not say which generator made each fake |
| Ablation study (Table 3) | Not done | Needs retraining. The released training code does not run as published |
| Backbone comparison (Table 4) | Not done | Needs retraining |
| Real-world video-call tests (Table 6) | Not done | Needs a rooted Android phone and network control |
| Baseline methods (other detectors) | Not done | Out of scope |

## 5. Results compared with the paper

### 5.1 Main result

| Metric | Paper | Reproduced |
|---|---|---|
| Accuracy | 95.27 | **95.30** (95 % interval 94.2–96.3) |
| AP, computed from 0/1 decisions (paper's way) | 93.08 | **93.11** |
| False positive rate | 0.04 | 0.046 |
| False negative rate | 0.04 | 0.048 |
| AP, computed from scores (usual way) | not given | 98.44 |
| AUC, computed from scores | not given | 98.78 |

![Paper and reproduced results](figures/paper_vs_reproduced.png)

The numbers match to within 0.03 points. The remaining difference is negligible and could come from newer library versions.

Two things to keep in mind:

- The paper says its evaluation set has more than 20,000 samples. The released set has 3406, so it is probably not the exact set behind the paper's table, even though the numbers agree.
- The paper states that AP was computed with a 0.5 threshold. This gives 93.11. The usual AP, computed from the scores, is much higher (98.44). The paper's AP values are therefore not comparable with AP values from other papers.

![Distribution of scores](figures/score_histogram.png)

### 5.2 Fixing the frame-cropping bug

The code cuts the 5 frames at pixel offsets 0, 1, 2, 3, 4 instead of 0, 500, 1000, 1500, 2000. As a result the region branch sees almost the same first frame five times.

| Version | Accuracy | AP (0/1) | AUC |
|---|---|---|---|
| As released | 95.30 | 93.11 | 98.78 |
| Cropping fixed (all 5 frames) | 95.83 | 93.87 | 98.91 |

The fixed version is slightly better, but the 95 % intervals overlap. The checkpoint works about as well with one frame as with five, which does not support the idea that it depends on changes over time.

### 5.3 The unused normalisation

The data loader computes a normalised picture and then overwrites it with the raw one. When I actually applied the normalisation, accuracy fell to **51.10 %** (chance level, 1000 images). So the released checkpoint was trained without it. Anyone who "fixes" this line must also retrain the model.

### 5.4 Robustness

Applied to the video frames only, on a fixed set of 1000 pictures (500 real, 500 fake). Without changes: accuracy 95.00, AUC 98.18.

| Perturbation | Level | Accuracy | AUC | Real flagged as fake | Fakes missed |
|---|---|---|---|---|---|
| Gaussian blur (kernel) | 7 | 92.40 | 98.24 | 14.6 % | 0.6 % |
| | 13 | 79.00 | 97.50 | 42.0 % | 0.0 % |
| | 21 | 61.90 | 93.34 | 76.0 % | 0.2 % |
| Gaussian noise (variance) | 0.001 | 91.80 | 98.15 | 4.4 % | 12.0 % |
| | 0.005 | 74.60 | 94.32 | 0.8 % | 50.0 % |
| | 0.05 | 51.90 | 65.40 | 6.2 % | 90.0 % |
| Pixelation (level) | 2 | 95.00 | 98.26 | 7.0 % | 3.0 % |
| | 4 | 94.90 | 98.42 | 8.6 % | 1.6 % |
| | 6 | 92.60 | 98.14 | 4.6 % | 10.2 % |

![Robustness](figures/robustness.png)

- **Blur** makes real videos look fake. AUC stays high, so a different threshold would recover much of the accuracy.
- **Noise** hides the traces of faking. At strong noise the detector misses 90 % of fakes.
- **Pixelation** has little effect.

The paper describes a "moderate decline" for these three. My results show a large decline in accuracy for strong blur and strong noise. A direct comparison is not possible: the paper reports figures of average AUC, and it perturbs the videos before preprocessing, while I perturbed the prepared pictures.

## 6. Bugs found in the authors' code

| # | File | Problem | How checked |
|---|---|---|---|
| 4 | `validate.py` | Confusion matrix unpacked in the wrong order, so FPR and FNR are swapped | Test on a hand-made example |
| 5 | `validate.py` | AP computed from 0/1 decisions, not scores | Test, and measured: 93.11 vs 98.44 |
| 9 | `data/datasets.py` | Frame crops shifted by 1 pixel instead of 500 | Measured (5.2) |
| 12 | `data/datasets.py` | Normalised picture computed and never used | Measured (5.3) |
| 1 | `options/base_options.py` | Uses options that are never defined, so training cannot start | Read in the code; reported as tested in the brief, not re-run here |
| 2 | `trainer/trainer.py` | `Trainer` never calls `super().__init__()` | Read in the code; reported as tested in the brief, not re-run here |
| 3 | `trainer/trainer.py` | Both branches of the freezing code set `requires_grad = False`, so nothing can learn | Read in the code; reported as tested in the brief, not re-run here |
| 6 | `trainer/trainer.py` | `CrossEntropyLoss` used on a single output | Read only |
| 10 | `preprocess.py` | Frame numbers stored as 8-bit integers, which overflow above 255 | Read only |
| 11 | `utils.py` | File names with extra dots are mishandled | Read only |

Inconsistencies in the paper: the main text says the global encoder is CLIP ViT-L/14, while Appendix B mentions a ResNet with a Vision Transformer. The text also gives both "six" and "seven" perturbation types.

## 7. Additional experiment: does LipFD actually listen to the audio?

**Question (not in the paper).** If only the audio is changed and the video frames stay the same, does the detector react?

**Setup.** All 3406 pictures. Only the spectrogram strip was changed:

1. **Other audio:** replaced with the spectrogram of a random different video.
2. **Blanked:** replaced with black.
3. **Shifted:** moved sideways by half its width (about 0.1 s out of sync, wrapping around).

| Condition | Accuracy | Real videos flagged as fake | Fake videos flagged as fake | Decisions changed (real / fake) |
|---|---|---|---|---|
| Original audio | 95.30 | 4.6 % | 95.2 % | – |
| Other audio | 93.39 | 5.6 % | 92.4 % | 1.4 % / 4.0 % |
| Blanked | 94.48 | 8.4 % | 97.4 % | 3.8 % / 2.2 % |
| Shifted | 95.36 | 4.6 % | 95.3 % | 0.1 % / 0.4 % |

![Audio experiment](figures/audio_experiment.png)

**Result.** A real video with completely wrong audio is still called real in 94.4 % of cases. Shifting the audio changes almost nothing. Even with no audio at all, accuracy is 94.5 %.

**What this means.** The released model decides mainly from how the video frames look, probably from visual traces left by the lip-sync generators, and hardly from whether lips and sound match. This fits the paper's own ablation, where removing the global encoder (the only part that sees the audio) lowered accuracy by just 0.2 points (95.27 to 95.07).

**For my thesis.** A high score from this model should not be read as "audio and video are consistent". An audio-visual consistency measure should be checked with a test like this one: give it wrong audio and see whether the score changes.

**Limits.** Each picture covers only 5 frames (about 0.2 s), which gives little audio to compare with. The shift is made on the picture, not on the sound file. The result applies to the released checkpoint and this validation set.

## 8. Conclusions and limitations

- The headline result reproduces almost exactly with the authors' checkpoint.
- The result does not show that the model detects audio-visual mismatch. It barely reacts to the audio.
- It is sensitive to blur and noise, which are common in real video.
- The published code cannot retrain the model without several fixes.

Limitations: no retraining; one validation set, which may not be the paper's test set; robustness tested on 1000 pictures and only three perturbation types.

## 9. Compute log

| Step | Time on T4 |
|---|---|
| Reproduction (3406 images) | 9.5 min |
| Cropping fix (3406) | 9.6 min |
| Audio: other / blanked / shifted (3406 each) | 12.9 / 9.9 / 9.8 min |
| Blur, 3 levels (1000 each) | 2.9 / 3.0 / 3.0 min |
| Noise, 3 levels | 4.0 / 4.0 / 3.9 min |
| Pixelation, 3 levels | 2.7 / 2.8 / 2.8 min |
| Normalisation test | 3.3 min |

The final session, including setup, used about 2.1 Colab compute units. All work together, including failed attempts, used about 2.6 units (balance went from 199.75 to 197.16).

## Files

- `scripts/`: `setup_colab.py`, `lipfd_eval.py`, `analyze.py`, `finish_and_stop.sh`
- `results/`: one score file per condition, `summary.csv`, `audio_experiment.csv`
- `figures/`, `logs/`, `CHANGELOG_FIXES.md`, `agent_log.md`
- `code/`: patched copy of the authors' code; `repo_src/`: untouched original
