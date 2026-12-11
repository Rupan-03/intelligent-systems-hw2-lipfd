# Changelog of code fixes (LipFD)

Base: https://github.com/AaronComo/LipFD at commit 3ed140a (clone in `repo_src/`, untouched).
Patched copy: `code/`. Original `validate.py` kept as `code/validate_orig.py`.

## Stage 1 changes

### Fix #4: confusion-matrix order in `validate.py` (VERIFIED)
- **Problem:** `tp, fn, fp, tn = cm.ravel()`. For labels [0, 1], sklearn returns `[[tn, fp], [fn, tp]]`, so `ravel()` gives `tn, fp, fn, tp`. The names were swapped, so FPR and FNR came out wrong.
- **Fix:** `labels=[0, 1]` is passed to `confusion_matrix`, and the unpacking is `tn, fp, fn, tp`.
- **Evidence:** `checks/test_metrics_fix.py`. On a 5-sample hand-made case, the original code gives FPR 0.5000 / FNR 0.3333, the hand-computed values are FPR 0.3333 / FNR 0.5000, and the patched code matches them.

### Fix #5: AP computed on thresholded labels (VERIFIED on the synthetic case)
- **Problem:** `average_precision_score(y_true, y_pred)` used the 0/1 predictions instead of the sigmoid scores. AP needs the scores to rank samples.
- **Fix:** keep the sigmoid scores as `y_score`, compute AP on them, and keep the 0.5 threshold only for accuracy, FPR and FNR.
- **Evidence:** same test. Synthetic case: AP 0.4500 (original, on 0/1) vs 0.8333 (patched, on scores).

## Changes tested at evaluation time (`scripts/lipfd_eval.py`, authors' files not edited)

### #9: frame crop offsets in `data/datasets.py` (MEASURED)
- Released code uses `img[:, 500:, i:i+500]` (offsets 0..4 px). Test condition `cropfix` uses `i*500:(i+1)*500`.
- 3406 images: accuracy 95.30 as released, 95.83 fixed.

### #12 (new): normalised tensor is never used in `data/datasets.py` (MEASURED)
- `crops = Normalize(...)(img)` is overwritten on the next statement.
- Applying it (condition `normfix`, 1000 images) drops accuracy to 51.10, so the checkpoint was trained without it. Not recommended without retraining.

## Not changed (training and preprocessing code, found by reading, not run)
- #1, #2, #3, #6, #7, #8, #10, #11. Retraining was not part of this work.
