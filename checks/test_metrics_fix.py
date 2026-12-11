import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, accuracy_score

# Hand-made case: 3 real (label 0), 2 fake (label 1)
y_true = np.array([0, 0, 0, 1, 1])
scores = np.array([0.1, 0.2, 0.7, 0.8, 0.3])  # sigmoid outputs
y_pred = np.where(scores >= 0.5, 1, 0)         # -> [0,0,1,1,0]

# Expected by hand: TN=2 (idx0,1), FP=1 (idx2), TP=1 (idx3), FN=1 (idx4)
exp_fpr = 1 / (1 + 2)   # FP/(FP+TN) = 0.3333
exp_fnr = 1 / (1 + 1)   # FN/(FN+TP) = 0.5

# ---- ORIGINAL logic (validate_orig.py lines 23-30) ----
o_pred = y_pred.copy()
o_ap = average_precision_score(y_true, o_pred)
o_cm = confusion_matrix(y_true, o_pred)
tp, fn, fp, tn = o_cm.ravel()
o_fnr = fn / (fn + tp)
o_fpr = fp / (fp + tn)

# ---- PATCHED logic (code/validate.py) ----
n_ap = average_precision_score(y_true, scores)
n_cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
tn2, fp2, fn2, tp2 = n_cm.ravel()
n_fnr = fn2 / (fn2 + tp2)
n_fpr = fp2 / (fp2 + tn2)

print(f"hand-computed : fpr={exp_fpr:.4f} fnr={exp_fnr:.4f}")
print(f"ORIGINAL      : fpr={o_fpr:.4f} fnr={o_fnr:.4f} ap(on 0/1)={o_ap:.4f}")
print(f"PATCHED       : fpr={n_fpr:.4f} fnr={n_fnr:.4f} ap(on scores)={n_ap:.4f}")
print(f"acc           : {accuracy_score(y_true, y_pred):.4f}")
assert abs(n_fpr - exp_fpr) < 1e-9 and abs(n_fnr - exp_fnr) < 1e-9
print("PATCHED metrics match hand computation: PASS")
