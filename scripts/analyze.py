# Computes every number used in the report from the per-image score files in results/.
# Run:  python scripts/analyze.py
import csv, os, random
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = f'{ROOT}/results', f'{ROOT}/figures'
os.makedirs(FIG, exist_ok=True)

VARIANTS = ['baseline', 'cropfix', 'audio_swap', 'audio_blank', 'audio_shift',
            'blur_7', 'blur_13', 'blur_21', 'noise_0.001', 'noise_0.005', 'noise_0.05',
            'pixel_2', 'pixel_4', 'pixel_6', 'normfix']


def load(name):
    path = f'{RES}/scores_{name}.csv'
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return {r['path']: (int(r['label']), float(r['score'])) for r in csv.DictReader(f)}


def metrics(data):
    y = np.array([v[0] for v in data.values()])
    s = np.array([v[1] for v in data.values()])
    p = (s >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(n=len(y), acc=100 * (p == y).mean(),
                ap_scores=100 * average_precision_score(y, s),
                ap_threshold=100 * average_precision_score(y, p),
                auc=100 * roc_auc_score(y, s),
                fpr=fp / (fp + tn), fnr=fn / (fn + tp))


def video_ci(data, n_boot=2000):
    """95% interval for accuracy, resampling whole videos (windows of one video are not independent)."""
    groups = defaultdict(list)
    for path, (y, s) in data.items():
        folder, name = path.split('/')[-2:]
        groups[(folder, name.split('_')[0])].append(int((s >= 0.5) == y))
    g = [(sum(v), len(v)) for v in groups.values()]
    rng = random.Random(0)
    accs = []
    for _ in range(n_boot):
        pick = rng.choices(g, k=len(g))
        accs.append(100 * sum(a for a, _ in pick) / sum(b for _, b in pick))
    return np.percentile(accs, 2.5), np.percentile(accs, 97.5), len(g)


data = {v: load(v) for v in VARIANTS}
missing = [v for v, d in data.items() if d is None]
base = data['baseline']
assert base, 'results/scores_baseline.csv is missing'
subset_variant = next((data[v] for v in VARIANTS[5:] if data[v]), None)
if subset_variant:
    data['baseline_subset'] = {p: base[p] for p in subset_variant}

# ---- table of all conditions ----
rows = []
for name, d in data.items():
    if not d:
        continue
    m = metrics(d)
    lo, hi, videos = video_ci(d)
    rows.append(dict(condition=name, **m, acc_lo=lo, acc_hi=hi, videos=videos))
with open(f'{RES}/summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

print(f"{'condition':<17}{'n':>6}{'ACC':>8}{'95% CI':>16}{'AP':>8}{'AP@0.5':>8}{'AUC':>8}{'FPR':>7}{'FNR':>7}")
for r in rows:
    print(f"{r['condition']:<17}{r['n']:>6}{r['acc']:>8.2f}{r['acc_lo']:>8.1f}-{r['acc_hi']:<7.1f}"
          f"{r['ap_scores']:>8.2f}{r['ap_threshold']:>8.2f}{r['auc']:>8.2f}{r['fpr']:>7.3f}{r['fnr']:>7.3f}")
print('videos in full set:', rows[0]['videos'])
if missing:
    print('MISSING (not run):', ', '.join(missing))

# ---- audio experiment: what changes when only the spectrogram changes ----
audio = []
for name in ['baseline', 'audio_swap', 'audio_blank', 'audio_shift']:
    d = data[name]
    if not d:
        continue
    for label, cls in [(0, 'real'), (1, 'fake')]:
        keys = [p for p in d if base[p][0] == label]
        flagged = 100 * np.mean([d[p][1] >= 0.5 for p in keys])
        flips = 100 * np.mean([(d[p][1] >= 0.5) != (base[p][1] >= 0.5) for p in keys])
        change = np.mean([abs(d[p][1] - base[p][1]) for p in keys])
        audio.append(dict(condition=name, videos=cls, n=len(keys), flagged_fake_pct=round(float(flagged), 2),
                          decision_flipped_pct=round(float(flips), 2), mean_abs_score_change=round(float(change), 4)))
if audio:
    with open(f'{RES}/audio_experiment.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audio[0]))
        w.writeheader()
        w.writerows(audio)
    print('\nAudio experiment')
    for a in audio:
        print(a)

# ---- figures ----
by = {r['condition']: r for r in rows}
plt.rcParams.update({'font.size': 10})

fig, ax = plt.subplots(figsize=(6, 3.6))
names = ['ACC', 'AP (0.5 threshold)']
paper = [95.27, 93.08]
mine = [by['baseline']['acc'], by['baseline']['ap_threshold']]
x = np.arange(len(names))
b1 = ax.bar(x - 0.18, paper, 0.36, label='Paper', color='#9aa5b1')
b2 = ax.bar(x + 0.18, mine, 0.36, label='Reproduced', color='#2563eb')
ax.bar_label(b1, fmt='%.2f')
ax.bar_label(b2, fmt='%.2f')
ax.set_xticks(x, names)
ax.set_ylim(0, 112)
ax.set_ylabel('%')
ax.set_title('LipFD on AVLips: paper vs reproduction')
ax.legend(loc='lower center')
fig.tight_layout()
fig.savefig(f'{FIG}/paper_vs_reproduced.png', dpi=200)

if audio:
    conds = [c for c in ['baseline', 'audio_swap', 'audio_blank', 'audio_shift'] if data[c]]
    labels = {'baseline': 'Original audio', 'audio_swap': 'Other video\'s audio',
              'audio_blank': 'Audio blanked', 'audio_shift': 'Audio shifted'}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(conds))
    for off, cls, color in [(-0.18, 'real', '#16a34a'), (0.18, 'fake', '#dc2626')]:
        vals = [next(a['flagged_fake_pct'] for a in audio if a['condition'] == c and a['videos'] == cls) for c in conds]
        bars = ax.bar(x + off, vals, 0.36, label=f'{cls} videos', color=color)
        ax.bar_label(bars, fmt='%.1f')
    ax.set_xticks(x, [labels[c] for c in conds])
    ax.set_ylim(0, 115)
    ax.set_ylabel('flagged as fake, %')
    ax.set_title('Only the spectrogram is changed; video frames stay the same')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{FIG}/audio_experiment.png', dpi=200)

groups = [('Gaussian blur (kernel)', 'blur_', ['7', '13', '21']),
          ('Gaussian noise (variance)', 'noise_', ['0.001', '0.005', '0.05']),
          ('Pixelation (level)', 'pixel_', ['2', '4', '6'])]
if subset_variant:
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, (title, prefix, levels) in zip(axes, groups):
        have = [l for l in levels if prefix + l in by]
        for key, label in [('auc', 'AUC'), ('acc', 'Accuracy')]:
            ax.plot(['none'] + have, [by['baseline_subset'][key]] + [by[prefix + l][key] for l in have],
                    marker='o', label=label)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('%')
    axes[0].legend()
    fig.suptitle('Robustness to changes in the video frames (1000 images)')
    fig.tight_layout()
    fig.savefig(f'{FIG}/robustness.png', dpi=200)

y = np.array([v[0] for v in base.values()])
s = np.array([v[1] for v in base.values()])
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(s[y == 0], bins=40, range=(0, 1), alpha=0.7, label='real', color='#16a34a')
ax.hist(s[y == 1], bins=40, range=(0, 1), alpha=0.7, label='fake', color='#dc2626')
ax.set_yscale('log')
ax.set_xlabel('predicted probability of "fake"')
ax.set_ylabel('images (log scale)')
ax.set_title('Released checkpoint, 3406 images')
ax.legend()
fig.tight_layout()
fig.savefig(f'{FIG}/score_histogram.png', dpi=200)
print('\nfigures written to', FIG)
