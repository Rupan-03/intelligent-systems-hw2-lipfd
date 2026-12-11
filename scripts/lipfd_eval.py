# Evaluates the released LipFD checkpoint under several conditions.
# Saves one score per image to Drive, so all metrics can be computed later from the files.
# A finished condition is skipped if the script is run again.
#
# Each input PNG is: mel-spectrogram on top (rows 0-499) + 5 video frames below.
import csv, glob, os, random, sys, time

import cv2
import numpy as np
import torch
import torchvision.transforms as T

REPO = '/content/LipFD'
OUT = '/content/drive/MyDrive/lipfd/results'
os.chdir(REPO)
sys.path.insert(0, REPO)
from models import build_model          # authors' code
from data.datasets import AVLip         # authors' code (used for the self-check)

TOP = 500           # height of the spectrogram strip
SUBSET_PER_CLASS = 500
SEED = 0

FULL = ['baseline', 'cropfix', 'audio_swap', 'audio_blank', 'audio_shift']
SUBSET = ['blur_7', 'blur_13', 'blur_21',
          'noise_0.001', 'noise_0.005', 'noise_0.05',
          'pixel_2', 'pixel_4', 'pixel_6',
          'normfix']


def video_id(path):
    return (os.path.basename(os.path.dirname(path)), os.path.basename(path).split('_')[0])


real = sorted(glob.glob('datasets/val/0_real/*.png'))
fake = sorted(glob.glob('datasets/val/1_fake/*.png'))
all_items = [(p, 0) for p in real] + [(p, 1) for p in fake]
rng = random.Random(SEED)
subset_items = [(p, 0) for p in sorted(rng.sample(real, SUBSET_PER_CLASS))] + \
               [(p, 1) for p in sorted(rng.sample(fake, SUBSET_PER_CLASS))]

# For audio_swap: every image gets the spectrogram of a random image from a DIFFERENT video
donor_rng = random.Random(SEED + 1)
all_paths = [p for p, _ in all_items]
DONOR = {}
for p in all_paths:
    d = donor_rng.choice(all_paths)
    while video_id(d) == video_id(p):
        d = donor_rng.choice(all_paths)
    DONOR[p] = d


def change_image(img, path, variant, index):
    """img: uint8 BGR array. Returns a changed copy according to the condition."""
    img = img.copy()
    if variant == 'audio_swap':
        other = cv2.imread(DONOR[path])
        other = cv2.resize(other[:TOP], (img.shape[1], TOP))
        img[:TOP] = other
    elif variant == 'audio_blank':
        img[:TOP] = 0
    elif variant == 'audio_shift':
        img[:TOP] = np.roll(img[:TOP], img.shape[1] // 2, axis=1)
    elif variant.startswith('blur_'):
        k = int(variant.split('_')[1])
        img[TOP:] = cv2.GaussianBlur(img[TOP:], (k, k), 0)
    elif variant.startswith('noise_'):
        var = float(variant.split('_')[1])
        gen = np.random.default_rng(SEED + index)
        x = img[TOP:].astype(np.float32) / 255.0
        x = x + gen.normal(0.0, var ** 0.5, x.shape)
        img[TOP:] = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    elif variant.startswith('pixel_'):
        level = int(variant.split('_')[1])
        h, w = img[TOP:].shape[:2]
        small = cv2.resize(img[TOP:], (w // level, h // level), interpolation=cv2.INTER_LINEAR)
        img[TOP:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return img


class Images(torch.utils.data.Dataset):
    """Same preprocessing as the authors' AVLip class, plus the changes for each condition."""

    def __init__(self, items, variant):
        self.items, self.variant = items, variant

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        raw = change_image(cv2.imread(path), path, self.variant, i)
        img = torch.tensor(raw, dtype=torch.float32).permute(2, 0, 1)
        source = img
        if self.variant == 'normfix':
            # the authors compute this normalised tensor and then never use it
            source = T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                 std=[0.26862954, 0.26130258, 0.27577711])(img)
        resize = T.Resize((224, 224))
        step = 500 if self.variant == 'cropfix' else 1     # authors' code: step 1
        full = [resize(source[:, 500:, k * step:k * step + 500]) for k in range(5)]
        mid = [resize(c[:, 28:196, 28:196]) for c in full]
        small = [resize(c[:, 61:163, 61:163]) for c in full]
        return T.Resize((1120, 1120))(source), [full, mid, small], label, i


def self_check():
    """Our 'baseline' tensors must be identical to the authors' dataset class."""
    class Opt:
        data_label = 'val'
        real_list_path = 'datasets/val/0_real'
        fake_list_path = 'datasets/val/1_fake'
    theirs = AVLip(Opt())
    ours = Images([(p, theirs.label_dict[p]) for p in theirs.total_list], 'baseline')
    for i in [0, 1, len(theirs) - 1]:
        a_img, a_crops, a_label = theirs[i]
        b_img, b_crops, b_label, _ = ours[i]
        assert torch.equal(a_img, b_img) and a_label == b_label
        for s in range(3):
            for k in range(5):
                assert torch.equal(a_crops[s][k], b_crops[s][k])
    print('self-check passed: preprocessing identical to the authors\' code', flush=True)


def run(model, device, variant, items):
    out_path = f'{OUT}/scores_{variant}.csv'
    if os.path.exists(out_path) and sum(1 for _ in open(out_path)) == len(items) + 1:
        print(f'[{variant}] already done, skipping', flush=True)
        return
    loader = torch.utils.data.DataLoader(Images(items, variant), batch_size=16,
                                         shuffle=False, num_workers=2)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for b, (img, crops, label, idx) in enumerate(loader):
            crops = [[t.to(device) for t in group] for group in crops]
            features = model.get_features(img.to(device))
            scores = model(crops, features)[0].sigmoid().flatten().tolist()
            for i, y, s in zip(idx.tolist(), label.tolist(), scores):
                rows.append((items[i][0], y, f'{s:.6f}'))
            if b % 20 == 0 or len(rows) == len(items):
                done = len(rows)
                rate = done / (time.time() - t0)
                correct = sum((float(s) >= 0.5) == bool(y) for _, y, s in rows)
                print(f'[{variant}] {done}/{len(items)} images, {rate:.1f}/s, '
                      f'about {(len(items) - done) / rate / 60:.1f} min left, '
                      f'accuracy so far {100 * correct / done:.1f}%', flush=True)
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path', 'label', 'score'])
        w.writerows(rows)
    acc = sum((float(s) >= 0.5) == bool(y) for _, y, s in rows) / len(rows)
    print(f'[{variant}] DONE accuracy {100 * acc:.2f}% in {(time.time() - t0) / 60:.1f} min -> {out_path}', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    wanted = sys.argv[1:] or FULL + SUBSET
    sample = cv2.imread(real[0])
    print('images:', len(all_items), 'subset:', len(subset_items), 'composite image shape:', sample.shape, flush=True)
    self_check()
    device = torch.device('cuda')
    model = build_model('CLIP:ViT-L/14')
    state = torch.load('checkpoints/ckpt.pth', map_location='cpu')
    model.load_state_dict(state['model'])
    model.eval().to(device)
    print('model loaded', flush=True)
    for v in wanted:
        run(model, device, v, all_items if v in FULL else subset_items)
    print('ALL DONE', flush=True)
