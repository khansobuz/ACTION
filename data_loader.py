 
import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import CFG, FEATURE_DIM, SHT_DIR, SHT_FEATURES, XD_PATH


def to_segments(x):
    """(T, D) -> (32, D)"""
    if x.size(0) == CFG['segments']:
        return x
    return F.adaptive_avg_pool1d(x.T.unsqueeze(0), CFG['segments'])[0].T


class Segments(Dataset):
    """Wraps any dataset so every video is (32, dim)."""
    def __init__(self, base, dim):
        self.base, self.dim = base, dim

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x = torch.as_tensor(np.asarray(self.base[i])).float()
        return to_segments(x.reshape(-1, x.size(-1)))[:, :self.dim]


class SHT(Dataset):
    """10-crop I3D features, averaged over crops -> (T, 1024)."""
    def __init__(self, split, is_normal=True):
        with open(os.path.join(SHT_DIR, f'shanghai-i3d-{split}-10crop.list')) as f:
            files = [l.strip().replace('_i3d.npy', '.npy') for l in f if l.strip()]
        if split == 'train':                 # first 63 are abnormal
            files = files[63:] if is_normal else files[:63]
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        x = np.load(os.path.join(SHT_FEATURES, self.files[i]), allow_pickle=True)
        return np.asarray(x, dtype=np.float32).mean(axis=1)


def train_sets(name, dim=None):
    dim = dim or FEATURE_DIM[name]
    if name == 'ucf':
        from dataset1 import Normal_Loader, Anomaly_Loader
        sets = (Normal_Loader(is_train=1, modality='TWO'),
                Anomaly_Loader(is_train=1, modality='TWO'))
    elif name == 'sht':
        sets = (SHT('train', True), SHT('train', False))
    else:
        from dataset_xd import Normal_Loader_XD, Anomaly_Loader_XD
        sets = tuple(c(is_train=1, path=XD_PATH, augment=False)
                     for c in (Normal_Loader_XD, Anomaly_Loader_XD))
    return tuple(Segments(s, dim) for s in sets)


# ---------------- test sets (scored frame by frame) ----------------
def test_ucf(score_fn, dim):
    from dataset1 import Normal_Loader, Anomaly_Loader
    anomaly = DataLoader(Anomaly_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
    normal = DataLoader(Normal_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
    labels, scores = [], []
    for pair in itertools.zip_longest(anomaly, normal):     # one mixed stream
        for is_anomaly, data in zip((True, False), pair):
            if data is None:
                continue
            x, gts, frames = data
            frames = int(frames[0])
            s = score_fn(x.float().reshape(-1, x.size(-1))[:, :dim])
            sc, gt = np.zeros(frames), np.zeros(frames)
            step = np.round(np.linspace(0, frames // 16, 33))
            for j in range(32):
                sc[int(step[j]) * 16:int(step[j + 1]) * 16] = s[j % len(s)]
            if is_anomaly:
                for k in range(len(gts) // 2):
                    a, b = int(gts[2 * k]), int(gts[2 * k + 1])
                    if a >= 0 and b >= 0:
                        gt[max(0, a - 1):min(b, frames)] = 1
            labels.append(gt)
            scores.append(sc)
    return np.concatenate(labels), np.concatenate(scores), 'frame'


def test_sht(score_fn, dim):
    loader = DataLoader(SHT('test'), batch_size=1, shuffle=False)
    scores = np.concatenate([np.repeat(score_fn(x[0]), 16) for x in loader])
    labels = np.load(os.path.join(SHT_DIR, 'gt-sh-test.npy'))
    if len(scores) != len(labels):
        print(f'  note: {len(scores)} scores vs {len(labels)} labels, interpolating')
        scores = np.interp(np.linspace(0, len(scores) - 1, len(labels)),
                           np.arange(len(scores)), scores)
    return labels, scores, 'frame'


def test_xd(score_fn, dim):
    from dataset_xd import XDViolence_Loader
    loader = DataLoader(XDViolence_Loader(is_train=0, path=XD_PATH, augment=False),
                        batch_size=1, shuffle=False)
    frame_y, frame_s, video_y, video_s = [], [], [], []
    for x, y, num_frames in loader:
        s = score_fn(x.float().reshape(-1, x.size(-1))[:, :dim])
        y = y.reshape(-1).numpy()
        n = int(num_frames.reshape(-1)[0])
        video_y.append(float(y.sum() > 0))
        video_s.append(s.max())
        if len(y) == n:                      # one label per frame
            frame_y.append(y > 0)
            frame_s.append(s[np.arange(n) * len(s) // n])
    if len(frame_y) == len(video_y):
        return np.concatenate(frame_y), np.concatenate(frame_s), 'frame'
    return np.array(video_y), np.array(video_s), 'video'


def test(name, score_fn, dim=None):
    fn = {'ucf': test_ucf, 'sht': test_sht, 'xd': test_xd}[name]
    return fn(score_fn, dim or FEATURE_DIM[name])
