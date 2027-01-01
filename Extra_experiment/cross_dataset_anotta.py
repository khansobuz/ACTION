"""Cross-dataset test of online test-time adaptation (6 directions).
 

Run:  python cross_anotta.py            
      python cross_anotta.py --exp ucf2sht
Needs in the same folder: sht_anotta.py, dataset1.py, dataset_xd.py
"""
import argparse, copy, importlib.util, os, random, sys, traceback

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

import sht_anotta
from sht_anotta import AnoTTA, SHTDataset, VADModel     # the method (same code as in-domain)

# ============================================================
# CONFIG (change these lines to test ideas)
# ============================================================
XD_PATH = 'C:/Users/khanm/Desktop/lab_project/DMN/xd_vio/'
SHT_GT = os.path.join(sht_anotta.DATA_DIR, 'gt-sh-test.npy')
CKPT_DIR = './checkpoint_cross'   # delete this folder if you change source-training settings

CFG = dict(sht_anotta.CFG)        # method settings come from sht_anotta.py
CFG.update(seed=42, epochs=50, batch_size=32, lr=1e-4, weight_decay=1e-3, dropout=0.6,
           feature_dim=1024)      # UCF: first 1024 values = RGB part of RGB+flow

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DIM, SEG = CFG['feature_dim'], CFG['segments']
_modules = {}


def load_module(name):
    if name not in _modules:
        spec = importlib.util.spec_from_file_location(name, name + '.py')
        m = importlib.util.module_from_spec(spec)
        argv, sys.argv = sys.argv, sys.argv[:1]     # module may parse its own args
        spec.loader.exec_module(m)
        sys.argv = argv
        _modules[name] = m
    return _modules[name]


# ============================================================
# Features
# ============================================================
def crop_mean(x):
    """(T,10,F) or (10,T,F) -> (T,F). Also accepts (T,F) and a batch axis of 1."""
    x = torch.as_tensor(np.asarray(x)).float()
    while x.dim() > 3 or (x.dim() == 3 and x.size(0) == 1):
        x = x.squeeze(0)
    if x.dim() == 3:
        x = x.mean(1) if x.size(1) == 10 else x.mean(0)
    assert x.size(-1) == DIM, f'expected {DIM}-d features, got {tuple(x.shape)}'
    return x


def to_segments(x):
    if x.size(0) == SEG:
        return x
    return F.adaptive_avg_pool1d(x.T.unsqueeze(0), SEG)[0].T


class Segments(Dataset):
    def __init__(self, base, get=lambda item: item):
        self.base, self.get = base, get

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return to_segments(crop_mean(self.get(self.base[i])))


def train_sets(name):
    """(normal, anomaly) source training sets; each item is (32, 1024)."""
    if name == 'ucf':
        d = load_module('dataset1')
        rgb = lambda item: item[:, :DIM]
        return (Segments(d.Normal_Loader(is_train=1, modality='TWO'), rgb),
                Segments(d.Anomaly_Loader(is_train=1, modality='TWO'), rgb))
    if name == 'sht':
        # SHTDataset already returns 32 segments per training video
        return SHTDataset(is_normal=True), SHTDataset(is_normal=False)
    xd = load_module('dataset_xd')
    return tuple(Segments(cls(is_train=1, path=XD_PATH, augment=False))
                 for cls in (xd.Normal_Loader_XD, xd.Anomaly_Loader_XD))


# ============================================================
# Source model: MIL + reconstruction of normal features
# ============================================================
def source_model(name):
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, f"{name}_{CFG['epochs']}ep.pth")
    torch.manual_seed(CFG['seed'])
    random.seed(CFG['seed'])
    np.random.seed(CFG['seed'])
    model = VADModel(CFG).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f'  loaded {path}')
        return model.eval()

    loaders = [DataLoader(s, batch_size=CFG['batch_size'], shuffle=True, drop_last=True)
               for s in train_sets(name)]
    steps = max(len(l) for l in loaders)          # the smaller set repeats
    assert min(len(l) for l in loaders) > 0, 'a training set is smaller than batch_size'
    optimizer = optim.Adam(model.parameters(), lr=CFG['lr'],
                           weight_decay=CFG['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)

    def forever(loader):
        while True:
            yield from loader

    normal_it, anomaly_it = forever(loaders[0]), forever(loaders[1])
    for epoch in range(CFG['epochs']):
        model.train()
        losses = []
        for _ in range(steps):
            normal, anomaly = next(normal_it).to(device), next(anomaly_it).to(device)
            logit_a = model.predict(model.encode(anomaly))
            z_n = model.encode(normal)
            logit_n = model.predict(z_n)
            p_a = torch.sigmoid(logit_a)

            mil = F.relu(2.0 - (logit_a.max(1).values - logit_n.max(1).values)).mean()
            sparsity = p_a.sum(1).mean() * 8e-5
            smooth = (p_a[:, 1:] - p_a[:, :-1]).pow(2).sum(1).mean() * 8e-5
            rec = F.mse_loss(model.decoder(z_n.detach()), normal)
            loss = mil + sparsity + smooth + rec

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        print(f"  epoch {epoch + 1}/{CFG['epochs']}  loss={np.mean(losses):.4f}")
    torch.save(model.state_dict(), path)
    return model.eval()


# ============================================================
# Target test stream (fixed random order, no labels used)
# ============================================================
def score(tta, model, x):
    x = x.to(device)
    if tta:
        return tta.run_video(x)
    with torch.no_grad():
        return torch.sigmoid(model.predict(model.encode(x))).cpu().numpy()


def stream_order(n):
    return np.random.RandomState(CFG['seed']).permutation(n)


def test_ucf(tta, model):
    d = load_module('dataset1')
    videos = []
    for is_anomaly, cls in ((True, d.Anomaly_Loader), (False, d.Normal_Loader)):
        loader = DataLoader(cls(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
        videos += [(is_anomaly, data) for data in loader]

    scores, gts_all = [], []
    for i in stream_order(len(videos)):
        is_anomaly, (inputs, gts, frames) = videos[i]
        frames = int(frames[0])
        s = score(tta, model, inputs.view(-1, inputs.size(-1))[:, :DIM].float())
        sc = np.zeros(frames)
        step = np.round(np.linspace(0, frames // 16, 33))
        for j in range(32):
            sc[int(step[j]) * 16:int(step[j + 1]) * 16] = s[j % len(s)]
        gt = np.zeros(frames)
        if is_anomaly:
            for k in range(len(gts) // 2):
                a, b = int(gts[k * 2]), int(gts[k * 2 + 1])
                if a >= 0 and b >= 0:
                    gt[max(0, a - 1):min(b, frames)] = 1
        scores.append(sc)
        gts_all.append(gt)
    return np.concatenate(gts_all), np.concatenate(scores)


def test_sht(tta, model):
    data = SHTDataset(test_mode=True)
    scores = [None] * len(data)
    for i in stream_order(len(data)):
        scores[i] = np.repeat(score(tta, model, crop_mean(data[i])), 16)
    scores = np.concatenate(scores)        # list order again, to match the labels
    gt = np.load(SHT_GT)
    if len(scores) != len(gt):
        print(f'  note: {len(scores)} scores vs {len(gt)} labels, interpolating')
        scores = np.interp(np.linspace(0, len(scores) - 1, len(gt)),
                           np.arange(len(scores)), scores)
    return gt, scores


def test_xd(tta, model):
    """Frame-level, if the loader gives one label per frame; else video-level."""
    xd = load_module('dataset_xd')
    data = xd.XDViolence_Loader(is_train=0, path=XD_PATH, augment=False)
    loader = DataLoader(data, batch_size=1, shuffle=True,
                        generator=torch.Generator().manual_seed(CFG['seed']))
    frame_s, frame_y, video_s, video_y = [], [], [], []
    for feats, labels, num_frames in loader:
        s = score(tta, model, crop_mean(feats))
        y = labels.reshape(-1).numpy()
        n = int(num_frames.reshape(-1)[0])
        video_s.append(s.max())
        video_y.append(float(y.sum() > 0))
        if len(y) == n:
            frame_s.append(s[np.arange(n) * len(s) // n])
            frame_y.append(y > 0)
    if len(frame_s) == len(video_s):
        return np.concatenate(frame_y), np.concatenate(frame_s)
    print('  WARNING: no frame labels for XD, so these are VIDEO-level numbers')
    return np.array(video_y), np.array(video_s)


# ============================================================
# Experiments
# ============================================================
TESTS = {'ucf': test_ucf, 'sht': test_sht, 'xd': test_xd}
NAMES = {'ucf': 'UCF', 'sht': 'SHT', 'xd': 'XD'}
ORDER = ['ucf2sht', 'sht2ucf', 'ucf2xd', 'xd2ucf', 'sht2xd', 'xd2sht']


def run_experiment(key):
    src, tgt = key.split('2')
    print('\n' + '=' * 60 + f'\nEXP: {NAMES[src]} -> {NAMES[tgt]}\n' + '=' * 60)
    source = source_model(src)
    result = {}
    for mode in ('source', 'anotta'):
        model = copy.deepcopy(source)             # every run starts from the source model
        tta = AnoTTA(model, CFG) if mode == 'anotta' else None
        gt, s = TESTS[tgt](tta, model)
        result[mode] = {'auc': roc_auc_score(gt, s)}
        line = f"  {mode:<7} AUC={result[mode]['auc']:.4f}"
        if tgt == 'xd':
            result[mode]['ap'] = average_precision_score(gt, s)
            line += f"  AP={result[mode]['ap']:.4f}"
        print(line)
    return result


def fmt(result, mode, metric):
    if not result or metric not in result[mode]:
        return '--'
    return f'{result[mode][metric]:.4f}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default='all', choices=['all'] + ORDER)
    args = parser.parse_args()
    print(f'Device: {device}')
    keys = ORDER if args.exp == 'all' else [args.exp]
    results = {}
    for key in keys:
        try:
            results[key] = run_experiment(key)
        except Exception:
            traceback.print_exc()
            results[key] = None

    print('\n' + '=' * 56)
    print(f"{'Experiment':<12}{'Src AUC':>11}{'Ours AUC':>11}{'Src AP':>11}{'Ours AP':>11}")
    print('-' * 56)
    for k, v in results.items():
        print(f'{k:<12}' + ''.join(f'{fmt(v, m, x):>11}'
                                   for x in ('auc', 'ap') for m in ('source', 'anotta')))
    cells = []
    for k in ORDER:
        v = results.get(k)
        cell = fmt(v, 'anotta', 'auc')
        if k.endswith('xd'):
            cell += ' / ' + fmt(v, 'anotta', 'ap')
        cells.append(cell)
    print('\nLaTeX row (XD targets: AUC / AP):')
    print('\\textbf{Ours} & ' + ' & '.join(cells) + ' \\\\')
