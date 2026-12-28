"""
Cross-dataset test, 6 directions: UCF-Crime | ShanghaiTech | XD-Violence
Source: train VAD_Model on source train videos (MIL + reconstruction).
Target: AnoTTA on the test stream. No target labels are used for training.

    python cross_dataset_anotta.py --exp all
    python cross_dataset_anotta.py --exp ucf2sht
"""
import argparse, copy, importlib.util, itertools, os, sys, traceback
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score

from run_anotta import CFG, VAD_Model, AnoTTA, train

parser = argparse.ArgumentParser()
parser.add_argument('--exp', default='all',
    choices=['all', 'ucf2sht', 'sht2ucf', 'ucf2xd', 'xd2ucf', 'sht2xd', 'xd2sht'])
parser.add_argument('--epochs', default=50, type=int, help='source training epochs')
parser.add_argument('--sht_gt',
    default=r"C:\Users\khanm\Desktop\lab_project\DMN\data\gt-sh-test.npy")
parser.add_argument('--xd_path',
    default='C:/Users/khanm/Desktop/lab_project/DMN/xd_vio/')
DIM = 1024      # common RGB I3D size (UCF: first 1024 of RGB+flow)
SEG = 32
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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


# ---------------- feature helpers ----------------
def crop_mean(x):
    """(T,10,F) or (10,T,F) -> (T,F). Also accepts (T,F) and a batch axis of 1."""
    x = torch.as_tensor(np.asarray(x)).float()
    while x.dim() > 3 or (x.dim() == 3 and x.size(0) == 1):
        x = x.squeeze(0)
    if x.dim() == 3:
        x = x.mean(1) if x.size(1) == 10 else x.mean(0)
    assert x.size(-1) == DIM, f'expected {DIM}-d features, got {tuple(x.shape)}'
    return x


def to_32(x):
    if x.size(0) == SEG:
        return x
    return F.adaptive_avg_pool1d(x.T.unsqueeze(0), SEG)[0].T


class Segments(Dataset):
    def __init__(self, base, get):
        self.base, self.get = base, get

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return to_32(crop_mean(self.get(self.base[i])))


def train_sets(name, args):
    """Returns (normal, anomaly) source training sets, each item (32, 1024)."""
    if name == 'ucf':
        d = load_module('dataset1')
        rgb = lambda item: item[:, :DIM]
        return (Segments(d.Normal_Loader(is_train=1, modality='TWO'), rgb),
                Segments(d.Anomaly_Loader(is_train=1, modality='TWO'), rgb))
    if name == 'sht':
        m = load_module('ST_TTA1')
        first = lambda item: item[0]
        return tuple(Segments(m.Dataset(m.args, is_normal=n, test_mode=False), first)
                     for n in (True, False))
    xd = load_module('TTA_XD')
    collate = lambda item: xd.custom_collate_fn([item]).reshape(-1, DIM)
    return (Segments(xd.Normal_Loader_XD(is_train=1, path=args.xd_path), collate),
            Segments(xd.Anomaly_Loader_XD(is_train=1, path=args.xd_path), collate))


# ---------------- source model ----------------
def source_model(name, args):
    os.makedirs('checkpoint_cross', exist_ok=True)
    path = f'checkpoint_cross/{name}_{args.epochs}ep.pth'
    torch.manual_seed(42)
    model = VAD_Model(input_size=DIM).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device)['net'])
        print(f'  loaded {path}')
    else:
        normal, anomaly = train_sets(name, args)
        nl = DataLoader(normal, batch_size=20, shuffle=True)
        al = DataLoader(anomaly, batch_size=20, shuffle=True)
        opt = optim.Adagrad(model.parameters(), lr=0.0003, weight_decay=0.005)
        sch = optim.lr_scheduler.MultiStepLR(opt, milestones=[30, 60, 90], gamma=0.5)
        for epoch in range(args.epochs):
            train(epoch, model, nl, al, opt, device)
            sch.step()
        torch.save({'net': model.state_dict()}, path)
    model.eval()
    return model


# ---------------- target test stream ----------------
def score(tta, model, x):
    x = x.to(device)
    if tta:
        return tta.run_video(x)
    with torch.no_grad():
        return torch.sigmoid(model(x)[0]).cpu().numpy()


def test_ucf(tta, model, args):
    d = load_module('dataset1')
    al = DataLoader(d.Anomaly_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
    nl = DataLoader(d.Normal_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
    scores, gts_all = [], []
    for pair in itertools.zip_longest(al, nl):
        for k, data in enumerate(pair):
            if data is None:
                continue
            inputs, gts, frames = data
            frames = int(frames[0])
            s = score(tta, model, inputs.view(-1, inputs.size(-1))[:, :DIM].float())
            sc = np.zeros(frames)
            step = np.round(np.linspace(0, frames // 16, 33))
            for j in range(32):
                sc[int(step[j]) * 16:int(step[j + 1]) * 16] = s[j % len(s)]
            gt = np.zeros(frames)
            if k == 0:                      # anomaly video
                for i in range(len(gts) // 2):
                    a, b = int(gts[i * 2]), int(gts[i * 2 + 1])
                    if a >= 0 and b >= 0:
                        gt[max(0, a - 1):min(b, frames)] = 1
            scores.append(sc)
            gts_all.append(gt)
    return np.concatenate(gts_all), np.concatenate(scores)


def test_sht(tta, model, args):
    m = load_module('ST_TTA1')
    loader = DataLoader(m.Dataset(m.args, test_mode=True), batch_size=1, shuffle=False)
    scores = [np.repeat(score(tta, model, crop_mean(x)), 16) for x in loader]
    scores = np.concatenate(scores)
    gt = np.load(args.sht_gt)
    if len(scores) != len(gt):
        print(f'  note: {len(scores)} scores vs {len(gt)} labels, interpolating')
        scores = np.interp(np.linspace(0, len(scores) - 1, len(gt)),
                           np.arange(len(scores)), scores)
    return gt, scores


def test_xd(tta, model, args):
    """Video-level AUC, same as the old script."""
    xd = load_module('TTA_XD')
    loader = DataLoader(xd.XDViolence_Loader(is_train=0, path=args.xd_path),
                        batch_size=1, shuffle=False)
    scores, gts = [], []
    for feats, labels, _ in loader:
        scores.append(float(score(tta, model, crop_mean(feats)).mean()))
        gts.append(1.0 if labels.sum().item() > 0 else 0.0)
    return np.array(gts), np.array(scores)


TESTS = {'ucf': test_ucf, 'sht': test_sht, 'xd': test_xd}
NAMES = {'ucf': 'UCF', 'sht': 'SHT', 'xd': 'XD'}
ORDER = ['ucf2sht', 'sht2ucf', 'ucf2xd', 'xd2ucf', 'sht2xd', 'xd2sht']


def run_experiment(key, args):
    src, tgt = key.split('2')
    print('\n' + '=' * 60 + f'\nEXP: {NAMES[src]} -> {NAMES[tgt]}\n' + '=' * 60)
    source = source_model(src, args)
    result = {}
    for mode in ('source', 'anotta'):
        model = copy.deepcopy(source)
        tta = AnoTTA(model, CFG) if mode == 'anotta' else None
        gt, s = TESTS[tgt](tta, model, args)
        result[mode] = roc_auc_score(gt, s)
        print(f'  {mode:<7} AUC = {result[mode]:.4f}')
        if tta:
            print(f'  frames used for adaptation: {tta.n_used}/{tta.n_seen}')
    return result


if __name__ == '__main__':
    args = parser.parse_args()
    print(f'Device: {device}')
    keys = ORDER if args.exp == 'all' else [args.exp]
    results = {}
    for key in keys:
        try:
            results[key] = run_experiment(key, args)
        except Exception:
            traceback.print_exc()
            results[key] = None

    print('\n' + '=' * 40 + f"\n{'Experiment':<12}{'Source':>10}{'AnoTTA':>10}\n" + '-' * 40)
    for k, v in results.items():
        line = f"{v['source']:>10.4f}{v['anotta']:>10.4f}" if v else f"{'ERROR':>10}"
        print(f'{k:<12}{line}')
    vals = [f"{results[k]['anotta']:.4f}" if results.get(k) else '--' for k in ORDER]
    print('\nLaTeX row:\n\\textbf{Ours} & ' + ' & '.join(vals) + ' \\\\')