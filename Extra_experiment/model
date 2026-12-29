
import argparse
import copy
import math

import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score

from action import ACTION
from config import CFG, CROSS_DIM
from data_loader import test
from run_dataset import device, train_source

TTA_LR = 1e-5                    # Adam/SGD rate for the baselines (change here)
E0 = 0.4 * math.log(2)           # reliable-sample threshold (EATA, SAR)


def entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


class Source:
    """No adaptation."""
    def __init__(self, model):
        self.model = model.eval()
        self.params = list(model.encoder.parameters()) + list(model.head.parameters())

    def prob(self, x, model=None):
        model = model or self.model
        return torch.sigmoid(model.predict(model.encode(x)))

    def adapt(self, x):
        pass

    def __call__(self, x):                      # one video: adapt, then predict
        x = x.to(device)
        with torch.enable_grad():
            self.adapt(x)
        with torch.no_grad():
            return self.prob(x).cpu().numpy()


class Tent(Source):
    """Wang et al., ICLR 2021: entropy minimisation."""
    def __init__(self, model):
        super().__init__(model)
        self.opt = optim.Adam(self.params, lr=TTA_LR)

    def step(self, loss):
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def adapt(self, x):
        self.step(entropy(self.prob(x)).mean())


class EATA(Tent):
    """Niu et al., ICML 2022: reliable samples + Fisher anti-forgetting.
    The redundancy filter is left out (not meaningful for a binary output)."""
    def __init__(self, model, lambda_f=2000.0, fisher_videos=10):
        super().__init__(model)
        self.lambda_f, self.fisher_videos, self.seen = lambda_f, fisher_videos, 0
        self.anchor = [p.detach().clone() for p in self.params]
        self.fisher = [torch.zeros_like(p) for p in self.params]

    def adapt(self, x):
        p = self.prob(x)
        if self.seen < self.fisher_videos:      # Fisher from first target videos
            pseudo = (p > 0.5).float().detach()
            grads = torch.autograd.grad(F.binary_cross_entropy(p, pseudo),
                                        self.params, retain_graph=True)
            for f, g in zip(self.fisher, grads):
                f += g.pow(2) / self.fisher_videos
            self.seen += 1
        h = entropy(p)
        keep = h < E0
        if keep.any():
            weight = torch.exp(E0 - h[keep]).detach()
            forget = sum((f * (q - a).pow(2)).sum()
                         for f, q, a in zip(self.fisher, self.params, self.anchor))
            self.step((weight * h[keep]).mean() + self.lambda_f * forget)


class CoTTA(Tent):
    """Wang et al., CVPR 2022: mean teacher, augmentation average,
    stochastic restore. Augmentation here is small feature noise."""
    def __init__(self, model, n_aug=4, noise=0.05, restore=0.01, ema=0.999):
        super().__init__(model)
        self.teacher = copy.deepcopy(model).eval().requires_grad_(False)
        self.anchor = [p.detach().clone() for p in self.params]
        self.n_aug, self.noise, self.restore, self.ema = n_aug, noise, restore, ema

    def teacher_prob(self, x):
        with torch.no_grad():
            return torch.stack([self.prob(x + self.noise * torch.randn_like(x), self.teacher)
                                for _ in range(self.n_aug)]).mean(0)

    def adapt(self, x):
        self.step(F.binary_cross_entropy(self.prob(x), self.teacher_prob(x)))
        with torch.no_grad():
            for t, s in zip(self.teacher.parameters(), self.model.parameters()):
                t.mul_(self.ema).add_(s, alpha=1 - self.ema)
            for p, a in zip(self.params, self.anchor):
                mask = torch.rand_like(p) < self.restore
                p.copy_(torch.where(mask, a, p))

    def __call__(self, x):
        super().__call__(x)
        return self.teacher_prob(x.to(device)).cpu().numpy()


class SAR(Source):
    """Niu et al., ICLR 2023: reliable samples + sharpness-aware update.
    The model-recovery rule is left out."""
    def __init__(self, model, rho=0.05):
        super().__init__(model)
        self.rho = rho
        self.opt = optim.SGD(self.params, lr=TTA_LR, momentum=0.9)

    def adapt(self, x):
        h = entropy(self.prob(x))
        keep = h < E0
        if not keep.any():
            return
        self.opt.zero_grad()
        h[keep].mean().backward()
        with torch.no_grad():                   # move to the sharpest nearby point
            norm = torch.norm(torch.stack([p.grad.norm() for p in self.params]))
            shifts = [p.grad * self.rho / (norm + 1e-12) for p in self.params]
            for p, e in zip(self.params, shifts):
                p.add_(e)
        self.opt.zero_grad()
        entropy(self.prob(x[keep])).mean().backward()
        with torch.no_grad():
            for p, e in zip(self.params, shifts):
                p.sub_(e)
        self.opt.step()


class READLoss(Tent):
    """Yang et al., ICLR 2024 (READ): ONLY its two loss terms. Its audio-video
    attention fusion cannot be used here, so report it as 'READ-loss'."""
    def adapt(self, x, gamma=math.exp(-1)):
        p = self.prob(x)
        both = torch.stack([1 - p, p], dim=1)
        conf = both.max(dim=1).values
        l_ra = (conf * torch.log(math.e * gamma / conf)).mean()
        mean = both.mean(0).clamp(min=1e-6)
        l_bal = (mean * mean.log()).sum()
        self.step(l_ra + l_bal)


class Ours:
    def __init__(self, model):
        self.tta = ACTION(model, CFG)

    def __call__(self, x):
        return self.tta.run_video(x.to(device))


METHODS = {'Source': Source, 'TENT': Tent, 'EATA': EATA, 'CoTTA': CoTTA,
           'SAR': SAR, 'READ-loss': READLoss, 'ACTION': Ours}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='ucf', choices=['ucf', 'sht', 'xd'])
    parser.add_argument('--exp', choices=['ucf2sht', 'sht2ucf', 'ucf2xd',
                                          'xd2ucf', 'sht2xd', 'xd2sht'])
    args = parser.parse_args()
    src, tgt = args.exp.split('2') if args.exp else (args.data, args.data)
    dim = CROSS_DIM if args.exp else None

    print(f'===== {src.upper()} -> {tgt.upper()} =====')
    source = train_source(src, dim)             # one model for all methods
    results = {}
    for name, method in METHODS.items():
        torch.manual_seed(CFG['seed'])
        runner = method(copy.deepcopy(source))
        labels, scores, level = test(tgt, runner, dim)
        results[name] = (roc_auc_score(labels, scores),
                         average_precision_score(labels, scores))
        print(f'  {name:<10} {level}-level AUC={results[name][0]:.4f}  AP={results[name][1]:.4f}')

    print(f"\n{'Method':<10}{'AUC':>9}{'AP':>9}")
    for name, (a, p) in results.items():
        print(f'{name:<10}{a:>9.4f}{p:>9.4f}')
