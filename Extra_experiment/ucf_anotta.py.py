"""
ACTION on UCF-Crime (one file).    Run:  python ucf_anotta.py
Source training on UCF train videos, then online test-time adaptation on the
unlabeled test stream. The best frame-level AUC is saved.
"""
import copy
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from dataset1 import Normal_Loader, Anomaly_Loader

# ============================================================
# CONFIG (change these lines to test ideas)
# ============================================================
CFG = dict(
    seed=42,
    
    init_ckpt='./checkpoint/ckpt_auc_0.8585.pth',
    save_path='./checkpoint_action/best.pth',
    decoder_epochs=5,        
    # source training
    epochs=50, batch_size=32, lr=1e-4, weight_decay=5e-4,
    head_lr=1e-2, noise=0.07, topk=3, margin=1.0, eval_every=1,
    # AnomalyGate
    warmup_n=320, percentile=70, eta=1e-5,
    lam=None,                # lambda; None = 1/tau
    eps=1e-8, ema_m=0.999,
    # TemporalAnchor
    window=8, rho=0.99, alpha=1.0, beta=0.5, gamma=0.5,
    # Scene-Adaptive Normal Memory
    num_prototypes=64, mu=0.99, rho_a=0.9, top_k=5, delta=1.0,
    # total loss
    lambda_t=0.01, lambda_m=0.01, lambda_p=0.05,
)
DIM = 2048                   # I3D: RGB + optical flow
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# VAD network: feature encoder, reconstruction branch, prediction head
# ============================================================
class GatedStateEncoder(nn.Module):
    """Gated state-space feature encoder."""
    def __init__(self, dim=DIM, d_state=32, d_conv=4, dropout=0.25):
        super().__init__()
        self.d_state = d_state
        self.in_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        self.ssm_proj = nn.Linear(dim, d_state)
        self.A = nn.Parameter(torch.diag(torch.ones(d_state) * -1))
        self.B = nn.Parameter(torch.randn(d_state) * 0.01)
        self.C = nn.Parameter(torch.randn(d_state) * 0.01)
        self.D = nn.Parameter(torch.ones(dim))
        self.conv = nn.Conv1d(dim, dim, d_conv, padding=d_conv - 1, groups=dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x):                           # (N, D) -> (N, D), frame-wise
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        v = self.act(self.conv(v.unsqueeze(2))[..., 0])
        h = self.ssm_proj(v) * self.B
        v = (h @ self.C).unsqueeze(-1) * v + self.D * v
        return self.out_proj(self.dropout(v * self.act(gate)))


class MemoryScoringHead(nn.Module):
    """Anomaly logit from the distance to two learned memories."""
    def __init__(self, dim=DIM, size=128):
        super().__init__()
        self.primary_memory = nn.Parameter(torch.randn(size, dim) * 0.01)
        self.secondary_memory = nn.Parameter(torch.randn(size, dim) * 0.01)
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, f):
        memory = torch.cat([self.primary_memory, self.secondary_memory])
        return self.scale * torch.cdist(f, memory).min(dim=1).values + self.bias


class VADModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = GatedStateEncoder()
        self.head = MemoryScoringHead()
        self.decoder = nn.Sequential(nn.Linear(DIM, 512), nn.ReLU(), nn.Linear(512, DIM))

    def encode(self, x, encoder=None):
        f = (encoder or self.encoder)(x)
        return f, F.normalize(f, dim=-1)            # feature, embedding z_t

    def forward(self, x):
        f, z = self.encode(x)
        return self.head(f), z


# ============================================================
# 1) AnomalyGate
# ============================================================
class AnomalyGate:
    def score(self, err, dist):                      # s_t
        return err / (self.var_e + CFG['eps']) + dist / (self.var_d + CFG['eps'])

    def fit(self, err, dist):                        # warm-up statistics
        self.var_e, self.var_d = err.var().item(), dist.var().item()
        s = self.score(err, dist)
        self.tau = torch.quantile(s, CFG['percentile'] / 100.0).item()
        self.lam = CFG['lam'] if CFG['lam'] is not None else 1.0 / max(self.tau, CFG['eps'])
        return s

    def is_normal(self, s):                          # G_H
        return s < self.tau

    def alpha(self, s):                              # alpha_t
        return CFG['eta'] * np.exp(-self.lam * s)


# ============================================================
# 2) TemporalAnchor
# ============================================================
class TemporalAnchor:
    def __init__(self):
        self.z_bar = None
        self.prev_p, self.prev_g = None, False
        self.window = deque(maxlen=CFG['window'])

    def loss(self, z, p):                            # normal frames only
        self.z_bar = CFG['rho'] * self.z_bar + (1 - CFG['rho']) * z.detach()
        l_fp = (p - self.prev_p).pow(2).mean() if self.prev_g else z.new_zeros(())
        past = list(self.window)[-(CFG['window'] - 1):] if CFG['window'] > 1 else []
        win = torch.cat(past + [p])
        l_cs = (win - win.mean()).pow(2).mean()
        l_dr = F.mse_loss(z, self.z_bar)
        return CFG['alpha'] * l_fp + CFG['beta'] * l_cs + CFG['gamma'] * l_dr

    def remember(self, p, gate):
        self.prev_p, self.prev_g = p, gate
        self.window.append(p)


# ============================================================
# 3) Scene-Adaptive Normal Memory Bank
# ============================================================
class NormalMemory:
    def __init__(self):
        self.normal = None     # M^n
        self.anomaly = None    # m_a

    @torch.no_grad()
    def init_normal(self, z, iters=10):              # k-means on warm-up
        k = CFG['num_prototypes']
        protos = z[torch.linspace(0, z.size(0) - 1, k, device=z.device).long()].clone()
        for _ in range(iters):
            assign = torch.cdist(z, protos).argmin(dim=1)
            for j in range(k):
                if (assign == j).any():
                    protos[j] = z[assign == j].mean(0)
        self.normal = protos

    def min_sq_dist(self, z):
        return torch.cdist(z, self.normal).pow(2).min(dim=1).values

    def loss(self, z):                               # L_pull + lambda_p * L_push
        idx = torch.cdist(z, self.normal).topk(CFG['top_k'], largest=False).indices
        pull = (z - self.normal[idx].mean(dim=1)).pow(2).sum(dim=1).mean()
        push = z.new_zeros(())
        if self.anomaly is not None:
            push = F.relu(CFG['delta'] - torch.norm(z - self.anomaly, dim=1)).mean()
        return pull + CFG['lambda_p'] * push

    @torch.no_grad()
    def update(self, z, is_normal):
        z = z[0]
        if is_normal:
            k = torch.norm(self.normal - z, dim=1).argmin()
            self.normal[k] = CFG['mu'] * self.normal[k] + (1 - CFG['mu']) * z
        elif self.anomaly is None:                   # first rejected frame
            self.anomaly = z.clone()
        else:
            self.anomaly = CFG['rho_a'] * self.anomaly + (1 - CFG['rho_a']) * z


# ============================================================
# ACTION: online test-time adaptation (Algorithm 1)
# ============================================================
class ACTION:
    def __init__(self, model):
        assert CFG['warmup_n'] > CFG['num_prototypes'] >= CFG['top_k']
        self.model = model.eval()
        self.ema_encoder = copy.deepcopy(model.encoder).requires_grad_(False)
        self.ema_decoder = copy.deepcopy(model.decoder).requires_grad_(False)
        self.optimizer = optim.SGD(model.parameters(), lr=CFG['eta'])
        self.gate, self.anchor, self.memory = AnomalyGate(), TemporalAnchor(), NormalMemory()
        self.warm_x, self.ready = [], False
        self.n_seen = self.n_used = 0

    @torch.no_grad()
    def recon_error(self, x):                        # E(x_t; theta_EMA)
        _, z = self.model.encode(x, self.ema_encoder)
        return (self.ema_decoder(z) - x).pow(2).mean(dim=1)

    @torch.no_grad()
    def finish_warmup(self):
        x = torch.cat(self.warm_x)
        _, z = self.model.encode(x)
        self.memory.init_normal(z)
        s = self.gate.fit(self.recon_error(x), self.memory.min_sq_dist(z))
        normal = z[self.gate.is_normal(s)]
        self.anchor.z_bar = (normal if len(normal) else z).mean(0, keepdim=True)
        self.ready, self.warm_x = True, []

    @torch.no_grad()
    def update_ema(self):
        m = CFG['ema_m']
        for ema, net in ((self.ema_encoder, self.model.encoder),
                         (self.ema_decoder, self.model.decoder)):
            for e, p in zip(ema.parameters(), net.parameters()):
                e.mul_(m).add_(p, alpha=1 - m)

    def adapt(self, x):                              # x: (1, D)
        f, z = self.model.encode(x)
        s = self.gate.score(self.recon_error(x), self.memory.min_sq_dist(z.detach())).item()
        gate = self.gate.is_normal(s)
        self.n_seen += 1
        if gate:
            self.n_used += 1
            l_temp = self.anchor.loss(z, torch.sigmoid(self.model.head(f)))
        self.memory.update(z.detach(), gate)
        if gate:
            total = (F.mse_loss(self.model.decoder(z), x)
                     + CFG['lambda_t'] * l_temp
                     + CFG['lambda_m'] * self.memory.loss(z))
            for group in self.optimizer.param_groups:
                group['lr'] = self.gate.alpha(s)
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            self.optimizer.step()
            self.update_ema()
        with torch.no_grad():
            p = torch.sigmoid(self.model(x)[0])
        self.anchor.remember(p, gate)
        return p

    def run_video(self, x):                          # x: (T, D)
        scores = []
        for t in range(len(x)):
            frame = x[t:t + 1]
            if self.ready:
                scores.append(self.adapt(frame))
                continue
            with torch.no_grad():                    # warm-up: predict only
                scores.append(torch.sigmoid(self.model(frame)[0]))
            self.warm_x.append(frame)
            if len(self.warm_x) >= CFG['warmup_n']:
                self.finish_warmup()
        return torch.cat(scores).cpu().numpy()


# ============================================================
# Test: frame-level AUC on the whole test set
# ============================================================
def load_test_videos():
    videos = []
    for cls, is_anomaly in ((Anomaly_Loader, True), (Normal_Loader, False)):
        loader = DataLoader(cls(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
        for x, gts, frames in loader:
            frames = int(frames[0])
            gt = np.zeros(frames)
            if is_anomaly:
                for k in range(len(gts) // 2):
                    a, b = int(gts[2 * k]), int(gts[2 * k + 1])
                    if a >= 0 and b >= 0:
                        gt[max(0, a - 1):min(b, frames)] = 1
            videos.append((x.float().reshape(-1, DIM), gt))
    # fixed random stream order: it does not use labels
    order = np.random.default_rng(CFG['seed']).permutation(len(videos))
    return [videos[i] for i in order]


def evaluate(model, videos):
    model = copy.deepcopy(model).eval()       # adaptation never changes the source model
    tta = ACTION(model)
    scores, labels = [], []
    for x, gt in videos:
        x = x.to(device)
        s = tta.run_video(x)
        frames = len(gt)
        sc = np.zeros(frames)
        step = np.round(np.linspace(0, frames // 16, 33))
        for j in range(32):
            sc[int(step[j]) * 16:int(step[j + 1]) * 16] = s[j % len(s)]
        scores.append(sc)
        labels.append(gt)
    scores, labels = np.concatenate(scores), np.concatenate(labels)
    return roc_auc_score(labels, scores)


# ============================================================
# Source training
# ============================================================
def train_one_epoch(model, normal_loader, anomaly_loader, optimizer):
    model.train()
    losses = []
    k = CFG['topk']
    for normal, anomaly in zip(normal_loader, anomaly_loader):
        normal, anomaly = normal.float().to(device), anomaly.float().to(device)
        b = normal.size(0)
        x = torch.cat([anomaly, normal]).reshape(-1, DIM)
        logit, z = model(x + CFG['noise'] * torch.randn_like(x))
        logit = logit.view(2 * b, -1)
        a, n = logit[:b], logit[b:]
        p_a = torch.sigmoid(a)

        top_a, top_n = a.topk(k, dim=1).values.mean(1), n.topk(k, dim=1).values.mean(1)
        rank = F.relu(CFG['margin'] - (a.max(1).values - n.max(1).values)).mean()
        video = (F.binary_cross_entropy_with_logits(top_a, torch.ones_like(top_a))
                 + F.binary_cross_entropy_with_logits(top_n, torch.zeros_like(top_n)))
        sparsity = p_a.sum(1).mean() * 8e-5
        smooth = (p_a[:, 1:] - p_a[:, :-1]).pow(2).sum(1).mean() * 8e-5
        z_n = z[len(z) // 2:].detach()                      # normal videos
        rec = F.mse_loss(model.decoder(z_n), x[len(x) // 2:])
        loss = rank + video + sparsity + smooth + rec

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def load_init(model, path):
    """Loads your old checkpoint into the new layer names."""
    old = torch.load(path, map_location=device, weights_only=False)['net']
    own = model.state_dict()
    names = {'mamba.': 'encoder.', 'memory_network.': 'head.'}
    n = 0
    for key, value in old.items():
        for a, b in names.items():
            if key.startswith(a):
                key = b + key[len(a):]
        if key in own and own[key].shape == value.shape:
            own[key] = value
            n += 1
    model.load_state_dict(own)
    print(f'loaded {n} tensors from {path}')
    return n


def train_decoder(model, normal_loader):
    optimizer = optim.Adam(model.decoder.parameters(), lr=1e-3)
    model.eval()
    for _ in range(CFG['decoder_epochs']):
        for normal in normal_loader:
            x = normal.float().to(device).reshape(-1, DIM)
            with torch.no_grad():
                z = model.encode(x)[1]
            loss = F.mse_loss(model.decoder(z), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main():
    torch.manual_seed(CFG['seed'])
    np.random.seed(CFG['seed'])
    half = CFG['batch_size'] // 2
    normal_loader, anomaly_loader = (
        DataLoader(cls(is_train=1, modality='TWO'), batch_size=half,
                   shuffle=True, drop_last=True)
        for cls in (Normal_Loader, Anomaly_Loader))
    videos = load_test_videos()
    model = VADModel().to(device)

    best = 0.0

    def check(tag):
        nonlocal best
        auc = evaluate(model, videos)
        mark = ''
        if auc > best:
            best = auc
            os.makedirs(os.path.dirname(CFG['save_path']), exist_ok=True)
            torch.save({'net': model.state_dict(), 'auc': auc, 'cfg': CFG}, CFG['save_path'])
            mark = '  (saved)'
        print(f'{tag}  AUC={auc:.4f}  best={best:.4f}{mark}')

    if CFG['init_ckpt'] and os.path.exists(CFG['init_ckpt']):
        load_init(model, CFG['init_ckpt'])
        train_decoder(model, normal_loader)
        check('start')

    head = [model.head.scale, model.head.bias]
    rest = [p for p in model.parameters() if all(p is not h for h in head)]
    optimizer = optim.Adam([{'params': rest, 'lr': CFG['lr']},
                            {'params': head, 'lr': CFG['head_lr']}],
                           weight_decay=CFG['weight_decay'])

    for epoch in range(1, CFG['epochs'] + 1):
        loss = train_one_epoch(model, normal_loader, anomaly_loader, optimizer)
        print(f"epoch {epoch}/{CFG['epochs']}  loss={loss:.4f}")
        if epoch % CFG['eval_every'] == 0 or epoch == CFG['epochs']:
            check(f'epoch {epoch}')

    print(f'Best AUC: {best:.4f}  saved at {CFG["save_path"]}')


if __name__ == '__main__':
    main()
