 
 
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

from dataset_xd import Normal_Loader_XD, Anomaly_Loader_XD, XDViolence_Loader

# ============================================================
# CONFIG (change these lines to test ideas)
# ============================================================
DATA_PATH = 'C:/Users/khanm/Desktop/lab_project/DMN/xd_vio/'

CFG = dict(
    # run control
    seed=42,
    init_ckpt=None,      # path of a saved .pth to load, or None
    save_path='./checkpoint_xd/best.pth',
    eval_every=5,        # test every N epochs (testing XD is slow)
    # source training
    feature_dim=1024, hidden=512, segments=32,
    batch_size=32, epochs=50, lr=1e-4, weight_decay=1e-3,
    # AnomalyGate
    warmup_n=320,        # N: warm-up segments
    percentile=70,       # p: tau = p-th percentile of warm-up scores
    eta=1e-5,            # base learning rate
    lam=None,            # lambda; None = 1/tau
    eps=1e-8,
    ema_m=0.999,         # EMA encoder momentum
    # TemporalAnchor
    window=8, rho=0.99,
    alpha=1.0, beta=0.5, gamma=0.5,    # L_fp, L_cs, L_dr
    # normal memory
    num_prototypes=64, mu=0.99, rho_a=0.9, top_k=5, delta=1.0,
    lambda_t=0.01, lambda_m=0.01, lambda_p=0.05,
)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# Model: encoder g_theta, anomaly head h_theta, decoder
# ============================================================
class VADModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg['feature_dim'], cfg['hidden']
        self.encoder = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.6))
        self.head = nn.Linear(h, 1)
        self.decoder = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def encode(self, x, encoder=None):
        return F.normalize((encoder or self.encoder)(x), dim=-1)     # z_t

    def predict(self, z):
        return self.head(z).squeeze(-1)                              # logit


# ============================================================
# 1) AnomalyGate
# ============================================================
class AnomalyGate:
    def __init__(self, cfg):
        self.cfg = cfg

    def score(self, err, dist):                      # s_t
        eps = self.cfg['eps']
        return err / (self.var_e + eps) + dist / (self.var_d + eps)

    def fit(self, err, dist):                        # warm-up statistics
        self.var_e, self.var_d = err.var().item(), dist.var().item()
        s = self.score(err, dist)
        self.tau = torch.quantile(s, self.cfg['percentile'] / 100.0).item()
        lam = self.cfg['lam']
        self.lam = lam if lam is not None else 1.0 / max(self.tau, self.cfg['eps'])
        return s

    def is_normal(self, s):                          # G_H
        return s < self.tau

    def alpha(self, s):                              # alpha_t
        return self.cfg['eta'] * np.exp(-self.lam * s)


# ============================================================
# 2) TemporalAnchor
# ============================================================
class TemporalAnchor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.z_bar = None
        self.prev_p, self.prev_g = None, False
        self.window = deque(maxlen=cfg['window'])

    def loss(self, z, p):                            # normal frames only
        cfg = self.cfg
        self.z_bar = cfg['rho'] * self.z_bar + (1 - cfg['rho']) * z.detach()
        l_fp = (p - self.prev_p).pow(2).mean() if self.prev_g else z.new_zeros(())
        past = list(self.window)[-(cfg['window'] - 1):] if cfg['window'] > 1 else []
        win = torch.cat(past + [p])
        l_cs = (win - win.mean()).pow(2).mean()
        l_dr = F.mse_loss(z, self.z_bar)
        return cfg['alpha'] * l_fp + cfg['beta'] * l_cs + cfg['gamma'] * l_dr

    def remember(self, p, gate):
        self.prev_p, self.prev_g = p, gate
        self.window.append(p)


# ============================================================
# 3) Scene-Adaptive Normal Memory
# ============================================================
class NormalMemory:
    def __init__(self, cfg):
        self.cfg = cfg
        self.normal = None     # M^n
        self.anomaly = None    # m_a

    @torch.no_grad()
    def init_normal(self, z, iters=10):              # k-means on warm-up
        k = self.cfg['num_prototypes']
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
        idx = torch.cdist(z, self.normal).topk(self.cfg['top_k'], largest=False).indices
        pull = (z - self.normal[idx].mean(dim=1)).pow(2).sum(dim=1).mean()
        push = z.new_zeros(())
        if self.anomaly is not None:
            push = F.relu(self.cfg['delta'] - torch.norm(z - self.anomaly, dim=1)).mean()
        return pull + self.cfg['lambda_p'] * push

    @torch.no_grad()
    def update(self, z, is_normal):
        z = z[0]
        if is_normal:
            k = torch.norm(self.normal - z, dim=1).argmin()
            mu = self.cfg['mu']
            self.normal[k] = mu * self.normal[k] + (1 - mu) * z
        elif self.anomaly is None:                   # first rejected frame
            self.anomaly = z.clone()
        else:
            r = self.cfg['rho_a']
            self.anomaly = r * self.anomaly + (1 - r) * z


# ============================================================
# Online test-time adaptation
# ============================================================
class AnoTTA:
    def __init__(self, model, cfg):
        assert cfg['warmup_n'] > cfg['num_prototypes'] >= cfg['top_k']
        self.cfg = cfg
        self.model = model.eval()
        self.ema_encoder = copy.deepcopy(model.encoder).requires_grad_(False)
        self.ema_decoder = copy.deepcopy(model.decoder).requires_grad_(False)
        self.optimizer = optim.SGD(model.parameters(), lr=cfg['eta'])
        self.gate, self.anchor = AnomalyGate(cfg), TemporalAnchor(cfg)
        self.memory = NormalMemory(cfg)
        self.warm_x, self.ready = [], False
        self.n_seen = self.n_used = 0

    @torch.no_grad()
    def recon_error(self, x):                        # E(x_t; theta_EMA)
        z = self.model.encode(x, self.ema_encoder)
        return (self.ema_decoder(z) - x).pow(2).mean(dim=1)

    @torch.no_grad()
    def finish_warmup(self):
        x = torch.cat(self.warm_x)
        z = self.model.encode(x)
        self.memory.init_normal(z)
        s = self.gate.fit(self.recon_error(x), self.memory.min_sq_dist(z))
        normal = z[self.gate.is_normal(s)]
        self.anchor.z_bar = (normal if len(normal) else z).mean(0, keepdim=True)
        self.ready, self.warm_x = True, []
        print(f'  warm-up done: tau={self.gate.tau:.4g}, lambda={self.gate.lam:.4g}')

    @torch.no_grad()
    def update_ema(self):
        m = self.cfg['ema_m']
        for ema, net in ((self.ema_encoder, self.model.encoder),
                         (self.ema_decoder, self.model.decoder)):
            for e, p in zip(ema.parameters(), net.parameters()):
                e.mul_(m).add_(p, alpha=1 - m)

    def adapt(self, x):                              # one frame, shape (1, D)
        cfg = self.cfg
        z = self.model.encode(x)
        s = self.gate.score(self.recon_error(x), self.memory.min_sq_dist(z.detach())).item()
        gate = self.gate.is_normal(s)
        self.n_seen += 1
        if gate:
            self.n_used += 1
            p = torch.sigmoid(self.model.predict(z))
            l_total = (F.mse_loss(self.model.decoder(z), x)
                       + cfg['lambda_t'] * self.anchor.loss(z, p)
                       + cfg['lambda_m'] * self.memory.loss(z))
            for group in self.optimizer.param_groups:
                group['lr'] = self.gate.alpha(s)
            self.optimizer.zero_grad(set_to_none=True)
            l_total.backward()
            self.optimizer.step()
            self.update_ema()
        self.memory.update(z.detach(), gate)
        with torch.no_grad():
            p = torch.sigmoid(self.model.predict(self.model.encode(x)))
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
                scores.append(torch.sigmoid(self.model.predict(self.model.encode(frame))))
            self.warm_x.append(frame)
            if len(self.warm_x) >= self.cfg['warmup_n']:
                self.finish_warmup()
        return torch.cat(scores).cpu().numpy()


# ============================================================
# Source training: MIL + reconstruction of normal features
# ============================================================
def to_segments(batch):
    """Videos of any length -> (B, 32, D)."""
    out = []
    for x in batch:
        x = torch.as_tensor(x).float()
        out.append(F.adaptive_avg_pool1d(x.T.unsqueeze(0), CFG['segments'])[0].T)
    return torch.stack(out)


def train_source(model, on_epoch_end):
    cfg = CFG
    loaders = [DataLoader(cls(is_train=1, path=DATA_PATH, augment=False),
                          batch_size=cfg['batch_size'], shuffle=True,
                          collate_fn=to_segments, drop_last=True)
               for cls in (Anomaly_Loader_XD, Normal_Loader_XD)]
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'],
                           weight_decay=cfg['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)

    for epoch in range(cfg['epochs']):
        model.train()
        losses = []
        for anomaly, normal in zip(*loaders):
            anomaly, normal = anomaly.to(device), normal.to(device)
            logit_a = model.predict(model.encode(anomaly))      # (B, 32)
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
        print(f"epoch {epoch + 1}/{cfg['epochs']}  loss={np.mean(losses):.4f}")
        if (epoch + 1) % cfg['eval_every'] == 0 or epoch + 1 == cfg['epochs']:
            on_epoch_end(f'epoch {epoch + 1}')


# ============================================================
# Test
# ============================================================
def evaluate(source):
    model = copy.deepcopy(source).eval()      # adaptation never changes the source model
    tta = AnoTTA(model, CFG)
    order = torch.Generator().manual_seed(CFG['seed'])    # same label-free order every time
    loader = DataLoader(XDViolence_Loader(is_train=0, path=DATA_PATH, augment=False),
                        batch_size=1, shuffle=True, generator=order)
    video_s, video_y, frame_s, frame_y = [], [], [], []

    for features, labels, num_frames in loader:
        x = features.float().to(device).reshape(-1, CFG['feature_dim'])
        s = tta.run_video(x)
        y = labels.reshape(-1).numpy()
        video_s.append(s.max())
        video_y.append(float(y.sum() > 0))

        n = int(num_frames.reshape(-1)[0])
        if len(y) == n:                       # frame labels are available
            frame_s.append(s[np.arange(n) * len(s) // n])
            frame_y.append(y > 0)

    if len(frame_s) == len(video_s):
        return 'AUC', roc_auc_score(np.concatenate(frame_y), np.concatenate(frame_s))
    return 'video-level AUC', roc_auc_score(video_y, video_s)    # no frame labels


def main():
    torch.manual_seed(CFG['seed'])
    np.random.seed(CFG['seed'])
    print(f'Device: {device}')
    model = VADModel(CFG).to(device)
    if CFG['init_ckpt']:
        model.load_state_dict(torch.load(CFG['init_ckpt'], map_location=device))
        print(f"loaded {CFG['init_ckpt']}")
    os.makedirs(os.path.dirname(CFG['save_path']) or '.', exist_ok=True)
    best = 0.0

    def check(tag):
        nonlocal best
        name, auc = evaluate(model)
        mark = ''
        if auc > best:
            best, mark = auc, '  (saved)'
            torch.save(model.state_dict(), CFG['save_path'])
        print(f'{tag}  {name}={auc:.4f}  best={best:.4f}{mark}')

    if CFG['epochs'] == 0:                    # test only
        check('test')
    else:
        train_source(model, check)
    print(f"Best AUC: {best:.4f}  saved at {CFG['save_path']}")


if __name__ == '__main__':
    main()
