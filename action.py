"""
ACTION: Anomaly-Aware Test-Time Adaptation (the method only).
"""
import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ============================================================
# Downstream VAD network (I3D backbone stays fixed):
# feature encoder g_theta, reconstruction branch, temporal projection head h_theta
# ============================================================
class VADModel(nn.Module):
    def __init__(self, d, cfg):
        super().__init__()
        h = cfg['hidden']
        self.encoder = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(cfg['dropout']))
        self.head = nn.Linear(h, 1)
        self.decoder = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

    def encode(self, x, encoder=None):
        return F.normalize((encoder or self.encoder)(x), dim=-1)     # z_t

    def predict(self, z):
        return self.head(z).squeeze(-1)                              # logit


# ============================================================
# 1) AnomalyGate
#    s_t = E/(var_E+eps) + D/(var_D+eps),  G_H = [s_t < tau],
#    alpha_t = eta * exp(-lambda * s_t)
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
#    L_temp = alpha*L_fp + beta*L_cs + gamma*L_dr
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
# 3) Scene-Adaptive Normal Memory Bank
#    L_mem = L_pull + lambda_p * L_push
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
# Online test-time adaptation (Algorithm 1)
# ============================================================
class ACTION:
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

    def adapt(self, x):                              # one step, x: (1, D)
        cfg = self.cfg
        # Step 1: confidence estimation
        z = self.model.encode(x)
        s = self.gate.score(self.recon_error(x), self.memory.min_sq_dist(z.detach())).item()
        gate = self.gate.is_normal(s)
        self.n_seen += 1

        if gate:
            self.n_used += 1
            p = torch.sigmoid(self.model.predict(z))
            # Step 2: temporal consistency
            l_temp = self.anchor.loss(z, p)
        # Step 3: memory update (no gradients): m_k if normal, else m_a
        self.memory.update(z.detach(), gate)

        if gate:
            # Step 4: theta <- theta - alpha_t * grad(L_total)
            l_total = (F.mse_loss(self.model.decoder(z), x)
                       + cfg['lambda_t'] * l_temp
                       + cfg['lambda_m'] * self.memory.loss(z))
            for group in self.optimizer.param_groups:
                group['lr'] = self.gate.alpha(s)
            self.optimizer.zero_grad(set_to_none=True)
            l_total.backward()
            self.optimizer.step()
            self.update_ema()

        with torch.no_grad():                        # prediction for this step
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
