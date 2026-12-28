import numpy as np
import torch


class AnomalyGate:
    """Frame score s_t, hard gate G_H(s_t) and step size alpha_t."""
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, err, dist):
        """Estimate variances, tau (p-th percentile) and lambda on warm-up frames."""
        self.var_e = err.var().item()
        self.var_d = dist.var().item()
        s = self.score(err, dist)
        self.tau = torch.quantile(s, self.cfg['percentile'] / 100.0).item()
        lam = self.cfg['lam']
        self.lam = lam if lam is not None else 1.0 / max(self.tau, self.cfg['eps'])
        print(f'  warm-up done: tau={self.tau:.4g}, lambda={self.lam:.4g}, '
              f'var_E={self.var_e:.4g}, var_D={self.var_d:.4g}')
        return s

    def score(self, err, dist):
        eps = self.cfg['eps']
        return err / (self.var_e + eps) + dist / (self.var_d + eps)

    def is_normal(self, s):
        return s < self.tau

    def alpha(self, s):
        return self.cfg['eta'] * np.exp(-self.lam * s)