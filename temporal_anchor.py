from collections import deque

import torch
import torch.nn.functional as F


class TemporalAnchor:
    """Short (L_fp), medium (L_cs) and long-range (L_dr) consistency."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.z_bar = None
        # one continuous stream {x_t}: no reset between videos
        self.prev_p, self.prev_g = None, False
        self.window = deque(maxlen=self.cfg['window'])

    def init_long_range(self, z):
        self.z_bar = z.mean(0, keepdim=True).detach()

    def loss(self, z, p):
        """Call only for frames that pass the gate."""
        cfg = self.cfg
        self.z_bar = cfg['rho'] * self.z_bar + (1 - cfg['rho']) * z.detach()

        l_fp = z.new_zeros(())
        if self.prev_g:
            l_fp = (p - self.prev_p).pow(2).mean()

        win = torch.cat(list(self.window)[-(cfg['window'] - 1):] + [p]) \
            if cfg['window'] > 1 else p
        l_cs = (win - win.mean()).pow(2).mean()

        l_dr = F.mse_loss(z, self.z_bar)
        return cfg['alpha'] * l_fp + cfg['beta'] * l_cs + cfg['gamma'] * l_dr

    def remember(self, p, gate):
        self.prev_p, self.prev_g = p, gate
        self.window.append(p)
