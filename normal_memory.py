import torch
import torch.nn.functional as F


# ============================================================
# Scene-Adaptive Normal Memory Bank (z_t is already L2-normalized by g_theta)
# ============================================================
class SceneAdaptiveMemoryBank:
    def __init__(self, cfg):
        self.cfg = cfg
        self.normal = None     # M^n, (K, D)
        self.anomaly = None    # m_a, (D,)

    @torch.no_grad()
    def init_normal(self, z, iters=10):
        """Initialize K prototypes from warm-up features (k-means)."""
        k = min(self.cfg['num_prototypes'], z.size(0))
        idx = torch.linspace(0, z.size(0) - 1, k, device=z.device).long()
        protos = z[idx].clone()
        for _ in range(iters):
            assign = torch.cdist(z, protos).argmin(dim=1)
            for j in range(k):
                mask = assign == j
                if mask.any():
                    protos[j] = z[mask].mean(0)
        self.normal = protos

    def min_sq_dist(self, z):
        """min_i ||z_t - m_i||^2"""
        return torch.cdist(z, self.normal).pow(2).min(dim=1).values

    def pull_loss(self, z):
        k = min(self.cfg['top_k'], self.normal.size(0))
        idx = torch.cdist(z, self.normal).topk(k, largest=False).indices
        centroid = self.normal[idx].mean(dim=1)
        return (z - centroid).pow(2).sum(dim=1).mean()

    def push_loss(self, z):
        if self.anomaly is None:
            return z.new_zeros(())
        dist = torch.norm(z - self.anomaly, dim=1)
        return F.relu(self.cfg['delta'] - dist).mean()

    @torch.no_grad()
    def update_normal(self, z):
        zn = z[0]
        k = torch.norm(self.normal - zn, dim=1).argmin()
        mu = self.cfg['mu']
        self.normal[k] = mu * self.normal[k] + (1 - mu) * zn

    @torch.no_grad()
    def update_anomaly(self, z):
        zn = z[0]
        if self.anomaly is None:          # first rejected frame
            self.anomaly = zn.clone()
            return
        r = self.cfg['rho_a']
        self.anomaly = r * self.anomaly + (1 - r) * zn