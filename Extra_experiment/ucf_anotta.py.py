import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn import metrics
import numpy as np
import os
import copy
from dataset1 import Normal_Loader, Anomaly_Loader
import torch.nn.functional as F
from collections import deque


# ============================================================
# Dual Memory Network (unchanged)
# ============================================================
class DualMemoryNetwork(nn.Module):
    def __init__(self, input_size, memory_size=128):
        super(DualMemoryNetwork, self).__init__()
        self.primary_memory = nn.Parameter(torch.randn(memory_size, input_size) * 0.01)
        self.secondary_memory = nn.Parameter(torch.randn(memory_size, input_size) * 0.01)

    def forward(self, feature_vector):
        batch_size = feature_vector.size(0)
        primary_memory_expanded = self.primary_memory.unsqueeze(0).expand(batch_size, -1, -1)
        secondary_memory_expanded = self.secondary_memory.unsqueeze(0).expand(batch_size, -1, -1)
        primary_similarity = torch.norm(primary_memory_expanded - feature_vector.unsqueeze(1), dim=2)
        secondary_similarity = torch.norm(secondary_memory_expanded - feature_vector.unsqueeze(1), dim=2)
        return primary_similarity, secondary_similarity


# ============================================================
# MambaBlock (unchanged)
# ============================================================
class MambaBlock(nn.Module):
    def __init__(self, input_size, hidden_size, d_state=32, d_conv=4, dropout=0.25):
        super(MambaBlock, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.d_state = d_state
        self.d_conv = d_conv
        self.in_proj = nn.Linear(input_size, hidden_size * 2)
        self.out_proj = nn.Linear(hidden_size, input_size)
        self.ssm_proj = nn.Linear(hidden_size, d_state)
        self.A = nn.Parameter(torch.diag(torch.ones(d_state) * -1))
        self.B = nn.Parameter(torch.randn(d_state) * 0.01)
        self.C = nn.Parameter(torch.randn(d_state) * 0.01)
        self.D = nn.Parameter(torch.ones(hidden_size))
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=d_conv, padding=d_conv - 1, groups=hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        x = self.in_proj(x)
        x, gate = x.chunk(2, dim=-1)
        x_conv = x.transpose(1, 2)
        x_conv = self.conv(x_conv)[..., :seq_len]
        x_conv = x_conv.transpose(1, 2)
        x = self.act(x_conv)
        x_ssm = self.ssm_proj(x)
        h = torch.zeros(batch_size, self.d_state, device=x.device)
        ssm_out = []
        for t in range(seq_len):
            h = torch.einsum('ij,bj->bi', self.A, h) + (x_ssm[:, t, :] * self.B)
            y_t = torch.einsum('j,bj->b', self.C, h).unsqueeze(-1) * x[:, t, :] + self.D * x[:, t, :]
            ssm_out.append(y_t)
        ssm_out = torch.stack(ssm_out, dim=1)
        y = self.dropout(ssm_out * self.act(gate))
        y = self.out_proj(y)
        return y


# ============================================================
# CBAM1D (unchanged)
# ============================================================
class ChannelAttention1D(nn.Module):
    def __init__(self, in_channels, reduction_ratio=8, dropout=0.25):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch_size, channels, seq_len = x.size()
        avg_out = self.avg_pool(x).view(batch_size, channels)
        max_out = self.max_pool(x).view(batch_size, channels)
        avg_out = self.fc2(self.dropout(self.act(self.fc1(avg_out))))
        max_out = self.fc2(self.dropout(self.act(self.fc1(max_out))))
        out = self.sigmoid(avg_out + max_out).view(batch_size, channels, 1)
        return x * out


class SpatialAttention1D(nn.Module):
    def __init__(self, kernel_size=7, dropout=0.25):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.dropout(self.conv(out)))
        return x * out


class CBAM1D(nn.Module):
    def __init__(self, in_channels, reduction_ratio=8, kernel_size=7, dropout=0.25):
        super().__init__()
        self.channel_attention = ChannelAttention1D(in_channels, reduction_ratio, dropout)
        self.spatial_attention = SpatialAttention1D(kernel_size, dropout)
        self.norm = nn.LayerNorm(in_channels)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return x


# ============================================================
# CONFIG (change these lines to test ideas)
# ============================================================
CFG = dict(
    use_tta=True,
    warmup_n=320,        # N: warm-up frames (320 = first 10 videos)
    percentile=70,       # p: threshold tau = p-th percentile of warm-up scores
    eta=1e-5,            # base learning rate
    lam=None,            # lambda in exp(-lambda*s). None = 1/tau (keeps alpha_t from becoming 0)
    eps=1e-8,
    ema_m=0.999,         # EMA encoder momentum
    num_prototypes=64,   # K
    mu=0.99,             # normal prototype momentum
    rho_a=0.9,           # anomaly memory momentum
    rho=0.99,            # long-range feature EMA
    top_k=5,
    delta=1.0,           # push margin (normalized space)
    window=8,            # w
    alpha=1.0,           # weight of L_fp
    beta=0.5,            # weight of L_cs
    gamma=0.5,           # weight of L_dr
    lambda_t=0.1,
    lambda_m=0.1,
    lambda_p=0.5,
    rec_train_weight=1.0,  # trains the reconstruction decoder on normal frames
)


# ============================================================
# Reconstruction decoder: z_t -> reconstructed I3D feature
# ============================================================
class FeatureDecoder(nn.Module):
    def __init__(self, dim=2048, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, z):
        return self.net(z)


# ============================================================
# Scene-Adaptive Normal Memory Bank (normalized feature space)
# ============================================================
class SceneAdaptiveMemoryBank:
    def __init__(self, cfg):
        self.cfg = cfg
        self.normal = None     # M^n, (K, D)
        self.anomaly = None    # m_a, (D,)

    @torch.no_grad()
    def init_normal(self, z, iters=10):
        """Initialize K prototypes from warm-up features (k-means)."""
        z = F.normalize(z, dim=1)
        k = min(self.cfg['num_prototypes'], z.size(0))
        idx = torch.linspace(0, z.size(0) - 1, k, device=z.device).long()
        protos = z[idx].clone()
        for _ in range(iters):
            assign = torch.cdist(z, protos).argmin(dim=1)
            for j in range(k):
                mask = assign == j
                if mask.any():
                    protos[j] = F.normalize(z[mask].mean(0), dim=0)
        self.normal = protos

    def min_sq_dist(self, z):
        """min_i ||z_t - m_i||^2"""
        return torch.cdist(F.normalize(z, dim=1), self.normal).pow(2).min(dim=1).values

    def pull_loss(self, z):
        zn = F.normalize(z, dim=1)
        k = min(self.cfg['top_k'], self.normal.size(0))
        idx = torch.cdist(zn, self.normal).topk(k, largest=False).indices
        centroid = self.normal[idx].mean(dim=1)
        return (zn - centroid).pow(2).sum(dim=1).mean()

    def push_loss(self, z):
        if self.anomaly is None:
            return z.new_zeros(())
        dist = torch.norm(F.normalize(z, dim=1) - self.anomaly, dim=1)
        return F.relu(self.cfg['delta'] - dist).mean()

    @torch.no_grad()
    def update_normal(self, z):
        zn = F.normalize(z, dim=1)[0]
        k = torch.norm(self.normal - zn, dim=1).argmin()
        mu = self.cfg['mu']
        self.normal[k] = F.normalize(mu * self.normal[k] + (1 - mu) * zn, dim=0)

    @torch.no_grad()
    def update_anomaly(self, z):
        zn = F.normalize(z, dim=1)[0]
        if self.anomaly is None:          # first rejected frame
            self.anomaly = zn.clone()
            return
        r = self.cfg['rho_a']
        self.anomaly = F.normalize(r * self.anomaly + (1 - r) * zn, dim=0)


# ============================================================
# VAD_Model: Mamba encoder g_theta + DualMemory scoring head
# + reconstruction decoder
# ============================================================
class VAD_Model(nn.Module):
    def __init__(self, input_size=2048, num_classes=1, memory_size=128):
        super(VAD_Model, self).__init__()
        self.mamba = MambaBlock(input_size=input_size, hidden_size=input_size,
                                d_state=32, d_conv=4, dropout=0.25)
        self.memory_network = DualMemoryNetwork(input_size=input_size, memory_size=memory_size)
        self.fc = nn.Linear(input_size, num_classes)
        self.projection = nn.Linear(input_size, 128)
        self.decoder = FeatureDecoder(input_size)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.xavier_uniform_(self.projection.weight)

    def encode(self, x, encoder=None):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        return (encoder or self.mamba)(x)[:, -1, :]

    def score_head(self, z):
        primary, secondary = self.memory_network(z)
        return torch.min(primary, secondary).min(dim=1)[0]

    def forward(self, x):
        z = self.encode(x)
        return self.fc(z), self.score_head(z), self.projection(z), z


# ============================================================
# AnoTTA: AnomalyGate + TemporalAnchor + Memory Bank
# ============================================================
class AnoTTA:
    def __init__(self, model, cfg):
        self.model = model
        assert cfg['warmup_n'] > cfg['num_prototypes'], 'warmup_n must be larger than num_prototypes'
        self.cfg = cfg
        self.ema_encoder = copy.deepcopy(model.mamba).eval().requires_grad_(False)
        self.ema_decoder = copy.deepcopy(model.decoder).eval().requires_grad_(False)
        # plain SGD, so that theta <- theta - G * alpha_t * grad
        self.optimizer = optim.SGD(model.mamba.parameters(), lr=cfg['eta'])
        self.memory = SceneAdaptiveMemoryBank(cfg)
        self.warm_x = []
        self.ready = False
        self.z_bar = None
        self.n_seen = 0
        self.n_used = 0
        self.new_video()

    def new_video(self):
        """Temporal terms do not cross video boundaries."""
        self.prev_p, self.prev_g = None, False
        self.window = deque(maxlen=self.cfg['window'])

    @torch.no_grad()
    def recon_error(self, x):
        z = self.model.encode(x, self.ema_encoder)
        return (self.ema_decoder(z) - x).pow(2).mean(dim=1)

    @torch.no_grad()
    def finish_warmup(self):
        x = torch.cat(self.warm_x, dim=0)
        z = self.model.encode(x)
        self.memory.init_normal(z)
        err = self.recon_error(x)
        dist = self.memory.min_sq_dist(z)
        self.var_e = err.var().item()
        self.var_d = dist.var().item()
        s = self.combine(err, dist)
        self.tau = torch.quantile(s, self.cfg['percentile'] / 100.0).item()
        lam = self.cfg['lam']
        self.lam = lam if lam is not None else 1.0 / max(self.tau, self.cfg['eps'])
        normal = z[s < self.tau]
        self.z_bar = (normal if normal.size(0) > 0 else z).mean(0, keepdim=True)
        self.ready = True
        self.warm_x = []
        print(f'  warm-up done: tau={self.tau:.4g}, lambda={self.lam:.4g}, '
              f'var_E={self.var_e:.4g}, var_D={self.var_d:.4g}')

    def combine(self, err, dist):
        eps = self.cfg['eps']
        return err / (self.var_e + eps) + dist / (self.var_d + eps)

    def adapt_frame(self, x):
        """One online step for one frame x of shape (1, D)."""
        cfg = self.cfg
        with torch.enable_grad():
            z = self.model.encode(x)
            s = self.combine(self.recon_error(x), self.memory.min_sq_dist(z.detach())).item()
            gate = s < self.tau
            p = torch.sigmoid(self.model.score_head(z))
            self.n_seen += 1

            if gate:
                self.n_used += 1
                alpha_t = cfg['eta'] * np.exp(-self.lam * s)

                # long-range normal feature EMA
                self.z_bar = cfg['rho'] * self.z_bar + (1 - cfg['rho']) * z.detach()

                l_rec = F.mse_loss(self.model.decoder(z), x)

                l_fp = z.new_zeros(())
                if self.prev_g:
                    l_fp = (p - self.prev_p).pow(2).mean()

                win = torch.cat(list(self.window)[-(cfg['window'] - 1):] + [p]) \
                    if cfg['window'] > 1 else p
                l_cs = (win - win.mean()).pow(2).mean()

                l_dr = F.mse_loss(z, self.z_bar)

                l_temp = cfg['alpha'] * l_fp + cfg['beta'] * l_cs + cfg['gamma'] * l_dr
                l_mem = self.memory.pull_loss(z) + cfg['lambda_p'] * self.memory.push_loss(z)
                loss = l_rec + cfg['lambda_t'] * l_temp + cfg['lambda_m'] * l_mem

                for group in self.optimizer.param_groups:
                    group['lr'] = alpha_t
                self.model.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                self.update_ema_encoder()
                self.memory.update_normal(z.detach())
            else:
                self.memory.update_anomaly(z.detach())

        with torch.no_grad():
            p_new = torch.sigmoid(self.model.score_head(self.model.encode(x)))
        self.prev_p, self.prev_g = p_new, gate
        self.window.append(p_new)
        return p_new

    @torch.no_grad()
    def update_ema_encoder(self):
        m = self.cfg['ema_m']
        for e, q in zip(self.ema_encoder.parameters(), self.model.mamba.parameters()):
            e.mul_(m).add_(q, alpha=1 - m)

    def run_video(self, inputs):
        """Process frames in order. Returns one probability per frame."""
        self.new_video()
        scores = []
        for t in range(inputs.size(0)):
            x = inputs[t:t + 1]
            if self.ready:
                scores.append(self.adapt_frame(x))
                continue
            with torch.no_grad():          # warm-up: predict only
                scores.append(torch.sigmoid(self.model.score_head(self.model.encode(x))))
            self.warm_x.append(x)
            if len(self.warm_x) >= self.cfg['warmup_n']:
                self.finish_warmup()
        return torch.cat(scores).cpu().numpy()


# ============================================================
# Contrastive Loss (unchanged)
# ============================================================
def contrastive_loss(proj, batch_size, device, temperature=0.15):
    proj = F.normalize(proj, dim=1)
    mid = proj.size(0) // 2
    pos_pairs = proj[:mid]
    neg_pairs = proj[mid:]
    logits = torch.matmul(pos_pairs, neg_pairs.T) / temperature
    labels = torch.arange(min(mid, neg_pairs.size(0))).to(device)
    return F.cross_entropy(logits, labels)


# ============================================================
# MIL Loss (unchanged)
# ============================================================
def MIL(y_pred, batch_size, device, margin=2.0):
    loss = torch.tensor(0., device=device)
    sparsity = torch.tensor(0., device=device)
    smooth = torch.tensor(0., device=device)
    frames_per_bag = y_pred.size(0) // batch_size
    y_pred = y_pred.view(batch_size, frames_per_bag)
    for i in range(batch_size):
        mid_point = frames_per_bag // 2
        anomaly_index = torch.randperm(mid_point).to(device)
        normal_index = torch.randperm(mid_point).to(device)
        y_anomaly = y_pred[i, :mid_point][anomaly_index]
        y_normal = y_pred[i, mid_point:][normal_index]
        y_anomaly_max = torch.max(y_anomaly)
        y_normal_max = torch.max(y_normal)
        loss += F.relu(margin - (y_anomaly_max - y_normal_max))
        sparsity += torch.sum(y_anomaly) * 0.00008
        smooth += torch.sum(
            (y_pred[i, :frames_per_bag - 1] - y_pred[i, 1:frames_per_bag]) ** 2
        ) * 0.00008
    return (loss + sparsity + smooth) / batch_size


# ============================================================
# Focal Loss (unchanged)
# ============================================================
def focal_loss(y_pred, batch_size, device, gamma=2.5, alpha=0.25):
    y_true = torch.cat([
        torch.ones(batch_size * 32),
        torch.zeros(batch_size * 32)
    ]).to(device)
    y_pred = 0.8 * torch.sigmoid(y_pred) + 0.2 * torch.sigmoid(y_pred).mean() + 1e-7
    bce_loss = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none')
    pt = torch.exp(-bce_loss)
    fl = alpha * (1 - pt) ** gamma * bce_loss
    return fl.mean()


# ============================================================
# Anomaly Score Loss (unchanged)
# ============================================================
def anomaly_score_loss(anomaly_score, batch_size, device, margin=1.0):
    mid = anomaly_score.size(0) // 2
    anomaly_scores = anomaly_score[:mid]
    normal_scores = anomaly_score[mid:]
    diff = torch.mean(anomaly_scores) - torch.mean(normal_scores)
    return F.relu(margin - diff)


# ============================================================
# Training (unchanged + L_fp temporal auxiliary)
# ============================================================
def train(epoch, model, normal_train_loader, anomaly_train_loader,
          optimizer, criterion, device, replay_buffer=None):
    print('\nEpoch: %d' % epoch)
    model.train()
    train_loss = 0

    if epoch < 15:
        lr_scale = (epoch + 1) / 15.0
        for param_group in optimizer.param_groups:
            param_group['lr'] = 0.000510 + (0.001500 - 0.000510) * lr_scale
    print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

    for batch_idx, (normal_inputs, anomaly_inputs) in enumerate(
            zip(normal_train_loader, anomaly_train_loader)):
        noise = torch.randn_like(normal_inputs) * 0.07
        inputs = torch.cat([anomaly_inputs + noise, normal_inputs + noise], dim=1)
        batch_size = inputs.shape[0]
        inputs = inputs.view(-1, inputs.size(-1)).to(device)

        if replay_buffer and len(replay_buffer) > 0:
            num_samples = min(len(replay_buffer), batch_size)
            replay_samples = np.random.choice(len(replay_buffer), num_samples, replace=False)
            replay_inputs = []
            for idx in replay_samples:
                r_inputs = replay_buffer[idx][0]
                start = np.random.randint(0, max(1, r_inputs.size(0) - 32))
                chunk = r_inputs[start:start + 32].to(device)
                if chunk.size(0) < 32:
                    chunk = F.pad(chunk, (0, 0, 0, 32 - chunk.size(0)))
                replay_inputs.append(chunk)
            replay_inputs = torch.cat(replay_inputs, dim=0)
            if replay_inputs.size(0) < batch_size * 32:
                replay_inputs = F.pad(
                    replay_inputs, (0, 0, 0, batch_size * 32 - replay_inputs.size(0))
                )
            inputs = torch.cat([inputs, replay_inputs[:batch_size * 32]], dim=0)
            if inputs.size(0) > batch_size * 64:
                inputs = inputs[:batch_size * 64]

        outputs, anomaly_score, proj, features = model(inputs)

        mil_loss      = criterion(anomaly_score, batch_size, device)
        cl_loss       = contrastive_loss(proj, batch_size, device)
        fl_loss       = focal_loss(anomaly_score, batch_size, device)
        as_loss       = anomaly_score_loss(anomaly_score, batch_size, device)
        score_penalty = 0.00005 * anomaly_score.pow(2).mean()

        # Contribution 2: short-range temporal consistency during training
        temp_loss = torch.tensor(0., device=device)
        if features.size(0) > 1:
            temp_loss = F.mse_loss(
                F.normalize(features[1:], dim=1),
                F.normalize(features[:-1].detach(), dim=1)
            )

        # reconstruction decoder: normal frames only (second half of each bag pair)
        d = features.size(-1)
        z_normal = features.view(batch_size, -1, d)[:, 32:].reshape(-1, d).detach()
        x_normal = inputs.view(batch_size, -1, d)[:, 32:].reshape(-1, d)
        rec_loss = F.mse_loss(model.decoder(z_normal), x_normal)

        loss = (mil_loss + 1.0 * cl_loss + 1.0 * fl_loss +
                1.0 * as_loss + score_penalty + 0.05 * temp_loss +
                CFG['rec_train_weight'] * rec_loss)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()

        if replay_buffer is not None:
            replay_buffer.append((
                inputs[:batch_size * 64].detach().cpu(),
                anomaly_score[:batch_size * 64].detach().cpu()
            ))
            if len(replay_buffer) > 1000:
                replay_buffer.popleft()

    avg_loss = train_loss / len(normal_train_loader)
    print(f'Epoch: {epoch}, Loss: {avg_loss:.4f}, AUC: -')
    return avg_loss



# ============================================================
# Testing with full AnoTTA (Contributions 1 + 2 + 3)
# ============================================================
def test_abnormal(epoch, model, anomaly_test_loader, normal_test_loader, device):
    model.eval()
    global best_auc
    auc = 0

    # keep the source weights: adaptation must not leak into training
    source_state = copy.deepcopy(model.state_dict())
    tta = AnoTTA(model, CFG) if CFG['use_tta'] else None

    with torch.no_grad():
        for i, (data, data2) in enumerate(zip(anomaly_test_loader, normal_test_loader)):
            inputs, gts, frames = data
            inputs = inputs.view(-1, inputs.size(-1)).to(device)

            if tta:
                score = tta.run_video(inputs)
            else:
                score = torch.sigmoid(model(inputs)[1]).cpu().numpy()
            score_list = np.zeros(frames[0])
            step = np.round(np.linspace(0, frames[0] // 16, 33))
            for j in range(32):
                score_list[int(step[j]) * 16:int(step[j + 1]) * 16] = score[j % len(score)]
            gt_list = np.zeros(frames[0])
            for k in range(len(gts) // 2):
                s = max(0, gts[k * 2] - 1)
                e = min(gts[k * 2 + 1], frames[0])
                gt_list[s:e] = 1

            inputs2, gts2, frames2 = data2
            inputs2 = inputs2.view(-1, inputs.size(-1)).to(device)

            if tta:
                score2 = tta.run_video(inputs2)
            else:
                score2 = torch.sigmoid(model(inputs2)[1]).cpu().numpy()
            score_list2 = np.zeros(frames2[0])
            step2 = np.round(np.linspace(0, frames[0] // 16, 33))
            for kk in range(32):
                score_list2[int(step2[kk]) * 16:int(step2[kk + 1]) * 16] = score2[kk % len(score2)]
            gt_list2 = np.zeros(frames2[0])

            score_list3 = np.concatenate((score_list, score_list2), axis=0)
            gt_list3 = np.concatenate((gt_list, gt_list2), axis=0)
            fpr, tpr, _ = metrics.roc_curve(gt_list3, score_list3, pos_label=1)
            auc += metrics.auc(fpr, tpr)

        avg_auc = auc / 138
        print(f'Epoch: {epoch}, Loss: -, AUC: {avg_auc:.4f}, Best AUC: {max(best_auc, avg_auc):.4f}')
        if tta:
            print(f'  frames used for adaptation: {tta.n_used}/{tta.n_seen}')
        model.load_state_dict(source_state)
        state = {'net': model.state_dict()}
        if avg_auc > best_auc:
            print('Saving..')
            if not os.path.isdir('checkpoint'):
                os.mkdir('checkpoint')
            torch.save(state, './checkpoint/ckpt.pth')
            best_auc = avg_auc
            print(f'New best AUC: {best_auc:.4f}')
        if avg_auc >= 0.80:
            print('Saving high AUC checkpoint..')
            torch.save(state, f'./checkpoint/ckpt_auc_{avg_auc:.4f}.pth')
    return avg_auc


# ============================================================
# Main (unchanged)
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    modality       = 'TWO'
    input_dim      = 2048
    memory_size    = 128
    device         = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_auc       = 0
    patience       = 65
    patience_counter = 0

    normal_train_dataset  = Normal_Loader(is_train=1, modality=modality)
    normal_test_dataset   = Normal_Loader(is_train=0, modality=modality)
    anomaly_train_dataset = Anomaly_Loader(is_train=1, modality=modality)
    anomaly_test_dataset  = Anomaly_Loader(is_train=0, modality=modality)

    normal_train_loader  = DataLoader(normal_train_dataset,  batch_size=20, shuffle=True)
    normal_test_loader   = DataLoader(normal_test_dataset,   batch_size=1,  shuffle=True)
    anomaly_train_loader = DataLoader(anomaly_train_dataset, batch_size=20, shuffle=True)
    anomaly_test_loader  = DataLoader(anomaly_test_dataset,  batch_size=1,  shuffle=False)

    model     = VAD_Model(input_size=input_dim, memory_size=memory_size).to(device)
    optimizer = optim.Adagrad(model.parameters(), lr=0.0003, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[30, 60, 90], gamma=0.5
    )
    criterion     = MIL
    replay_buffer = deque(maxlen=1000)

    if os.path.exists('./checkpoint/ckpt_auc_0.8585.pth'):
        checkpoint = torch.load('./checkpoint/ckpt_auc_0.8585.pth', weights_only=False)
        state_dict = checkpoint['net']
        model_state_dict = model.state_dict()
        compatible = {k: v for k, v in state_dict.items()
                      if k in model_state_dict and v.shape == model_state_dict[k].shape}
        model_state_dict.update(compatible)
        model.load_state_dict(model_state_dict)
        best_auc = 0.8585
        print("Loaded compatible checkpoint weights with AUC 0.8585")
    elif os.path.exists('./checkpoint/ckpt_auc_0.8569.pth'):
        checkpoint = torch.load('./checkpoint/ckpt_auc_0.8569.pth', weights_only=False)
        state_dict = checkpoint['net']
        model_state_dict = model.state_dict()
        compatible = {k: v for k, v in state_dict.items()
                      if k in model_state_dict and v.shape == model_state_dict[k].shape}
        model_state_dict.update(compatible)
        model.load_state_dict(model_state_dict)
        best_auc = 0.8569
        print("Loaded compatible checkpoint weights with AUC 0.8569")

    for epoch in range(100):
        train_loss = train(epoch, model, normal_train_loader, anomaly_train_loader,
                           optimizer, criterion, device, replay_buffer)
        prev_best = best_auc
        auc = test_abnormal(epoch, model, anomaly_test_loader, normal_test_loader, device)
        if auc > prev_best:
            best_auc = auc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping triggered after {epoch + 1} epochs.')
                break
        scheduler.step()

    print(f'Final best AUC: {best_auc:.4f}')
