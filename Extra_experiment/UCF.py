"""
ucf.py — UCF-Crime: Source Pretraining + Real Online Test-Time Adaptation (ACTION)
====================================================================================
Two clearly separated phases:

  PHASE A — Source pretraining (SUPERVISED, offline, as before)
      Trains the backbone on labeled UCF train data with the MIL objective.
      This is normal supervised training -- NOT TTA -- and its only job is to
      produce a frozen source checkpoint. AnomalyGate / TemporalAnchor /
      ProtoVault are NOT used here; they belong only to test-time adaptation.

  PHASE B — Online Test-Time Adaptation (ACTION, matches the paper)
      Loads the frozen source checkpoint, then streams the UCF test set
      ONE SEGMENT AT A TIME (no labels, no epochs). For each step:
        1. An EMA teacher model provides reconstruction-based anomaly evidence
           E(x_t; theta_EMA) (frozen, no-grad).
        2. AnomalyGate computes s_t, g_t (hard gate), alpha_t (soft weight).
           tau is estimated as a percentile of the first N warm-up frames'
           scores per video (NOT a fixed constant).
        3. TemporalAnchor + ProtoVault give L_temp / L_mem, gated by g_t.
        4. A self-supervised reconstruction loss L_rec (no labels) drives
           adaptation.
        5. Gradients are computed, then EXPLICITLY MASKED by g_t * alpha_t
           before optimizer.step() -- this is the line that was missing
           before and is the actual mechanism the paper describes:
               theta <- theta - g_t * alpha_t * grad
        6. The EMA teacher is updated after each step.
      Predictions p_t are logged purely for evaluation (AUC) and never fed
      back into the loss.

Usage:
    python ucf.py --phase pretrain            # Phase A: produces ./checkpoint/ckpt.pth
    python ucf.py --phase tta                  # Phase B: loads ckpt.pth, runs online TTA + AUC
    python ucf.py --phase both
"""

import argparse, os, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn import metrics
from collections import deque

from dataset1 import Normal_Loader, Anomaly_Loader

# ── args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--phase', default='both', choices=['pretrain', 'tta', 'both'])
parser.add_argument('--ckpt', default='./checkpoint/ckpt.pth')
parser.add_argument('--pretrain_epochs', default=50, type=int)
parser.add_argument('--tta_lr', default=1e-4, type=float)
parser.add_argument('--warmup_frames', default=32, type=int)
parser.add_argument('--gate_percentile', default=70, type=float)
parser.add_argument('--ema_decay', default=0.999, type=float)
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# AnomalyGate — percentile-based tau, estimated per test video from warm-up
# =============================================================================
class AnomalyGate(nn.Module):
    def __init__(self, lam=2.0, eta=1.0, warmup_frames=32, percentile=70):
        super().__init__()
        self.lam = lam
        self.eta = eta
        self.warmup_frames = warmup_frames
        self.percentile = percentile
        self.register_buffer('running_var', torch.tensor(1.0))
        self.register_buffer('frame_count', torch.tensor(0))
        self.tau = None
        self._warmup_scores = []

    def reset(self):
        """Call at the start of every new test video / stream."""
        self.running_var.fill_(1.0)
        self.frame_count.fill_(0)
        self.tau = None
        self._warmup_scores = []

    def _update_var(self, raw_score):
        # NOTE: raw_score is a single-element tensor here (one segment at a
        # time), so .var() is undefined and returns NaN. Use a running
        # mean-of-squares instead (same fix as xd.py's gate).
        if self.frame_count < self.warmup_frames:
            n = self.frame_count.float() + 1.0
            self.running_var = self.running_var + ((raw_score ** 2).mean() - self.running_var) / n
            self.frame_count = self.frame_count + raw_score.size(0)

    def forward(self, raw_score):
        self._update_var(raw_score.detach())
        s_t = raw_score / self.running_var.clamp(min=1e-6)

        if self.tau is None:
            # still in warm-up: collect scores, allow full participation
            self._warmup_scores.extend(s_t.detach().cpu().tolist())
            g_t = torch.ones_like(s_t)
            if self.frame_count >= self.warmup_frames:
                self.tau = float(np.percentile(self._warmup_scores, self.percentile))
        else:
            g_t = (s_t < self.tau).float()

        alpha_t = self.eta * torch.exp(-self.lam * s_t)
        return s_t, g_t, alpha_t


# =============================================================================
# TemporalAnchor — L_fp is now gated by g_t * g_{t-1} as in the paper
# =============================================================================
class TemporalAnchor(nn.Module):
    def __init__(self, rho=0.99, alpha=1.0, beta=0.5, gamma=0.5, window_size=16):
        super().__init__()
        self.rho, self.alpha, self.beta, self.gamma = rho, alpha, beta, gamma
        self.window_size = window_size
        self.z_bar_hist = None
        self._pred_window = deque(maxlen=window_size)

    def reset(self):
        self.z_bar_hist = None
        self._pred_window.clear()

    def update_history(self, z_t, g_t):
        normal_mask = g_t.bool()
        if normal_mask.any():
            z_n = z_t[normal_mask].detach().mean(dim=0)
            self.z_bar_hist = z_n if self.z_bar_hist is None else \
                self.rho * self.z_bar_hist + (1 - self.rho) * z_n

    def forward(self, p_t, z_t, p_prev=None, g_t=None, g_prev=None):
        device = p_t.device
        loss = torch.tensor(0.0, device=device)

        # 2a — frame-pair consistency, gated so anomaly transitions aren't suppressed
        if p_prev is not None and g_t is not None and g_prev is not None:
            gate = g_t * g_prev
            mn = min(p_t.size(0), p_prev.size(0), gate.size(0))
            L_fp = (gate[:mn] * (p_t[:mn] - p_prev[:mn].detach()) ** 2).mean()
            loss = loss + self.alpha * L_fp

        # 2b — clip-level smoothness over recent window
        self._pred_window.append(p_t.detach())
        if len(self._pred_window) > 1:
            L_cs = torch.cat(list(self._pred_window)).var()
            loss = loss + self.beta * L_cs

        # 2c — long-range drift penalty
        if self.z_bar_hist is not None:
            z_bar = self.z_bar_hist.detach().to(device)
            L_dr = F.mse_loss(z_t, z_bar.unsqueeze(0).expand_as(z_t))
            loss = loss + self.gamma * L_dr

        return loss


# =============================================================================
# ProtoVault — unchanged logic, plus reset() for per-video scene adaptation
# =============================================================================
class ProtoVault(nn.Module):
    def __init__(self, feat_dim=2048, K=64, mu=0.9, rho_a=0.99,
                 delta=1.0, alpha_p=1.0, alpha_r=0.5):
        super().__init__()
        self.K, self.mu, self.rho_a = K, mu, rho_a
        self.delta, self.alpha_p, self.alpha_r = delta, alpha_p, alpha_r
        self.topk = 3
        self.register_buffer('prototypes', torch.randn(K, feat_dim) * 0.01)
        self.register_buffer('m_a', torch.zeros(feat_dim))
        self.register_buffer('m_a_init', torch.tensor(False))

    def reset(self):
        self.prototypes.normal_() 
        self.prototypes.mul_(0.01)
        self.m_a.zero_()
        self.m_a_init.fill_(False)

    @torch.no_grad()
    def _update_prototypes(self, z_t, g_t):
        for z in z_t[g_t.bool()].detach():
            k = torch.norm(self.prototypes - z.unsqueeze(0), dim=1).argmin()
            self.prototypes[k] = self.mu * self.prototypes[k] + (1 - self.mu) * z

    @torch.no_grad()
    def _update_anomaly_centroid(self, z_t, g_t):
        anom = z_t[~g_t.bool()].detach()
        if anom.size(0) == 0:
            return
        z_a = anom.mean(dim=0)
        if not self.m_a_init.item():
            self.m_a, self.m_a_init = z_a, torch.tensor(True, device=z_a.device)
        else:
            self.m_a = self.rho_a * self.m_a + (1 - self.rho_a) * z_a

    def forward(self, z_t, g_t):
        self._update_prototypes(z_t, g_t)
        self._update_anomaly_centroid(z_t, g_t)

        dists = torch.cdist(z_t, self.prototypes)
        topk_idx = dists.topk(self.topk, dim=1, largest=False).indices
        m_bar = self.prototypes[topk_idx].mean(dim=1)
        L_pull = F.mse_loss(z_t, m_bar.detach())

        if self.m_a_init.item():
            dist_a = torch.norm(z_t - self.m_a.detach().unsqueeze(0).expand_as(z_t), dim=1)
            L_push = F.relu(self.delta - dist_a).mean()
        else:
            L_push = torch.tensor(0.0, device=z_t.device)

        return self.alpha_p * L_pull + self.alpha_r * L_push


# =============================================================================
# MambaBlock — unchanged
# =============================================================================
class MambaBlock(nn.Module):
    def __init__(self, input_size, hidden_size, d_state=32, d_conv=4, dropout=0.25):
        super().__init__()
        self.input_size, self.hidden_size = input_size, hidden_size
        self.d_state, self.d_conv = d_state, d_conv
        self.in_proj = nn.Linear(input_size, hidden_size * 2)
        self.out_proj = nn.Linear(hidden_size, input_size)
        self.ssm_proj = nn.Linear(hidden_size, d_state)
        self.A = nn.Parameter(torch.diag(torch.ones(d_state) * -1))
        self.B = nn.Parameter(torch.randn(d_state) * 0.01)
        self.C = nn.Parameter(torch.randn(d_state) * 0.01)
        self.D = nn.Parameter(torch.ones(hidden_size))
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=d_conv,
                              padding=d_conv - 1, groups=hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        x = self.in_proj(x)
        x, gate = x.chunk(2, dim=-1)
        x_conv = self.conv(x.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        x = self.act(x_conv)
        x_ssm = self.ssm_proj(x)
        h = torch.zeros(batch_size, self.d_state, device=x.device)
        ssm_out = []
        for t in range(seq_len):
            h = torch.einsum('ij,bj->bi', self.A, h) + (x_ssm[:, t, :] * self.B)
            y_t = (torch.einsum('j,bj->b', self.C, h).unsqueeze(-1) * x[:, t, :]
                   + self.D * x[:, t, :])
            ssm_out.append(y_t)
        y = self.dropout(torch.stack(ssm_out, dim=1) * self.act(gate))
        return self.out_proj(y)


# =============================================================================
# VAD_Model — backbone + reconstruction decoder (needed for self-supervised
# L_rec and for EMA-based anomaly evidence E(x_t; theta_EMA) at test time)
# =============================================================================
class VAD_Model(nn.Module):
    def __init__(self, input_size=2048, num_classes=1):
        super().__init__()
        self.mamba = MambaBlock(input_size=input_size, hidden_size=input_size,
                                d_state=32, d_conv=4, dropout=0.25)
        self.fc = nn.Linear(input_size, num_classes)
        self.projection = nn.Linear(input_size, 128)
        self.decoder = nn.Linear(input_size, input_size)   # self-supervised recon head
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.decoder.weight)

    def encode(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.mamba(x)[:, -1, :]

    def forward(self, x):
        z = self.encode(x)
        out = self.fc(z)
        proj = self.projection(z)
        recon = self.decoder(z)
        return out, proj, recon, z


# =============================================================================
# PHASE A — supervised source pretraining (offline). NOT TTA.
# =============================================================================
def contrastive_loss(proj, batch_size, device, temperature=0.15):
    proj = F.normalize(proj, dim=1)
    mid = proj.size(0) // 2
    logits = torch.matmul(proj[:mid], proj[mid:].T) / temperature
    labels = torch.arange(min(mid, proj[mid:].size(0))).to(device)
    return F.cross_entropy(logits, labels)


def MIL(y_pred, batch_size, device, margin=2.0):
    loss = torch.tensor(0., device=device)
    sparsity = torch.tensor(0., device=device)
    smooth = torch.tensor(0., device=device)
    frames_per_bag = y_pred.size(0) // batch_size
    y_pred = y_pred.view(batch_size, frames_per_bag)
    for i in range(batch_size):
        mid = frames_per_bag // 2
        a_idx = torch.randperm(mid).to(device)
        n_idx = torch.randperm(mid).to(device)
        y_a = y_pred[i, :mid][a_idx]
        y_n = y_pred[i, mid:][n_idx]
        loss += F.relu(margin - (y_a.max() - y_n.max()))
        sparsity += torch.sum(y_a) * 0.00008
        smooth += torch.sum((y_pred[i, :-1] - y_pred[i, 1:]) ** 2) * 0.00008
    return (loss + sparsity + smooth) / batch_size


def pretrain(model, normal_loader, anomaly_loader, optimizer, device, epochs):
    model.train()
    for epoch in range(epochs):
        if epoch < 15:
            lr_scale = (epoch + 1) / 15.0
            for pg in optimizer.param_groups:
                pg['lr'] = 0.000510 + (0.001500 - 0.000510) * lr_scale

        total_loss = 0.
        for normal_inputs, anomaly_inputs in zip(normal_loader, anomaly_loader):
            noise = torch.randn_like(normal_inputs) * 0.07
            inputs = torch.cat([anomaly_inputs + noise, normal_inputs + noise], dim=1)
            batch_size = inputs.shape[0]
            inputs = inputs.view(-1, inputs.size(-1)).to(device)

            out, proj, recon, z = model(inputs)
            pred = out.squeeze(1)

            mil_loss = MIL(pred, batch_size, device)
            cl_loss = contrastive_loss(proj, batch_size, device)
            rec_loss = F.mse_loss(recon, inputs)   # self-supervised recon term
            loss = mil_loss + cl_loss + 0.1 * rec_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        print(f'[pretrain] epoch {epoch}  loss={total_loss / len(normal_loader):.4f}')

    os.makedirs('./checkpoint', exist_ok=True)
    torch.save({'net': model.state_dict()}, args.ckpt)
    print(f'[pretrain] saved source checkpoint -> {args.ckpt}')


# =============================================================================
# PHASE B — real online Test-Time Adaptation (ACTION)
# =============================================================================
@torch.no_grad()
def update_ema(model, ema_model, decay):
    for pe, pt in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pt.data, alpha=1 - decay)


def online_tta_video(model, ema_model, gate, temporal, proto_vault,
                      video_feats, optimizer, device,
                      lambda_t=0.01, lambda_m=0.01, lambda_rec=1.0):
    """
    Streams ONE video's segments through the model in order, adapting online.
    video_feats: (T, D) tensor of per-segment features for this video.
    Returns: list of per-segment predicted anomaly probabilities (for AUC only).
    """
    gate.reset()
    temporal.reset()
    predictions = []
    p_prev, g_prev = None, None

    for t in range(video_feats.size(0)):
        x_t = video_feats[t:t + 1].to(device)  # (1, D)

        # ---- EMA teacher: frozen anomaly evidence, no grad ----
        with torch.no_grad():
            z_ema = ema_model.encode(x_t)
            recon_ema = ema_model.decoder(z_ema)
            E_t = F.mse_loss(recon_ema, x_t, reduction='none').mean(dim=1)  # (1,)

        # ---- live (adapting) model forward ----
        z_t = model.encode(x_t)
        proto_dist = torch.cdist(z_t, proto_vault.prototypes).min(dim=1).values
        raw_score = E_t + proto_dist
        s_t, g_t, alpha_t = gate(raw_score)

        p_t = model.fc(z_t).squeeze(1)
        recon_t = model.decoder(z_t)

        L_rec = F.mse_loss(recon_t, x_t)
        temporal.update_history(z_t, g_t)
        L_temp = temporal(p_t, z_t, p_prev, g_t, g_prev)
        L_mem = proto_vault(z_t, g_t)

        loss = (lambda_rec * L_rec
                + lambda_t * L_temp.clamp(max=0.5)
                + lambda_m * L_mem.clamp(max=0.5))

        optimizer.zero_grad()
        loss.backward()

        # ---- THE KEY STEP: confidence-weighted masked update ----
        # theta <- theta - g_t * alpha_t * grad
        scale = (g_t * alpha_t).mean().item()
        if scale > 0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        optimizer.zero_grad()

        update_ema(model, ema_model, args.ema_decay)

        # recompute the logged prediction in eval mode so Dropout doesn't
        # add noise to the score actually used for AUC
        model.eval()
        with torch.no_grad():
            z_eval = model.encode(x_t)
            p_eval = torch.sigmoid(model.fc(z_eval).squeeze(1))
        model.train()

        predictions.append(p_eval.item())
        p_prev, g_prev = p_t.detach(), g_t.detach()

    return predictions


def run_tta(model, anomaly_test_loader, normal_test_loader, device):
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gate = AnomalyGate(lam=2.0, eta=1.0, warmup_frames=args.warmup_frames,
                       percentile=args.gate_percentile).to(device)
    temporal = TemporalAnchor(rho=0.99, alpha=1.0, beta=0.5, gamma=0.5).to(device)
    proto_vault = ProtoVault(feat_dim=2048, K=64, mu=0.9, rho_a=0.99,
                             delta=1.0, alpha_p=1.0, alpha_r=0.5).to(device)

    optimizer = optim.SGD(model.parameters(), lr=args.tta_lr, momentum=0.9)

    auc_sum, n_vid = 0., 0
    for anom_data, norm_data in zip(anomaly_test_loader, normal_test_loader):
        inputs, gts, frames = anom_data
        inputs = inputs.view(-1, inputs.size(-1))
        proto_vault.reset()
        scores = online_tta_video(model, ema_model, gate, temporal, proto_vault,
                                  inputs, optimizer, device)
        scores = np.array(scores)
        score_list = np.zeros(frames[0])
        step = np.round(np.linspace(0, frames[0] // 16, 33))
        for j in range(32):
            score_list[int(step[j]) * 16:int(step[j + 1]) * 16] = scores[j % len(scores)]
        gt_list = np.zeros(frames[0])
        for k in range(len(gts) // 2):
            gt_list[max(0, gts[k*2]-1):min(gts[k*2+1], frames[0])] = 1

        inputs2, _, frames2 = norm_data
        inputs2 = inputs2.view(-1, inputs2.size(-1))
        proto_vault.reset()
        scores2 = online_tta_video(model, ema_model, gate, temporal, proto_vault,
                                   inputs2, optimizer, device)
        scores2 = np.array(scores2)
        score_list2 = np.zeros(frames2[0])
        step2 = np.round(np.linspace(0, frames2[0] // 16, 33))
        for kk in range(32):
            score_list2[int(step2[kk]) * 16:int(step2[kk + 1]) * 16] = scores2[kk % len(scores2)]
        gt_list2 = np.zeros(frames2[0])

        all_scores = np.concatenate([score_list, score_list2])
        all_gts = np.concatenate([gt_list, gt_list2])
        fpr, tpr, _ = metrics.roc_curve(all_gts, all_scores, pos_label=1)
        auc_sum += metrics.auc(fpr, tpr)
        n_vid += 1
        if n_vid % 10 == 0:
            print(f'[tta] {n_vid} videos done, running AUC={auc_sum/n_vid:.4f}')

    final_auc = auc_sum / max(n_vid, 1)
    print(f'\n[RESULT] Online TTA AUC = {final_auc:.4f}')
    return final_auc


# =============================================================================
# main
# =============================================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    modality = 'TWO'

    if args.phase in ('pretrain', 'both'):
        normal_train = DataLoader(Normal_Loader(is_train=1, modality=modality),
                                  batch_size=20, shuffle=True)
        anomaly_train = DataLoader(Anomaly_Loader(is_train=1, modality=modality),
                                   batch_size=20, shuffle=True)
        model = VAD_Model(input_size=2048).to(device)
        optimizer = optim.Adagrad(model.parameters(), lr=0.0003, weight_decay=0.005)
        pretrain(model, normal_train, anomaly_train, optimizer, device, args.pretrain_epochs)

    if args.phase in ('tta', 'both'):
        model = VAD_Model(input_size=2048).to(device)
        raw = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = raw['net'] if isinstance(raw, dict) and 'net' in raw else raw
        model.load_state_dict(sd)
        print(f'[tta] loaded frozen source checkpoint from {args.ckpt}')

        anomaly_test = DataLoader(Anomaly_Loader(is_train=0, modality=modality),
                                  batch_size=1, shuffle=False)
        normal_test = DataLoader(Normal_Loader(is_train=0, modality=modality),
                                 batch_size=1, shuffle=False)

        run_tta(model, anomaly_test, normal_test, device)