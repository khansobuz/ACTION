"""
xd.py — XD-Violence: Source Pretraining + Real Online Test-Time Adaptation (ACTION)
====================================================================================
Same two-phase convention as ucf.py / st.py.

  PHASE A — Source pretraining (SUPERVISED, offline)
      Trains MILClassifier on labeled XD train data (BCE + a temporal
      consistency auxiliary term). SceneAdaptiveMemoryBank and AnomalyGate
      are NOT used here -- they are test-time-only mechanisms.

  PHASE B — Online Test-Time Adaptation (ACTION)
      Loads the frozen source checkpoint, then streams the test set ONE
      VIDEO AT A TIME, in order, with no labels:
        1. An EMA teacher model (frozen, no-grad) scores each video --
           this is the anomaly evidence used for gating, decoupled from
           the live model being optimized (avoids self-reinforcing drift
           that a live-model-only entropy signal would risk).
        2. AnomalyGate computes s_t / g_t / alpha_t. tau is estimated as a
           percentile of the first N warm-up videos' EMA scores (NOT a
           fixed constant like the old ANOMALY_THRESHOLD=0.5).
        3. Live model computes entropy-minimization loss (self-supervised,
           standard TTA objective) + temporal consistency + memory-bank
           anchor loss on its OWN forward pass.
        4. Gradients are computed, then explicitly MASKED by g_t * alpha_t
           before optimizer.step() -- previously the code only did a hard
           skip/no-skip; now it's the full confidence-weighted rule:
               theta <- theta - g_t * alpha_t * grad
        5. EMA teacher updated after every video. Memory bank persists and
           evolves continuously across the stream (this is the intended
           "scene-adaptive" behavior for a continuous unlabeled stream).
      Predictions are logged only for AUC/AP evaluation, never fed back
      into the loss.

Usage:
    python xd.py --phase pretrain
    python xd.py --phase tta
    python xd.py --phase both
"""

import argparse, os, copy, json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm
import torch.nn.functional as F

from dataset_xd import Normal_Loader_XD, Anomaly_Loader_XD, XDViolence_Loader

# ==================== SETTINGS ====================
parser = argparse.ArgumentParser(description='XD-Violence: pretrain + online TTA (ACTION)')
parser.add_argument('--phase', default='both', choices=['pretrain', 'tta', 'both'])
parser.add_argument('--data_path', default='C:/Users/khanm/Desktop/lab_project/DMN/xd_vio/')
parser.add_argument('--feature_dim', default=1024, type=int)
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--epochs', default=100, type=int)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--save_dir', default='./checkpoints')
parser.add_argument('--ckpt', default='./checkpoints/best_model.pth')
parser.add_argument('--use_cbam', default=True, type=bool)
parser.add_argument('--use_replay_buffer', default=True, type=bool)
parser.add_argument('--replay_buffer_size', default=500, type=int)
# TTA settings
parser.add_argument('--tta_lr', default=1e-5, type=float)
parser.add_argument('--warmup_videos', default=20, type=int)
parser.add_argument('--gate_percentile', default=70, type=float)
parser.add_argument('--ema_decay', default=0.999, type=float)
parser.add_argument('--temporal_weight', default=0.1, type=float)
parser.add_argument('--memory_weight', default=0.1, type=float)
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# SceneAdaptiveMemoryBank — TTA-only, persists/evolves across the
# continuous unlabeled test stream (not reset per video -- there is no
# labeled scene boundary to reset on, so it drifts online as intended).
# ============================================================
class SceneAdaptiveMemoryBank(nn.Module):
    def __init__(self, feature_dim=512, bank_size=256, momentum=0.995):
        super().__init__()
        self.bank_size = bank_size
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.register_buffer('memory', F.normalize(torch.randn(bank_size, feature_dim), dim=1))
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long))
        self.register_buffer('is_initialized', torch.zeros(1, dtype=torch.bool))

    @torch.no_grad()
    def update(self, normal_features):
        if normal_features.size(0) == 0:
            return
        features = F.normalize(normal_features.detach(), dim=1)
        batch_size = features.size(0)
        ptr = int(self.ptr)
        slots = min(batch_size, self.bank_size)
        indices = torch.arange(ptr, ptr + slots) % self.bank_size
        if not self.is_initialized:
            self.memory[indices] = features[:slots]
            self.is_initialized[0] = True
        else:
            self.memory[indices] = (
                self.momentum * self.memory[indices] +
                (1 - self.momentum) * features[:slots]
            )
        self.memory[indices] = F.normalize(self.memory[indices], dim=1)
        self.ptr[0] = (ptr + slots) % self.bank_size

    def compute_normality_score(self, features):
        features_norm = F.normalize(features, dim=1)
        memory_norm = F.normalize(self.memory, dim=1)
        similarity = torch.matmul(features_norm, memory_norm.T)
        topk = min(10, self.bank_size)
        topk_sim = similarity.topk(topk, dim=1)[0]
        return topk_sim.mean(dim=1)

    def bank_anchor_loss(self, normal_features):
        if normal_features.size(0) == 0:
            return torch.tensor(0., device=normal_features.device)
        normality_score = self.compute_normality_score(normal_features)
        return (1.0 - normality_score).mean()


# ============================================================
# Temporal consistency — usable both as a training aux loss and TTA loss
# ============================================================
def temporal_consistency_loss(all_features):
    if all_features.size(1) < 2:
        return torch.tensor(0., device=all_features.device)
    f_t = all_features[:, :-1, :]
    f_t1 = all_features[:, 1:, :]
    consistency = F.mse_loss(f_t, f_t1.detach())
    if all_features.size(1) > 2:
        delta1 = all_features[:, 1:-1, :] - all_features[:, :-2, :]
        delta2 = all_features[:, 2:, :] - all_features[:, 1:-1, :]
        smoothness = F.mse_loss(delta1, delta2.detach())
        return consistency + 0.5 * smoothness
    return consistency


# ============================================================
# MambaBlock — unchanged
# ============================================================
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=8, expand=1.5):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=3,
                                padding=1, groups=self.d_inner)
        self.activation = nn.SiLU()

    def forward(self, x):
        x_proj = self.activation(self.in_proj(x))
        x_conv = self.conv1d(x_proj.transpose(1, 2)).transpose(1, 2)
        x_conv = self.activation(x_conv)
        return self.out_proj(x_conv)


# ============================================================
# CBAM — unchanged
# ============================================================
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_t = x.transpose(1, 2)
        avg_out = self.fc(self.avg_pool(x_t).squeeze(-1))
        max_out = self.fc(self.max_pool(x_t).squeeze(-1))
        out = self.sigmoid(avg_out + max_out).unsqueeze(1)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_t = x.transpose(1, 2)
        avg_out = torch.mean(x_t, dim=1, keepdim=True)
        max_out, _ = torch.max(x_t, dim=1, keepdim=True)
        out = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * out.transpose(1, 2)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=8, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        return self.spatial_attention(x)


# ============================================================
# ReplayBuffer — pretrain-only, unchanged
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity=500):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, features, label):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (features.cpu(), label)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        if len(self.buffer) == 0:
            return None, None
        batch_size = min(batch_size, len(self.buffer))
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        features_list, labels_list = [], []
        for idx in indices:
            feat, label = self.buffer[idx]
            features_list.append(feat)
            labels_list.append(label)
        return features_list, labels_list

    def __len__(self):
        return len(self.buffer)


# ============================================================
# MILClassifier — memory bank kept as a submodule but never touched
# during pretraining forward; only used explicitly in the TTA loop.
# ============================================================
class MILClassifier(nn.Module):
    def __init__(self, input_dim=1024, use_cbam=True, bank_size=256):
        super().__init__()
        self.use_cbam = use_cbam
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.6),
        )
        self.mamba_block = MambaBlock(d_model=512, d_state=8)
        if self.use_cbam:
            self.cbam = CBAM(channels=512, reduction=8, kernel_size=7)
        self.scene_memory = SceneAdaptiveMemoryBank(feature_dim=512, bank_size=bank_size)
        self.attention = nn.Sequential(nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1))
        self.classifier = nn.Sequential(
            nn.Linear(512, 32), nn.ReLU(), nn.Dropout(0.6),
            nn.Linear(32, 1), nn.Sigmoid()
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        batch_size, seq_len = x.size(0), x.size(1)

        x_flat = x.view(-1, x.size(-1))
        features = self.feature_extractor(x_flat).view(batch_size, seq_len, -1)

        all_features = features + self.mamba_block(features)
        if self.use_cbam:
            all_features = all_features + self.cbam(all_features)

        attention_weights = torch.softmax(self.attention(all_features), dim=1)
        weighted_features = (all_features * attention_weights).sum(dim=1)

        output = self.classifier(weighted_features)
        return output, attention_weights, all_features, weighted_features


# ============================================================
# AnomalyGate — TTA-only. tau estimated as a percentile of the first
# `warmup_videos` EMA-teacher scores, replacing the fixed threshold.
# ============================================================
class AnomalyGate:
    def __init__(self, lam=2.0, eta=1.0, warmup_videos=20, percentile=70):
        self.lam, self.eta = lam, eta
        self.warmup_videos = warmup_videos
        self.percentile = percentile
        self.running_var = 1.0
        self.n_seen = 0
        self.tau = None
        self._warmup_scores = []

    def __call__(self, raw_score):
        """raw_score: python float (EMA-teacher anomaly evidence for one video)."""
        self.n_seen += 1
        n = self.n_seen
        self.running_var = self.running_var + ((raw_score ** 2) - self.running_var) / n
        s_t = raw_score / max(self.running_var, 1e-6) ** 0.5

        if self.tau is None:
            self._warmup_scores.append(s_t)
            g_t = 1.0
            if self.n_seen >= self.warmup_videos:
                self.tau = float(np.percentile(self._warmup_scores, self.percentile))
        else:
            g_t = 1.0 if s_t < self.tau else 0.0

        alpha_t = self.eta * float(np.exp(-self.lam * s_t))
        return s_t, g_t, alpha_t


# ============================================================
# custom_collate_fn — unchanged
# ============================================================
def custom_collate_fn(batch):
    max_len = max([item.shape[0] for item in batch])
    feat_dim = batch[0].shape[1]
    padded_batch = []
    for item in batch:
        seq_len = item.shape[0]
        if seq_len < max_len:
            padding = torch.zeros(max_len - seq_len, feat_dim)
            padded_batch.append(torch.cat([item, padding], dim=0))
        else:
            padded_batch.append(item)
    return torch.stack(padded_batch)


# ============================================================
# PHASE A — supervised pretraining. NOT TTA. Memory bank / gate unused.
# ============================================================
def train_epoch(model, normal_loader, anomaly_loader, optimizer, device,
                replay_buffer_normal=None, replay_buffer_anomaly=None, use_replay=False):
    model.train()
    total_loss = 0
    num_batches = min(len(normal_loader), len(anomaly_loader))
    normal_iter, anomaly_iter = iter(normal_loader), iter(anomaly_loader)
    pbar = tqdm(range(num_batches), desc="Training")

    for _ in pbar:
        try:
            normal_features = next(normal_iter).to(device)
            anomaly_features = next(anomaly_iter).to(device)
        except StopIteration:
            break

        batch_size = normal_features.size(0)
        normal_scores, _, normal_all_feat, _ = model(normal_features)
        anomaly_scores, _, anomaly_all_feat, _ = model(anomaly_features)

        normal_labels = torch.zeros(batch_size, 1).to(device)
        anomaly_labels = torch.ones(batch_size, 1).to(device)

        if use_replay and replay_buffer_normal is not None:
            for i in range(batch_size):
                if normal_scores[i].item() > 0.5:
                    replay_buffer_normal.push(normal_features[i], 0)
            for i in range(batch_size):
                if anomaly_scores[i].item() < 0.5:
                    replay_buffer_anomaly.push(anomaly_features[i], 1)

        loss_normal = F.binary_cross_entropy(normal_scores, normal_labels)
        loss_anomaly = F.binary_cross_entropy(anomaly_scores, anomaly_labels)
        temp_loss = (temporal_consistency_loss(normal_all_feat) +
                    temporal_consistency_loss(anomaly_all_feat)) * 0.5
        loss = loss_normal + loss_anomaly + 0.05 * temp_loss

        if use_replay and len(replay_buffer_normal) > 0 and len(replay_buffer_anomaly) > 0:
            replay_bs = min(8, batch_size // 2)
            rn_feats, _ = replay_buffer_normal.sample(replay_bs)
            ra_feats, _ = replay_buffer_anomaly.sample(replay_bs)
            if rn_feats and ra_feats:
                def pad(feat_list):
                    ml = max(f.shape[0] for f in feat_list)
                    return torch.stack([
                        torch.cat([f, torch.zeros(ml - f.shape[0], f.shape[1])], dim=0)
                        if f.shape[0] < ml else f for f in feat_list])
                rn = pad(rn_feats).to(device)
                ra = pad(ra_feats).to(device)
                rn_scores, _, _, _ = model(rn)
                ra_scores, _, _, _ = model(ra)
                rn_labels = torch.zeros(rn.size(0), 1).to(device)
                ra_labels = torch.ones(ra.size(0), 1).to(device)
                loss = loss + 0.5 * (F.binary_cross_entropy(rn_scores, rn_labels) +
                                     F.binary_cross_entropy(ra_scores, ra_labels))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / num_batches


# ============================================================
# PHASE B — real online Test-Time Adaptation
# ============================================================
@torch.no_grad()
def update_ema(model, ema_model, decay):
    for pe, pt in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pt.data, alpha=1 - decay)


def online_tta_video(model, ema_model, gate, optimizer, features, device,
                     temporal_weight, memory_weight):
    """
    One video = one online adaptation step.
    features: (1, T, D) padded video features.
    Returns: predicted video-level anomaly score (float, for AUC/AP only).
    """
    features = features.to(device)

    # ---- EMA teacher: frozen anomaly evidence, decoupled from live model ----
    with torch.no_grad():
        ema_out, _, _, _ = ema_model(features)
        raw_score = ema_out.squeeze().item()

    s_t, g_t, alpha_t = gate(raw_score)

    # ---- live (adapting) model forward ----
    model.train()
    output, attention_weights, all_features, weighted_features = model(features)

    # entropy minimization -- standard self-supervised TTA objective,
    # gated by confidence rather than a hard skip/no-skip cutoff
    prob = output.clamp(1e-7, 1 - 1e-7)
    entropy_loss = -(prob * torch.log(prob) + (1 - prob) * torch.log(1 - prob)).mean()

    temp_loss = temporal_consistency_loss(all_features)
    mem_loss = model.scene_memory.bank_anchor_loss(weighted_features)

    total_loss = entropy_loss + temporal_weight * temp_loss + memory_weight * mem_loss

    optimizer.zero_grad()
    total_loss.backward()

    # ---- confidence-weighted masked update: theta <- theta - g*alpha*grad ----
    scale = g_t * alpha_t
    if scale > 0:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
    optimizer.zero_grad()

    # memory bank updated with live-model normal-confidence features only
    if g_t > 0:
        model.scene_memory.update(weighted_features.detach())

    update_ema(model, ema_model, args.ema_decay)

    model.eval()
    with torch.no_grad():
        final_out, _, _, _ = model(features)
    return final_out.squeeze().item()


def run_tta(model, test_loader, device):
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    gate = AnomalyGate(lam=2.0, eta=1.0, warmup_videos=args.warmup_videos,
                       percentile=args.gate_percentile)

    tta_params = [p for n, p in model.named_parameters() if 'norm' in n or 'bn' in n]
    if len(tta_params) == 0:
        tta_params = list(model.attention.parameters())
    optimizer = optim.Adam(tta_params, lr=args.tta_lr, betas=(0.9, 0.999))

    all_scores, all_labels = [], []
    n_vid = 0
    for features, labels, num_frames in tqdm(test_loader, desc="Online TTA"):
        video_score = online_tta_video(model, ema_model, gate, optimizer, features,
                                       device, args.temporal_weight, args.memory_weight)
        video_label = 1.0 if labels.sum().item() > 0 else 0.0
        all_scores.append(video_score)
        all_labels.append(video_label)
        n_vid += 1
        if n_vid % 20 == 0:
            running_auc = roc_auc_score(all_labels, all_scores) if len(set(all_labels)) > 1 else float('nan')
            print(f'[tta] {n_vid} videos, running AUC={running_auc:.4f}')

    all_scores, all_labels = np.array(all_scores), np.array(all_labels)
    final_auc = roc_auc_score(all_labels, all_scores)
    final_ap = average_precision_score(all_labels, all_scores)
    print(f'\n[RESULT] Online TTA AUC = {final_auc:.4f}  AP = {final_ap:.4f}')
    return final_auc, final_ap


# ============================================================
# main
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Using device: {device}")

    if args.phase in ('pretrain', 'both'):
        print("\n=== Loading Training Data ===")
        normal_train = Normal_Loader_XD(is_train=1, path=args.data_path, augment=False)
        anomaly_train = Anomaly_Loader_XD(is_train=1, path=args.data_path, augment=False)

        normal_train_loader = DataLoader(normal_train, batch_size=args.batch_size, shuffle=True,
                                         num_workers=4, collate_fn=custom_collate_fn, drop_last=True)
        anomaly_train_loader = DataLoader(anomaly_train, batch_size=args.batch_size, shuffle=True,
                                          num_workers=4, collate_fn=custom_collate_fn, drop_last=True)

        model = MILClassifier(input_dim=args.feature_dim, use_cbam=args.use_cbam, bank_size=256).to(device)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        replay_buffer_normal = ReplayBuffer(args.replay_buffer_size) if args.use_replay_buffer else None
        replay_buffer_anomaly = ReplayBuffer(args.replay_buffer_size) if args.use_replay_buffer else None

        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)

        print("\n=== Starting Supervised Pretraining (Phase A -- NOT TTA) ===")
        for epoch in range(args.epochs):
            print(f"\nEpoch [{epoch+1}/{args.epochs}]")
            train_loss = train_epoch(model, normal_train_loader, anomaly_train_loader,
                                     optimizer, device, replay_buffer_normal,
                                     replay_buffer_anomaly, args.use_replay_buffer)
            print(f"Train Loss: {train_loss:.4f}")
            scheduler.step()
            print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")

        torch.save({'model_state_dict': model.state_dict()}, args.ckpt)
        print(f"\n[pretrain] saved source checkpoint -> {args.ckpt}")

    if args.phase in ('tta', 'both'):
        print("\n=== Loading Testing Data ===")
        test_dataset = XDViolence_Loader(is_train=0, path=args.data_path, augment=False)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

        model = MILClassifier(input_dim=args.feature_dim, use_cbam=args.use_cbam, bank_size=256).to(device)
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(sd)
        print(f"[tta] loaded frozen source checkpoint from {args.ckpt}")

        final_auc, final_ap = run_tta(model, test_loader, device)

        results = {'final_auc': float(final_auc), 'final_ap': float(final_ap)}
        with open(os.path.join(args.save_dir, 'tta_results.json'), 'w') as f:
            json.dump(results, f, indent=4)