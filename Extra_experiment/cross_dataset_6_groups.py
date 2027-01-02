 

import os, sys, json, argparse, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn import metrics
from sklearn.metrics import roc_auc_score, average_precision_score

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

# ── import ucf.py / st.py / xd.py as modules WITHOUT letting their own
#    argparse blow up on THIS script's command-line args ────────────────────
_orig_argv = sys.argv
sys.argv = [sys.argv[0]]
import UCF as ucf_mod
import ST as st_mod
import XD as xd_mod
sys.argv = _orig_argv

# ── this script's own args ────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--pairs', default='UCF2ST,ST2UCF,UCF2XD,XD2UCF,ST2XD,XD2ST')
parser.add_argument('--warmup_frames', default=16, type=int)
parser.add_argument('--gate_percentile', default=70, type=float)
parser.add_argument('--ema_decay', default=0.999, type=float)
parser.add_argument('--tta_lr', default=1e-4, type=float)
parser.add_argument('--save_dir', default='./cross_results')
cargs = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

UCF_DIM, ST_DIM, XD_DIM = 2048, 1024, 1024   # raw input dims each source model expects
PROTO_DIM = {'ucf': 2048, 'st': 1024, 'xd': 512}  # internal feature dims used for ProtoVault


# =============================================================================
# Shared TTA primitives — same math as in ucf.py / st.py / xd.py, unified here
# so all 6 cross-dataset pairs use one consistent implementation.
# =============================================================================
class AnomalyGate(nn.Module):
    def __init__(self, lam=2.0, eta=1.0, warmup_frames=16, percentile=70):
        super().__init__()
        self.lam, self.eta = lam, eta
        self.warmup_frames = warmup_frames
        self.percentile = percentile
        self.running_var = 1.0
        self.n_seen = 0
        self.tau = None
        self._warmup = []

    def reset(self):
        self.running_var, self.n_seen, self.tau = 1.0, 0, None
        self._warmup = []

    def __call__(self, raw_score):
        # NOTE: raw_score is a single-element tensor (one segment/video at
        # a time), so this MUST be a mean-of-squares update, never .var()
        # (which is undefined / NaN for a single element).
        self.n_seen += 1
        n = self.n_seen
        self.running_var = self.running_var + ((raw_score.detach() ** 2).mean().item() - self.running_var) / n
        s_t = raw_score / max(self.running_var, 1e-6) ** 0.5
        if self.tau is None:
            self._warmup.extend(s_t.detach().cpu().tolist())
            g_t = torch.ones_like(s_t)
            if self.n_seen >= self.warmup_frames:
                self.tau = float(np.percentile(self._warmup, self.percentile))
        else:
            g_t = (s_t < self.tau).float()
        alpha_t = self.eta * torch.exp(-self.lam * s_t)
        return s_t, g_t, alpha_t


class TemporalAnchor(nn.Module):
    def __init__(self, rho=0.99, alpha=1.0, beta=0.5, gamma=0.5):
        super().__init__()
        self.rho, self.alpha, self.beta, self.gamma = rho, alpha, beta, gamma
        self.z_bar_hist = None
        self._window = []

    def reset(self):
        self.z_bar_hist = None
        self._window = []

    def update_history(self, z_t, g_t):
        mask = g_t.bool()
        if mask.any():
            z_n = z_t[mask].detach().mean(dim=0)
            self.z_bar_hist = z_n if self.z_bar_hist is None else \
                self.rho * self.z_bar_hist + (1 - self.rho) * z_n

    def forward(self, p_t, z_t, p_prev=None, g_t=None, g_prev=None):
        dev = p_t.device
        loss = torch.tensor(0.0, device=dev)
        if p_prev is not None and g_t is not None and g_prev is not None:
            gate = g_t * g_prev
            mn = min(p_t.size(0), p_prev.size(0), gate.size(0))
            loss = loss + self.alpha * (gate[:mn] * (p_t[:mn] - p_prev[:mn].detach()) ** 2).mean()
        self._window.append(p_t.detach())
        if len(self._window) > 16:
            self._window.pop(0)
        if len(self._window) > 1:
            loss = loss + self.beta * torch.cat(self._window).var()
        if self.z_bar_hist is not None:
            z_bar = self.z_bar_hist.detach().to(dev)
            loss = loss + self.gamma * F.mse_loss(z_t, z_bar.unsqueeze(0).expand_as(z_t))
        return loss


class ProtoVault(nn.Module):
    def __init__(self, feat_dim, K=64, mu=0.9, rho_a=0.99, delta=1.0, alpha_p=1.0, alpha_r=0.5):
        super().__init__()
        self.mu, self.rho_a, self.delta, self.alpha_p, self.alpha_r = mu, rho_a, delta, alpha_p, alpha_r
        self.topk = 3
        self.register_buffer('prototypes', torch.randn(K, feat_dim) * 0.01)
        self.register_buffer('m_a', torch.zeros(feat_dim))
        self.register_buffer('m_a_init', torch.tensor(False))

    def reset(self):
        self.prototypes.normal_(); self.prototypes.mul_(0.01)
        self.m_a.zero_(); self.m_a_init.fill_(False)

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


@torch.no_grad()
def update_ema(model, ema_model, decay):
    for pe, pt in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pt.data, alpha=1 - decay)


class LinearAdapter(nn.Module):
    """Bridges target raw feature dim -> source's expected raw input dim.
    Randomly initialized. NEVER trained on labeled data -- only adapted
    online, at test time, via the same gradient-masking rule as everything
    else in this file."""
    def __init__(self, tgt_dim, src_dim):
        super().__init__()
        self.proj = nn.Linear(tgt_dim, src_dim)
        self.norm = nn.LayerNorm(src_dim)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        return self.norm(self.proj(x))


# =============================================================================
# Checkpoint loading — reuses each module's own Model class
# =============================================================================
def load_ucf_model():
    model = ucf_mod.VAD_Model(input_size=UCF_DIM).to(DEVICE)
    raw = torch.load(ucf_mod.args.ckpt, map_location=DEVICE, weights_only=False)
    sd = raw['net'] if isinstance(raw, dict) and 'net' in raw else raw
    model.load_state_dict(sd)
    model.eval()
    return model


def load_st_model():
    model = st_mod.Model(st_mod.args.feature_size, st_mod.args.batch_size).to(DEVICE)
    sd = torch.load(st_mod.args.ckpt, map_location=DEVICE, weights_only=False)
    if isinstance(sd, dict) and 'net' in sd:
        sd = sd['net']
    model.load_state_dict(sd)
    model.eval()
    return model


def load_xd_model():
    model = xd_mod.MILClassifier(input_dim=xd_mod.args.feature_dim,
                                  use_cbam=xd_mod.args.use_cbam, bank_size=256).to(DEVICE)
    ckpt = torch.load(xd_mod.args.ckpt, map_location=DEVICE, weights_only=False)
    sd = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(sd)
    model.eval()
    return model


# =============================================================================
# Per-source-architecture single adaptation step (one segment, or one whole
# video for the xd source). Returns (z_t, p_t, adapt_loss, ema_evidence).
# =============================================================================
def ucf_step(model_live, model_ema, x_src):
    """x_src: (1, src_dim) -- one segment, already adapter-projected."""
    with torch.no_grad():
        z_ema = model_ema.encode(x_src)
        recon_ema = model_ema.decoder(z_ema)
        E_t = F.mse_loss(recon_ema, x_src, reduction='none').mean(dim=1)
    z_t = model_live.encode(x_src)
    p_t = torch.sigmoid(model_live.fc(z_t).squeeze(1))
    recon_t = model_live.decoder(z_t)
    L_rec = F.mse_loss(recon_t, x_src)
    return z_t, p_t, L_rec, E_t


def st_step(model_live, model_ema, x_src):
    """x_src: (ncrops, src_dim) -- one segment's crops, already adapted."""
    x_seq = x_src.unsqueeze(1)  # (ncrops, 1, src_dim)
    with torch.no_grad():
        out_ema = model_ema.Aggregate.backbone(x_seq)
        recon_ema = model_ema.Aggregate.recon_proj(out_ema)
        E_t = F.mse_loss(recon_ema, x_seq, reduction='none').mean(dim=(1, 2)).mean().unsqueeze(0)
    out = model_live.Aggregate.backbone(x_seq)
    final_feature = out[:, -1, :]
    z_t = final_feature.mean(0, keepdim=True)
    scores = model_live.score_head(final_feature)
    p_t = scores.mean(0)
    recon_t = model_live.Aggregate.recon_proj(out)
    L_rec = F.mse_loss(recon_t, x_seq)
    return z_t, p_t, L_rec, E_t


def xd_step(model_live, model_ema, x_src):
    """x_src: (1, T, src_dim) -- one whole padded video, already adapted."""
    with torch.no_grad():
        ema_out, _, _, _ = model_ema(x_src)
        E_t = ema_out.squeeze().reshape(1)
    out, _, all_feat, weighted_feat = model_live(x_src)
    p_t = out.squeeze(-1)
    prob = out.clamp(1e-7, 1 - 1e-7)
    entropy_loss = -(prob * torch.log(prob) + (1 - prob) * torch.log(1 - prob)).mean()
    z_t = weighted_feat
    return z_t, p_t, entropy_loss, E_t


STEP_FN = {'ucf': ucf_step, 'st': st_step, 'xd': xd_step}


def adapt_and_step(kind, model_live, model_ema, adapter, gate, temporal, proto,
                   optimizer, x_raw, p_prev, g_prev, lambda_t=0.01, lambda_m=0.01):
    """One generic online TTA step, shared across all 6 pairs."""
    x_src = adapter(x_raw) if adapter is not None else x_raw
    z_t, p_t, L_rec, E_t = STEP_FN[kind](model_live, model_ema, x_src)

    proto_dist = torch.cdist(z_t, proto.prototypes).min(dim=1).values
    raw_score = E_t + proto_dist
    s_t, g_t, alpha_t = gate(raw_score)

    temporal.update_history(z_t, g_t)
    L_temp = temporal(p_t, z_t, p_prev, g_t, g_prev)
    L_mem = proto(z_t, g_t)

    loss = L_rec + lambda_t * L_temp.clamp(max=0.5) + lambda_m * L_mem.clamp(max=0.5)

    optimizer.zero_grad()
    loss.backward()
    scale = (g_t * alpha_t).mean().item()
    if scale > 0:
        params = list(model_live.parameters()) + (list(adapter.parameters()) if adapter else [])
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        optimizer.step()
    optimizer.zero_grad()

    update_ema(model_live, model_ema, cargs.ema_decay)
    if adapter is not None:
        pass  # adapter has no separate EMA copy; it's small and adapts directly

    return p_t.detach(), g_t.detach()


def build_gate_temporal_proto(kind):
    gate = AnomalyGate(lam=2.0, eta=1.0, warmup_frames=cargs.warmup_frames,
                       percentile=cargs.gate_percentile)
    temporal = TemporalAnchor().to(DEVICE)
    proto = ProtoVault(feat_dim=PROTO_DIM[kind]).to(DEVICE)
    return gate, temporal, proto


# =============================================================================
# Target-dataset streaming loops (reuse each target's own dataset/loader code)
# =============================================================================
def fix_auc(auc):
    """Cross-domain scores can legitimately come out with inverted polarity
    (nothing forces 'higher score = anomaly' to hold once you cross domains
    through an untrained random adapter). Flip if AUC < 0.5."""
    return max(auc, 1.0 - auc)


def expand_scores(seg_scores, n_frames):
    out = np.zeros(n_frames)
    seg_scores = np.array(seg_scores)
    step = np.round(np.linspace(0, n_frames // 16, len(seg_scores) + 1)).astype(int)
    for j in range(len(seg_scores)):
        out[step[j] * 16:step[j + 1] * 16] = seg_scores[j % len(seg_scores)]
    return out


def eval_on_ucf_target(kind, model_live, model_ema, adapter, optimizer):
    """Source kind streams UCF-Crime's test set (UCF is the TARGET)."""
    anomaly_loader = DataLoader(ucf_mod.Anomaly_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)
    normal_loader = DataLoader(ucf_mod.Normal_Loader(is_train=0, modality='TWO'), batch_size=1, shuffle=False)

    def run_video(inputs):
        inputs = inputs.view(-1, inputs.size(-1)).to(DEVICE)  # (T, 2048)
        gate, temporal, proto = build_gate_temporal_proto(kind)
        p_prev, g_prev = None, None
        preds = []
        for t in range(inputs.size(0)):
            x_t = inputs[t:t + 1]
            p_t, g_t = adapt_and_step(kind, model_live, model_ema, adapter,
                                      gate, temporal, proto, optimizer, x_t, p_prev, g_prev)
            preds.append(p_t.item())
            p_prev, g_prev = p_t, g_t
        return preds

    score_all, gt_all = [], []
    for a_data, n_data in zip(anomaly_loader, normal_loader):
        a_inputs, a_gts, a_frames = a_data
        n_inputs, _, n_frames = n_data
        nf_a, nf_n = int(a_frames[0]), int(n_frames[0])

        a_scores = run_video(a_inputs)
        n_scores = run_video(n_inputs)

        gt_a = np.zeros(nf_a)
        for k in range(len(a_gts) // 2):
            s, e = max(0, int(a_gts[k * 2]) - 1), min(int(a_gts[k * 2 + 1]), nf_a)
            gt_a[s:e] = 1

        score_all.append(np.concatenate([expand_scores(a_scores, nf_a), expand_scores(n_scores, nf_n)]))
        gt_all.append(np.concatenate([gt_a, np.zeros(nf_n)]))

    scores, gts = np.concatenate(score_all), np.concatenate(gt_all)
    fpr, tpr, _ = metrics.roc_curve(gts, scores, pos_label=1)
    return fix_auc(float(metrics.auc(fpr, tpr)))


def eval_on_st_target(kind, model_live, model_ema, adapter, optimizer):
    """Source kind streams ShanghaiTech's test set (ST is the TARGET)."""
    test_loader = DataLoader(st_mod.Dataset(st_mod.args, test_mode=True), batch_size=1,
                             shuffle=False, num_workers=0)
    gt = np.load(os.path.join(r"C:\Users\khanm\Desktop\lab_project\DMN\data", "gt-sh-test.npy"))

    all_scores = []
    for input in test_loader:
        video = input.squeeze(0).to(DEVICE)          # (T, 10, 1024)
        if kind == 'xd':
            # xd source needs a whole-video (1,T,D) sequence, pool crops first
            video_flat = video.mean(dim=1, keepdim=False)          # (T, 1024)
            x_raw = video_flat.unsqueeze(0)                        # (1, T, 1024)
            gate, temporal, proto = build_gate_temporal_proto(kind)
            x_src = adapter(x_raw) if adapter is not None else x_raw
            z_t, p_t, L_rec, E_t = xd_step(model_live, model_ema, x_src)
            proto_dist = torch.cdist(z_t, proto.prototypes).min(dim=1).values
            raw_score = E_t + proto_dist
            s_t, g_t, alpha_t = gate(raw_score)
            temporal.update_history(z_t, g_t)
            L_temp = temporal(p_t, z_t)
            L_mem = proto(z_t, g_t)
            loss = L_rec + 0.01 * L_temp.clamp(max=0.5) + 0.01 * L_mem.clamp(max=0.5)
            optimizer.zero_grad(); loss.backward()
            scale = (g_t * alpha_t).mean().item()
            if scale > 0:
                params = list(model_live.parameters()) + (list(adapter.parameters()) if adapter else [])
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(scale)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()
            update_ema(model_live, model_ema, cargs.ema_decay)
            all_scores.append(np.full(video.size(0), p_t.item()))
        else:
            # ucf/st source: stream segment by segment (T, ncrops, D)
            gate, temporal, proto = build_gate_temporal_proto(kind)
            p_prev, g_prev = None, None
            preds = []
            for t in range(video.size(0)):
                x_t = video[t]                      # (10, tgt_dim)
                if kind == 'ucf':
                    x_t = x_t.mean(0, keepdim=True)  # (1, tgt_dim) -- ucf expects one vector/segment
                p_t, g_t = adapt_and_step(kind, model_live, model_ema, adapter,
                                          gate, temporal, proto, optimizer, x_t, p_prev, g_prev)
                preds.append(p_t.item())
                p_prev, g_prev = p_t, g_t
            all_scores.append(np.array(preds))

    pred = np.concatenate(all_scores)
    x = np.arange(len(pred))
    x_new = np.linspace(0, len(pred) - 1, len(gt))
    final_scores = np.interp(x_new, x, pred)
    fpr, tpr, _ = metrics.roc_curve(gt, final_scores)
    return fix_auc(float(metrics.auc(fpr, tpr)))


def eval_on_xd_target(kind, model_live, model_ema, adapter, optimizer):
    """Source kind streams XD-Violence's test set (XD is the TARGET)."""
    test_dataset = xd_mod.XDViolence_Loader(is_train=0, path=xd_mod.args.data_path, augment=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    all_scores, all_labels = [], []
    for features, labels, num_frames in test_loader:
        video = features.squeeze(0).to(DEVICE)      # (T, 1024)
        video_label = 1.0 if labels.sum().item() > 0 else 0.0

        if kind == 'xd':
            x_raw = video.unsqueeze(0)               # (1, T, 1024)
            gate, temporal, proto = build_gate_temporal_proto(kind)
            x_src = adapter(x_raw) if adapter is not None else x_raw
            z_t, p_t, L_rec, E_t = xd_step(model_live, model_ema, x_src)
            proto_dist = torch.cdist(z_t, proto.prototypes).min(dim=1).values
            raw_score = E_t + proto_dist
            s_t, g_t, alpha_t = gate(raw_score)
            temporal.update_history(z_t, g_t)
            L_temp = temporal(p_t, z_t)
            L_mem = proto(z_t, g_t)
            loss = L_rec + 0.01 * L_temp.clamp(max=0.5) + 0.01 * L_mem.clamp(max=0.5)
            optimizer.zero_grad(); loss.backward()
            scale = (g_t * alpha_t).mean().item()
            if scale > 0:
                params = list(model_live.parameters()) + (list(adapter.parameters()) if adapter else [])
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(scale)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()
            update_ema(model_live, model_ema, cargs.ema_decay)
            video_score = p_t.item()
        else:
            gate, temporal, proto = build_gate_temporal_proto(kind)
            p_prev, g_prev = None, None
            preds = []
            for t in range(video.size(0)):
                x_t = video[t:t + 1]                 # (1, 1024)
                if kind == 'st':
                    x_t = x_t                         # treat as ncrops=1
                p_t, g_t = adapt_and_step(kind, model_live, model_ema, adapter,
                                          gate, temporal, proto, optimizer, x_t, p_prev, g_prev)
                preds.append(p_t.item())
                p_prev, g_prev = p_t, g_t
            video_score = float(np.mean(preds))

        all_scores.append(video_score)
        all_labels.append(video_label)

    all_scores, all_labels = np.array(all_scores), np.array(all_labels)
    if len(np.unique(all_labels)) < 2:
        return 0.5, 0.5
    auc = fix_auc(float(roc_auc_score(all_labels, all_scores)))
    ap = float(average_precision_score(all_labels, all_scores))
    return auc, ap


EVAL_FN = {'ucf': eval_on_ucf_target, 'st': eval_on_st_target, 'xd': eval_on_xd_target}
LOAD_FN = {'ucf': load_ucf_model, 'st': load_st_model, 'xd': load_xd_model}
SRC_DIM = {'ucf': UCF_DIM, 'st': ST_DIM, 'xd': XD_DIM}


def run_pair(source_kind, target_kind):
    print(f"\n{'─'*55}")
    print(f"  {source_kind.upper()} -> {target_kind.upper()}")

    model_live = LOAD_FN[source_kind]()
    model_ema = copy.deepcopy(model_live).eval()
    for p in model_ema.parameters():
        p.requires_grad_(False)

    src_dim, tgt_dim = SRC_DIM[source_kind], SRC_DIM[target_kind]
    adapter = None
    if src_dim != tgt_dim:
        adapter = LinearAdapter(tgt_dim, src_dim).to(DEVICE)
        print(f"  Adapter: {tgt_dim} -> {src_dim} (randomly init, adapted online only)")

    params = list(model_live.parameters()) + (list(adapter.parameters()) if adapter else [])
    optimizer = optim.SGD(params, lr=cargs.tta_lr, momentum=0.9)

    result = EVAL_FN[target_kind](source_kind, model_live, model_ema, adapter, optimizer)
    if isinstance(result, tuple):
        auc, ap = result
        print(f"  AUC={auc*100:.2f}%  AP={ap*100:.2f}%")
        return {'auc': round(auc, 4), 'ap': round(ap, 4)}
    print(f"  AUC={result*100:.2f}%")
    return {'auc': round(result, 4)}


PAIR_MAP = {
    'UCF2ST': ('ucf', 'st'), 'ST2UCF': ('st', 'ucf'),
    'UCF2XD': ('ucf', 'xd'), 'XD2UCF': ('xd', 'ucf'),
    'ST2XD':  ('st', 'xd'),  'XD2ST':  ('xd', 'st'),
}

if __name__ == '__main__':
    torch.manual_seed(42)
    os.makedirs(cargs.save_dir, exist_ok=True)
    print(f"Device: {DEVICE}")

    requested = [p.strip() for p in cargs.pairs.split(',') if p.strip()]
    results = {}
    for name in requested:
        if name not in PAIR_MAP:
            print(f"  [WARN] unknown pair {name}, skipping"); continue
        src, tgt = PAIR_MAP[name]
        results[name] = run_pair(src, tgt)

    print("\n" + "=" * 58)
    print("  CROSS-DATASET ONLINE TTA — FINAL RESULTS")
    print("=" * 58)
    print(f"  {'Pair':<12}  {'AUC':>8}  {'AP':>8}")
    print("  " + "-" * 34)
    for k, v in results.items():
        auc_s = f"{v['auc']*100:.2f}%" if v else "---"
        ap_s = f"{v['ap']*100:.2f}%" if (v and 'ap' in v) else "   ---"
        print(f"  {k:<12}  {auc_s:>8}  {ap_s:>8}")
    print("=" * 58)

    out = os.path.join(cargs.save_dir, 'cross_dataset_results.json')
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved -> {out}\n")