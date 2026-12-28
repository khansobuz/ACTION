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
from anomaly_gate import AnomalyGate
from temporal_anchor import TemporalAnchor
from normal_memory import SceneAdaptiveMemoryBank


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
        self.net = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, z):
        return self.net(z)


# ============================================================
# VAD_Model: encoder g_theta, anomaly head h_theta, decoder
# ============================================================
class VAD_Model(nn.Module):
    def __init__(self, input_size=2048, hidden=512):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(), nn.Dropout(0.25))
        self.head = nn.Linear(hidden, 1)
        self.decoder = FeatureDecoder(input_size, hidden)

    def encode(self, x, encoder=None):
        return F.normalize((encoder or self.encoder)(x), dim=-1)

    def score_head(self, z):
        return self.head(z).squeeze(-1)

    def forward(self, x):
        z = self.encode(x)
        return self.score_head(z), z


# ============================================================
# AnoTTA: AnomalyGate + TemporalAnchor + Memory Bank
# ============================================================
class AnoTTA:
    def __init__(self, model, cfg):
        self.model = model
        assert cfg['warmup_n'] > cfg['num_prototypes'], 'warmup_n must be larger than num_prototypes'
        self.cfg = cfg
        self.ema_encoder = copy.deepcopy(model.encoder).eval().requires_grad_(False)
        self.ema_decoder = copy.deepcopy(model.decoder).eval().requires_grad_(False)
        # plain SGD, so that theta <- theta - G * alpha_t * grad
        self.optimizer = optim.SGD(model.parameters(), lr=cfg['eta'])
        self.memory = SceneAdaptiveMemoryBank(cfg)
        self.gate = AnomalyGate(cfg)
        self.anchor = TemporalAnchor(cfg)
        self.warm_x = []
        self.ready = False
        self.n_seen = 0
        self.n_used = 0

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
        normal = z[self.gate.is_normal(self.gate.fit(err, dist))]
        self.anchor.init_long_range(normal if normal.size(0) > 0 else z)
        self.ready = True
        self.warm_x = []

    def adapt_frame(self, x):
        """One online step for one frame x of shape (1, D)."""
        cfg = self.cfg
        with torch.enable_grad():
            z = self.model.encode(x)
            s = self.gate.score(self.recon_error(x), self.memory.min_sq_dist(z.detach())).item()
            gate = self.gate.is_normal(s)
            p = torch.sigmoid(self.model.score_head(z))
            self.n_seen += 1

            if gate:
                self.n_used += 1
                alpha_t = self.gate.alpha(s)
                l_rec = F.mse_loss(self.model.decoder(z), x)
                l_temp = self.anchor.loss(z, p)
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
        self.anchor.remember(p_new, gate)
        return p_new

    @torch.no_grad()
    def update_ema_encoder(self):
        m = self.cfg['ema_m']
        for ema, net in ((self.ema_encoder, self.model.encoder),
                         (self.ema_decoder, self.model.decoder)):
            for e, q in zip(ema.parameters(), net.parameters()):
                e.mul_(m).add_(q, alpha=1 - m)

    def run_video(self, inputs):
        """Process frames in order. Returns one probability per frame."""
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
# MIL Loss (unchanged)
# ============================================================
def MIL(y_pred, batch_size, device, margin=2.0):
    loss = torch.tensor(0., device=device)
    sparsity = torch.tensor(0., device=device)
    smooth = torch.tensor(0., device=device)
    frames_per_bag = y_pred.size(0) // batch_size
    y_pred = y_pred.view(batch_size, frames_per_bag)
    prob = torch.sigmoid(y_pred)
    mid = frames_per_bag // 2
    for i in range(batch_size):
        loss += F.relu(margin - (y_pred[i, :mid].max() - y_pred[i, mid:].max()))
        sparsity += prob[i, :mid].sum() * 0.00008
        smooth += ((prob[i, :-1] - prob[i, 1:]) ** 2).sum() * 0.00008
    return (loss + sparsity + smooth) / batch_size


# ============================================================
# Source training: MIL + reconstruction on normal frames
# ============================================================
def train(epoch, model, normal_train_loader, anomaly_train_loader, optimizer, device):
    print('\nEpoch: %d' % epoch)
    model.train()
    train_loss = 0
    if epoch < 15:
        lr_scale = (epoch + 1) / 15.0
        for group in optimizer.param_groups:
            group['lr'] = 0.000510 + (0.001500 - 0.000510) * lr_scale
    print(f'Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')

    for normal_inputs, anomaly_inputs in zip(normal_train_loader, anomaly_train_loader):
        noise = torch.randn_like(normal_inputs) * 0.07
        inputs = torch.cat([anomaly_inputs + noise, normal_inputs + noise], dim=1)
        batch_size, _, d = inputs.shape
        inputs = inputs.to(device)

        score, z = model(inputs.view(-1, d))
        z_normal = z.view(batch_size, 64, -1)[:, 32:].detach()
        rec_loss = F.mse_loss(model.decoder(z_normal), inputs[:, 32:])
        loss = MIL(score, batch_size, device) + CFG['rec_train_weight'] * rec_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()

    avg_loss = train_loss / len(normal_train_loader)
    print(f'Epoch: {epoch}, Loss: {avg_loss:.4f}')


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
                score = torch.sigmoid(model(inputs)[0]).cpu().numpy()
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
                score2 = torch.sigmoid(model(inputs2)[0]).cpu().numpy()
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
            if not os.path.isdir('checkpoint_simple'):
                os.mkdir('checkpoint_simple')
            torch.save(state, './checkpoint_simple/ckpt.pth')
            best_auc = avg_auc
            print(f'New best AUC: {best_auc:.4f}')
        if avg_auc >= 0.80:
            print('Saving high AUC checkpoint..')
            torch.save(state, f'./checkpoint_simple/ckpt_auc_{avg_auc:.4f}.pth')
    return avg_auc


# ============================================================
# Main (unchanged)
# ============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    modality       = 'TWO'
    input_dim      = 2048
    device         = 'cuda' if torch.cuda.is_available() else 'cpu'
    best_auc       = 0
    patience       = 65
    patience_counter = 0

    normal_train_dataset  = Normal_Loader(is_train=1, modality=modality)
    normal_test_dataset   = Normal_Loader(is_train=0, modality=modality)
    anomaly_train_dataset = Anomaly_Loader(is_train=1, modality=modality)
    anomaly_test_dataset  = Anomaly_Loader(is_train=0, modality=modality)

    normal_train_loader  = DataLoader(normal_train_dataset,  batch_size=32, shuffle=True)
    normal_test_loader   = DataLoader(normal_test_dataset,   batch_size=1,  shuffle=True)
    anomaly_train_loader = DataLoader(anomaly_train_dataset, batch_size=32, shuffle=True)
    anomaly_test_loader  = DataLoader(anomaly_test_dataset,  batch_size=1,  shuffle=False)

    model     = VAD_Model(input_size=input_dim).to(device)
    optimizer = optim.Adagrad(model.parameters(), lr=0.0004, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[30, 60, 90], gamma=0.5
    )
    for epoch in range(100):
        train(epoch, model, normal_train_loader, anomaly_train_loader, optimizer, device)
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
