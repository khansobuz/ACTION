 
import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from action import ACTION, VADModel
from config import CFG, FEATURE_DIM
from data_loader import test, train_sets

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_source(name, dim=None):
    """Pre-trained model f_theta: MIL loss + reconstruction of normal features."""
    torch.manual_seed(CFG['seed'])
    np.random.seed(CFG['seed'])
    dim = dim or FEATURE_DIM[name]
    model = VADModel(dim, CFG).to(device)
    half = CFG['batch_size'] // 2
    normal, anomaly = (DataLoader(d, batch_size=half, shuffle=True, drop_last=True)
                       for d in train_sets(name, dim))
    optimizer = optim.Adam(model.parameters(), lr=CFG['lr'],
                           weight_decay=CFG['weight_decay'])

    for epoch in range(CFG['epochs']):
        model.train()
        losses = []
        for x_n, x_a in zip(normal, anomaly):
            x_n, x_a = x_n.to(device), x_a.to(device)
            z_n = model.encode(x_n)
            logit_n = model.predict(z_n)
            logit_a = model.predict(model.encode(x_a))
            p_a = torch.sigmoid(logit_a)

            mil = F.relu(2.0 - (logit_a.max(1).values - logit_n.max(1).values)).mean()
            sparsity = p_a.sum(1).mean() * 8e-5
            smooth = (p_a[:, 1:] - p_a[:, :-1]).pow(2).sum(1).mean() * 8e-5
            rec = F.mse_loss(model.decoder(z_n.detach()), x_n)
            loss = mil + sparsity + smooth + rec

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(f"  epoch {epoch + 1}/{CFG['epochs']}  loss={np.mean(losses):.4f}")
    return model.eval()


def evaluate(source, name, use_tta, dim=None):
    model = copy.deepcopy(source).eval()          # source weights stay unchanged
    tta = ACTION(model, CFG) if use_tta else None

    def score_fn(x):
        x = x.to(device)
        if tta:
            return tta.run_video(x)
        with torch.no_grad():
            return torch.sigmoid(model.predict(model.encode(x))).cpu().numpy()

    labels, scores, level = test(name, score_fn, dim)
    result = dict(auc=roc_auc_score(labels, scores),
                  ap=average_precision_score(labels, scores))
    tag = 'ACTION' if use_tta else 'Source'
    print(f"  {tag:<7} {level}-level AUC={result['auc']:.4f}  AP={result['ap']:.4f}")
    if tta:
        print(f'  used for adaptation: {tta.n_used}/{tta.n_seen}')
        if not tta.ready:
            print('  WARNING: stream shorter than warmup_n, no adaptation happened')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='ucf', choices=['ucf', 'sht', 'xd', 'all'])
    args = parser.parse_args()
    for name in (['ucf', 'sht', 'xd'] if args.data == 'all' else [args.data]):
        print(f'\n===== {name.upper()} (device: {device}) =====')
        source = train_source(name)
        evaluate(source, name, use_tta=False)
        evaluate(source, name, use_tta=True)
