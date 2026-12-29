"""All paths and settings. Change lines here to test ideas."""
import os

# ---------------- data paths (change to your folders) ----------------
# UCF paths are set inside dataset1.py
SHT_DIR = os.path.join('data', 'shanghaitech')      
SHT_FEATURES = os.path.join(SHT_DIR, 'features')   
XD_PATH = os.path.join('data', 'xd', '')           

FEATURE_DIM = {'ucf': 2048, 'sht': 1024, 'xd': 1024}   # UCF = RGB + flow
CROSS_DIM = 1024       

CFG = dict(
    seed=42,
    # source training (as in Implementation Details)
    epochs=50, batch_size=32, lr=1e-4,
    weight_decay=1e-3, hidden=512, dropout=0.6, segments=32,
    # AnomalyGate
    warmup_n=320,       # N
    percentile=70,      # p
    eta=1e-5,           # base test-time learning rate
    lam=None,           # lambda; None = 1/tau
    eps=1e-8,
    ema_m=0.999,        # EMA encoder momentum
    # TemporalAnchor
    window=8,           # w
    rho=0.99,
    alpha=1.0, beta=0.5, gamma=0.5,      # L_fp, L_cs, L_dr
    # Scene-Adaptive Normal Memory
    num_prototypes=64,  # K
    mu=0.99, rho_a=0.9, top_k=5, delta=1.0,
    # total loss
    lambda_t=0.01, lambda_m=0.01, lambda_p=0.05,
)
