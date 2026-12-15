"""Deep-learning fraud models (PyTorch), benchmarked against the XGBoost production model.

1. Sequence model (GRU): reads the customer's last SEQ_LEN payments in order, so it can
   learn patterns like "new device -> new payee -> 3 fast transfers" end to end,
   instead of relying only on hand-built velocity features.
2. Autoencoder: trained on GENUINE payments only; fraud = high reconstruction error.
   Needs no fraud labels, so it can flag brand-new scam patterns (day-zero fraud).
3. Ensemble: average of XGBoost and GRU rank scores.

Same time-based split as fraud/train.py (days 0-19 train, 20-24 validation, 25-29 test).
Run:  python -m fraud.deep      (after python -m fraud.train)
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from .features import FEATURES
from .train import DATA, MODELS, featurise

SEQ_LEN = 8
LOG_COLS = ["amount", "device_age_min", "mins_since_last", "amount_sum_24h_ratio", "payee_account_age_days",
            "payee_distinct_senders", "history_count", "amount_vs_max"]
torch.set_num_threads(4)


# ---------------- data ----------------

def prepare(df: pd.DataFrame, X: pd.DataFrame):
    day = (pd.to_datetime(df["ts"]) - pd.to_datetime(df["ts"]).min()).dt.days.to_numpy()
    split = np.where(day < 20, 0, np.where(day < 25, 1, 2))  # 0 train, 1 val, 2 test
    F = X[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        F[c] = np.log1p(F[c].clip(lower=0))
    mu, sd = F[split == 0].mean(), F[split == 0].std().replace(0, 1)
    F = ((F - mu) / sd).clip(-8, 8).to_numpy(np.float32)

    # index matrix [N, SEQ_LEN]: positions of the customer's previous payments (time-ordered), -1 = padding
    order = np.arange(len(df))
    idx = np.full((len(df), SEQ_LEN), -1, dtype=np.int64)
    for _, pos in pd.Series(order).groupby(df["customer_id"].to_numpy()):
        p = pos.to_numpy()
        for k in range(SEQ_LEN):
            shift = SEQ_LEN - 1 - k
            if shift >= len(p):
                continue
            idx[p[shift:], k] = p[: len(p) - shift] if shift else p
    return F, idx, split, df["is_fraud"].to_numpy().astype(np.float32)


def gather(F_t: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
    i = torch.from_numpy(idx)
    seq = F_t[i.clamp(min=0)]
    return seq * (i >= 0).unsqueeze(-1).float()  # zero out padding


# ---------------- models ----------------

class SeqFraudNet(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_feat, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, seq):                       # seq: [B, L, F], last step = current payment
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], seq[:, -1, :]], dim=1)).squeeze(1)


class AutoEncoder(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU(), nn.Linear(32, 8))
        self.dec = nn.Sequential(nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, n_feat))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_gru(F, idx, split, y, epochs=8, batch=1024, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F_t = torch.from_numpy(F)
    model = SeqFraudNet(F.shape[1])
    tr, va = np.flatnonzero(split == 0), np.flatnonzero(split == 1)
    pos_w = torch.tensor(np.sqrt((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        rng.shuffle(tr)
        for b in range(0, len(tr), batch):
            ib = tr[b:b + batch]
            opt.zero_grad()
            loss = loss_fn(model(gather(F_t, idx[ib])), torch.from_numpy(y[ib]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p_va = predict_gru(model, F_t, idx[va])
        ap = average_precision_score(y[va], p_va)
        history.append(round(float(ap), 4))
        if ap > best:
            best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_gru(model, F_t, idx, batch=8192):
    model.eval()
    return np.concatenate([torch.sigmoid(model(gather(F_t, idx[b:b + batch]))).numpy()
                           for b in range(0, len(idx), batch)])


def train_autoencoder(F, split, y, epochs=10, batch=2048, seed=0):
    torch.manual_seed(seed)
    legit = torch.from_numpy(F[(split == 0) & (y == 0)])
    ae = AutoEncoder(F.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(legit))
        for b in range(0, len(legit), batch):
            xb = legit[perm[b:b + batch]]
            opt.zero_grad()
            loss = ((ae(xb) - xb) ** 2).mean()
            loss.backward()
            opt.step()
    return ae


@torch.no_grad()
def ae_score(ae, F):
    ae.eval()
    x = torch.from_numpy(F)
    return ((ae(x) - x) ** 2).mean(dim=1).numpy()


# ---------------- comparison ----------------

def at_budget(y, s, amounts, budget=0.02) -> dict:
    """Alert on the top `budget` share of payments (fixed review capacity) and measure what's caught."""
    k = max(1, int(len(s) * budget))
    top = np.argsort(-s)[:k]
    flag = np.zeros(len(s), bool)
    flag[top] = True
    return {"recall": round(float(flag[y == 1].mean()), 3), "precision": round(float(y[flag].mean()), 3),
            "fraud_value_caught": round(float(amounts[flag & (y == 1)].sum() / amounts[y == 1].sum()), 3)}


def rank(s):
    return pd.Series(s).rank(pct=True).to_numpy()


def run(seed: int = 0) -> dict:
    t0 = time.time()
    df = pd.read_csv(DATA / "transactions.csv", parse_dates=["ts"]).sort_values("ts", kind="stable").reset_index(drop=True)
    X = featurise(df)
    F, idx, split, y = prepare(df, X)
    te = split == 2
    amounts = df["amount"].to_numpy()

    booster = xgb.Booster()
    booster.load_model(MODELS / "fraud_xgb.json")
    s_xgb = booster.predict(xgb.DMatrix(X.loc[te, FEATURES].astype(float), feature_names=FEATURES))

    gru, hist = train_gru(F, idx, split, y, seed=seed)
    s_gru = predict_gru(gru, torch.from_numpy(F), idx[te])
    ae = train_autoencoder(F, split, y, seed=seed)
    s_ae = ae_score(ae, F[te])
    s_ens = (rank(s_xgb) + rank(s_gru)) / 2

    yt, at = y[te], amounts[te]
    rows = []
    for name, s, note in [("XGBoost (production)", s_xgb, "engineered features, ~1 ms, SHAP reasons"),
                          ("GRU sequence model", s_gru, "learns from last 8 payments"),
                          ("Autoencoder (no labels)", s_ae, "trained on genuine payments only"),
                          ("Ensemble XGB + GRU", s_ens, "average of rank scores")]:
        rows.append({"model": name, "roc_auc": round(roc_auc_score(yt, s), 4),
                     "pr_auc": round(average_precision_score(yt, s), 4),
                     **{f"{k}@2%": v for k, v in at_budget(yt, s, at).items()}, "note": note})
    by_type = {}
    ft = df.loc[te, "fraud_type"].fillna("").to_numpy()
    for name, s in [("xgboost", s_xgb), ("gru", s_gru), ("autoencoder", s_ae)]:
        thr = np.quantile(s, 0.98)
        by_type[name] = {t: round(float((s[ft == t] >= thr).mean()), 3) for t in ["ato", "burst", "collect"]}

    MODELS.mkdir(exist_ok=True)
    torch.save(gru.state_dict(), MODELS / "gru.pt")
    torch.save(ae.state_dict(), MODELS / "autoencoder.pt")
    out = {"comparison": rows, "recall_by_fraud_type_at_2pct": by_type, "gru_val_pr_auc_by_epoch": hist,
           "test_transactions": int(te.sum()), "test_fraud": int(yt.sum()), "seconds": round(time.time() - t0, 1)}
    (MODELS / "dl_comparison.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    res = run()
    print(pd.DataFrame(res["comparison"]).to_string(index=False))
    print(json.dumps(res["recall_by_fraud_type_at_2pct"], indent=2))
    print("GRU validation PR-AUC by epoch:", res["gru_val_pr_auc_by_epoch"], f"({res['seconds']}s)")
