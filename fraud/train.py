"""Train the fraud model with a time-based split and pick decision thresholds by cost.

Split: days 0-19 train, 20-24 validation (threshold tuning), 25-29 test (reported numbers).
A random split would leak future behaviour into training and overstate performance.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import FEATURES, FeatureStore
from .rules import evaluate as eval_rules, stricter

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"

STEP_UP_COST = 25      # ₹ cost of an extra OTP/confirmation (friction, drop-off, SMS)
BLOCK_MIN_PRECISION = 0.85  # only hard-block when we're very sure


def featurise(df: pd.DataFrame) -> pd.DataFrame:
    return FeatureStore().featurise_history(df)


def choose_thresholds(scores, y, amounts) -> dict:
    """STEP_UP threshold minimises (missed fraud ₹ + friction cost of challenging genuine users).
    BLOCK threshold is the lowest score at which precision >= BLOCK_MIN_PRECISION."""
    cands = np.unique(np.quantile(scores, np.linspace(0.80, 0.9999, 400)))
    best_t, best_cost = 0.5, float("inf")
    for t in cands:
        flag = scores >= t
        cost = amounts[(~flag) & (y == 1)].sum() + STEP_UP_COST * ((flag) & (y == 0)).sum()
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    block_t = 1.0
    for t in sorted(cands):
        flag = scores >= t
        if flag.sum() >= 5 and y[flag].mean() >= BLOCK_MIN_PRECISION and t > best_t:
            block_t = float(t)
            break
    return {"step_up": best_t, "block": block_t}


def decide(score: float, feats: dict, th: dict) -> tuple[str, list]:
    model_dec = "BLOCK" if score >= th["block"] else "STEP_UP" if score >= th["step_up"] else "ALLOW"
    rule_dec, hits = eval_rules(feats)
    return stricter(model_dec, rule_dec), hits


def evaluate(df: pd.DataFrame, X: pd.DataFrame, scores: np.ndarray, th: dict) -> dict:
    y = df["is_fraud"].to_numpy()
    amt = df["amount"].to_numpy()
    decisions = np.array([decide(s, f, th)[0] for s, f in zip(scores, X.to_dict("records"))])
    flagged = decisions != "ALLOW"
    model_only = scores >= th["step_up"]
    by_type = {}
    for ft in sorted(df.loc[df.is_fraud == 1, "fraud_type"].unique()):
        m = (df["fraud_type"] == ft).to_numpy()
        by_type[ft] = round(float(flagged[m].mean()), 3)
    return {
        "transactions": int(len(y)), "fraud_txns": int(y.sum()),
        "roc_auc": round(roc_auc_score(y, scores), 4),
        "pr_auc": round(average_precision_score(y, scores), 4),
        "recall_txn": round(float(flagged[y == 1].mean()), 3),
        "fraud_value_caught_pct": round(float(amt[flagged & (y == 1)].sum() / amt[y == 1].sum()), 3),
        "precision_of_alerts": round(float(y[flagged].mean()), 3) if flagged.any() else 0.0,
        "genuine_challenged_pct": round(float(flagged[y == 0].mean() * 100), 3),
        "blocked_genuine": int(((decisions == "BLOCK") & (y == 0)).sum()),
        "recall_model_only": round(float(model_only[y == 1].mean()), 3),
        "recall_by_fraud_type": by_type,
        "decisions": {k: int(v) for k, v in zip(*np.unique(decisions, return_counts=True))},
    }


def train(df: pd.DataFrame, seed: int = 0) -> dict:
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    X = featurise(df)
    day = (pd.to_datetime(df["ts"]) - pd.to_datetime(df["ts"]).min()).dt.days
    tr, va, te = (day < 20).to_numpy(), ((day >= 20) & (day < 25)).to_numpy(), (day >= 25).to_numpy()
    y = df["is_fraud"].to_numpy()

    pos_w = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
    model = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                              colsample_bytree=0.9, min_child_weight=2, scale_pos_weight=pos_w ** 0.5,
                              eval_metric="aucpr", early_stopping_rounds=40, random_state=seed, n_jobs=4)
    model.fit(X[tr][FEATURES], y[tr], eval_set=[(X[va][FEATURES], y[va])], verbose=False)

    s_va = model.predict_proba(X[va][FEATURES])[:, 1]
    th = choose_thresholds(s_va, y[va], df.loc[va, "amount"].to_numpy())
    s_te = model.predict_proba(X[te][FEATURES])[:, 1]
    metrics = evaluate(df[te], X[te], s_te, th)

    # Rules-only baseline on the same test set, to show what the model adds
    rule_flags = np.array([eval_rules(f)[0] != "ALLOW" for f in X[te].to_dict("records")])
    metrics["recall_rules_only"] = round(float(rule_flags[y[te] == 1].mean()), 3)
    metrics["genuine_challenged_pct_rules_only"] = round(float(rule_flags[y[te] == 0].mean() * 100), 3)

    imp = model.get_booster().get_score(importance_type="gain")
    metrics["top_features_by_gain"] = dict(sorted(((k, round(v, 2)) for k, v in imp.items()), key=lambda kv: -kv[1])[:10])

    MODELS.mkdir(exist_ok=True)
    model.save_model(MODELS / "fraud_xgb.json")
    (MODELS / "thresholds.json").write_text(json.dumps(th, indent=2))
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"model": model, "thresholds": th, "metrics": metrics}


if __name__ == "__main__":
    from .simulate import simulate
    path = DATA / "transactions.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        simulate().to_csv(path, index=False)
    res = train(pd.read_csv(path, parse_dates=["ts"]))
    print("thresholds:", res["thresholds"])
    print(json.dumps(res["metrics"], indent=2))
