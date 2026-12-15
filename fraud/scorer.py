"""Real-time fraud scorer: one Python class, no web framework.

    scorer = FraudScorer()                  # loads model + thresholds, builds customer profiles
    result = scorer.score({...payment...})  # -> decision, score, reasons, latency

In a bank this class would sit behind the payment switch. The logic is the same either way:
build features from the customer's history -> model score -> rules -> decision -> explanation.
"""
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import FEATURES, FeatureStore
from .train import DATA, MODELS, decide

FEATURE_TEXT = {
    "amount_z": "Amount unusual for this customer", "amount_vs_max": "Larger than any past payment",
    "is_new_payee": "First payment to this payee", "is_new_device": "Unrecognised device",
    "device_age_min": "Device registered very recently", "new_device_new_payee": "New device paying a new payee",
    "txn_count_1h": "Many payments in the last hour", "txn_count_24h": "Many payments in 24h",
    "amount_sum_24h_ratio": "High total spend in 24h", "new_payees_1h": "Several new payees within an hour",
    "mins_since_last": "Rapid succession of payments", "hour": "Unusual time of day", "is_night": "Night-time payment",
    "hour_dev": "Outside the customer's usual hours", "is_new_city": "Payment from a new city",
    "is_round_amount": "Round amount typical of scams", "payee_account_age_days": "Payee account opened recently",
    "payee_distinct_senders": "Payee receives money from many unrelated people",
    "type_collect": "Collect (pay-request) transaction", "type_p2m": "Merchant payment",
    "history_count": "Little customer history", "amount": "High amount", "log_amount": "High amount",
}

CUSTOMER_MESSAGE = {
    "ALLOW": None,
    "STEP_UP": "Please confirm this payment in your app. Never share your OTP or UPI PIN, "
               "and you never need to enter your PIN to RECEIVE money.",
    "BLOCK": "Payment held for your safety. Our team will call you; you can also call the number on your card.",
}
REQUIRED = ["customer_id", "payee_id", "amount", "txn_type", "device_id", "city"]


class FraudScorer:
    def __init__(self, history_csv=DATA / "transactions.csv"):
        self.booster = xgb.Booster()
        self.booster.load_model(MODELS / "fraud_xgb.json")
        self.thresholds = json.loads((MODELS / "thresholds.json").read_text())
        self.metrics = json.loads((MODELS / "metrics.json").read_text())
        # Build each customer's behaviour profile from past payments
        self.store = FeatureStore()
        hist = pd.read_csv(history_csv, parse_dates=["ts"])
        for txn in hist.to_dict("records"):
            txn["ts"] = txn["ts"].to_pydatetime()
            self.store.update(txn)
        self.last_ts: datetime = hist["ts"].max().to_pydatetime()

    def _model_score(self, feats: dict) -> float:
        dm = xgb.DMatrix(np.array([[feats[f] for f in FEATURES]], dtype=float), feature_names=FEATURES)
        return float(self.booster.predict(dm)[0])

    def explain(self, feats: dict, top: int = 4) -> list[dict]:
        """Why did the model score it high? Per-payment SHAP values (XGBoost computes them natively)."""
        dm = xgb.DMatrix(np.array([[feats[f] for f in FEATURES]], dtype=float), feature_names=FEATURES)
        contrib = self.booster.predict(dm, pred_contribs=True)[0][:-1]  # last column is the bias term
        order = np.argsort(-contrib)
        return [{"feature": FEATURES[i], "why": FEATURE_TEXT.get(FEATURES[i], FEATURES[i]),
                 "value": round(float(feats[FEATURES[i]]), 3), "impact": round(float(contrib[i]), 3)}
                for i in order[:top] if contrib[i] > 0.05]

    def score(self, payment: dict) -> dict:
        t0 = time.perf_counter()
        missing = [k for k in REQUIRED if k not in payment]
        if missing:
            raise ValueError(f"payment is missing {missing}")
        if not payment["amount"] > 0:
            raise ValueError("amount must be positive")
        txn = {"payee_account_age_days": 365, **payment}
        txn["ts"] = pd.Timestamp(payment.get("ts") or self.last_ts).to_pydatetime()
        if txn["ts"] < self.last_ts:
            raise ValueError("payments must be scored in time order")
        self.last_ts = txn["ts"]

        feats = self.store.features(txn)               # 1. features from the customer's history
        p = self._model_score(feats)                   # 2. model probability
        decision, rules_hit = decide(p, feats, self.thresholds)   # 3. thresholds + rules -> decision
        reasons = self.explain(feats) if decision != "ALLOW" else []  # 4. explanation
        self.store.update(txn, feats["is_new_payee"])  # 5. remember this payment for the next one
        return {"decision": decision, "fraud_score": round(p, 4), "rules_triggered": rules_hit,
                "top_reasons": reasons, "customer_message": CUSTOMER_MESSAGE[decision],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
