"""Point-in-time feature store.

The SAME class computes features for offline training (replaying history in time
order) and for the live API. That removes train/serve skew, and because each
transaction is featurised *before* it is added to the customer's state, no feature
can peek at the future (no label leakage).
"""
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

FEATURES = [
    "amount", "log_amount", "amount_z", "amount_vs_max", "is_new_payee", "is_new_device", "device_age_min",
    "new_device_new_payee", "txn_count_1h", "txn_count_24h", "amount_sum_24h_ratio", "new_payees_1h",
    "mins_since_last", "hour", "is_night", "hour_dev", "is_new_city", "is_round_amount",
    "payee_account_age_days", "payee_distinct_senders", "type_collect", "type_p2m", "history_count",
]

CAP_MIN = 60 * 24 * 30.0  # cap "minutes since" features at 30 days


@dataclass
class CustomerState:
    n: int = 0
    mean_log: float = 0.0
    m2_log: float = 0.0
    max_amount: float = 0.0
    mean_hour: float = 0.0
    payees: set = field(default_factory=set)
    devices: dict = field(default_factory=dict)   # device_id -> first seen
    cities: set = field(default_factory=set)
    recent: deque = field(default_factory=deque)  # (ts, amount, was_new_payee) for the last 24h
    last_ts: datetime | None = None


class FeatureStore:
    def __init__(self):
        self.state: dict[str, CustomerState] = {}
        self.payee_senders: dict[str, set] = {}  # payee -> customers who have paid it (network signal)

    def features(self, txn: dict) -> dict:
        s = self.state.get(txn["customer_id"]) or CustomerState()
        ts: datetime = txn["ts"]
        amt = float(txn["amount"])
        la = math.log1p(amt)
        # drop events older than 24h from the window
        while s.recent and (ts - s.recent[0][0]).total_seconds() > 86_400:
            s.recent.popleft()
        last_hour = [r for r in s.recent if (ts - r[0]).total_seconds() <= 3_600]
        std = math.sqrt(s.m2_log / (s.n - 1)) if s.n > 2 else 0.0
        mean_amt = math.expm1(s.mean_log) if s.n else amt
        new_payee = int(txn["payee_id"] not in s.payees)
        new_device = int(txn["device_id"] not in s.devices) if s.n else 0
        dev_first = s.devices.get(txn["device_id"])
        device_age = (ts - dev_first).total_seconds() / 60 if dev_first else 0.0
        hour = ts.hour + ts.minute / 60
        senders = self.payee_senders.get(txn["payee_id"], set())
        return {
            "amount": amt,
            "log_amount": la,
            "amount_z": (la - s.mean_log) / max(std, 0.25) if s.n > 2 else 0.0,
            "amount_vs_max": amt / s.max_amount if s.max_amount else 1.0,
            "is_new_payee": new_payee,
            "is_new_device": new_device,
            "device_age_min": min(device_age, CAP_MIN),
            "new_device_new_payee": int(new_payee and (new_device or device_age < 60) and s.n > 0),
            "txn_count_1h": len(last_hour),
            "txn_count_24h": len(s.recent),
            "amount_sum_24h_ratio": (sum(r[1] for r in s.recent) + amt) / max(mean_amt, 1.0),
            "new_payees_1h": sum(r[2] for r in last_hour) + new_payee,
            "mins_since_last": min((ts - s.last_ts).total_seconds() / 60, CAP_MIN) if s.last_ts else CAP_MIN,
            "hour": hour,
            "is_night": int(hour < 5),
            "hour_dev": abs(hour - s.mean_hour) if s.n else 0.0,
            "is_new_city": int(bool(s.cities) and txn["city"] not in s.cities),
            "is_round_amount": int(amt >= 1000 and (amt % 1000 == 0 or amt % 1000 == 999)),
            "payee_account_age_days": float(txn.get("payee_account_age_days", 365) or 0),
            "payee_distinct_senders": float(min(len(senders) - (txn["customer_id"] in senders), 1000)),
            "type_collect": int(txn["txn_type"] == "COLLECT"),
            "type_p2m": int(txn["txn_type"] == "P2M"),
            "history_count": min(s.n, 500),
        }

    def update(self, txn: dict, was_new_payee: int | None = None) -> None:
        """Add a transaction to the customer's profile (call AFTER scoring it)."""
        s = self.state.setdefault(txn["customer_id"], CustomerState())
        ts: datetime = txn["ts"]
        amt = float(txn["amount"])
        if was_new_payee is None:
            was_new_payee = int(txn["payee_id"] not in s.payees)
        la = math.log1p(amt)
        s.n += 1
        d = la - s.mean_log
        s.mean_log += d / s.n
        s.m2_log += d * (la - s.mean_log)
        s.max_amount = max(s.max_amount, amt)
        s.mean_hour += (ts.hour + ts.minute / 60 - s.mean_hour) / s.n
        s.payees.add(txn["payee_id"])
        s.devices.setdefault(txn["device_id"], ts)
        s.cities.add(txn["city"])
        s.recent.append((ts, amt, was_new_payee))
        s.last_ts = ts
        self.payee_senders.setdefault(txn["payee_id"], set()).add(txn["customer_id"])

    def featurise_history(self, df):
        """Replay a time-sorted DataFrame; returns one feature row per transaction."""
        import pandas as pd
        out = []
        for txn in df.to_dict("records"):
            txn["ts"] = pd.Timestamp(txn["ts"]).to_pydatetime()
            f = self.features(txn)
            out.append(f)
            self.update(txn, f["is_new_payee"])
        return pd.DataFrame(out, index=df.index)
