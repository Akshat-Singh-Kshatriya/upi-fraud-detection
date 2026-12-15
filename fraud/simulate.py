"""UPI-style transaction simulator with three realistic fraud patterns.

Public fraud datasets (PaySim, Kaggle credit-card) either lack device/payee context
or are anonymised PCA columns, so this simulator produces the signals a bank's
fraud engine really sees: device, payee, city, payee-account age, time of day.

Fraud patterns injected:
  ato      - account takeover / SIM swap: new device, then quick large transfers to new (mule) payees
  burst    - remote-access scam: many transfers to several new payees inside an hour
  collect  - social-engineering "approve this collect request" scam: customer's own device,
             normal hours, but a first-time, freshly opened payee and a round amount (hardest)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Mumbai", "Pune", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow"]
START = pd.Timestamp("2026-11-01")
ROUND_AMOUNTS = [4_999, 9_999, 10_000, 19_999, 24_999, 25_000, 49_999, 50_000, 99_999]


def simulate(n_customers: int = 6000, days: int = 30, fraud_victim_rate: float = 0.05, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    payee_age: dict[str, int] = {}
    next_mule = 0
    mule_pool: list[str] = []          # mule rings: the same accounts collect from many victims
    merchants = [f"S{i:04d}" for i in range(600)]  # shared merchant pool (shops, billers)
    for s in merchants:
        payee_age[s] = int(rng.integers(150, 4000))
    merchant_p = rng.zipf(1.6, len(merchants)).astype(float)
    merchant_p /= merchant_p.sum()

    def new_payee(mule=False):
        nonlocal next_mule
        if mule:
            if mule_pool and rng.random() < 0.6:
                return mule_pool[rng.integers(len(mule_pool))]
            next_mule += 1
            pid = f"M{next_mule:06d}"
            mule_pool.append(pid)
            # most mule accounts are freshly opened, but ~30% are 'aged' accounts rented from real people
            payee_age[pid] = int(rng.integers(0, 45)) if rng.random() < 0.7 else int(rng.integers(60, 1500))
        else:
            pid = f"P{rng.integers(0, 10**7):07d}"
            # genuine payees are usually established, but new shops/landlords/friends' accounts exist too
            payee_age.setdefault(pid, int(rng.integers(0, 60)) if rng.random() < 0.12 else int(rng.integers(20, 3000)))
        return pid

    for c in range(n_customers):
        home = CITIES[rng.integers(len(CITIES))]
        typical = float(rng.lognormal(np.log(700), 0.8))
        usual_hour = float(np.clip(rng.normal(14, 3), 8, 21))
        device = f"D{c:05d}a"
        payees = [new_payee() for _ in range(rng.integers(4, 14))]
        rate = rng.uniform(0.4, 2.5)
        fraud_day = int(rng.integers(3, days)) if rng.random() < fraud_victim_rate else None
        fraud_type = rng.choice(["ato", "burst", "collect"], p=[0.4, 0.25, 0.35]) if fraud_day is not None else None
        stealth = rng.random() < 0.35  # 'low and slow' fraud deliberately mimics the victim's normal behaviour

        for d in range(days):
            if rng.random() < 0.002:  # genuine phone change: a known risk signal that is usually benign
                device = f"D{c:05d}{chr(98 + d % 20)}"
            for _ in range(rng.poisson(rate)):
                hour = float(np.clip(rng.normal(usual_hour, 3), 0, 23.99))
                ts = START + pd.Timedelta(days=d, hours=hour)
                pick_new = rng.random() < 0.08
                payee = new_payee() if pick_new else payees[rng.integers(len(payees))]
                if pick_new and rng.random() < 0.3:
                    payees.append(payee)
                amount = round(float(typical * rng.lognormal(0, 0.6)), 2)
                if rng.random() < 0.03:  # occasional big genuine spend (rent, fees)
                    amount = float(rng.choice([15_000, 20_000, 25_000, 30_000, 50_000]))
                u = rng.random()
                kind = "P2M" if u < 0.55 else "COLLECT" if u < 0.61 else "P2P"  # genuine collect requests exist (merchants, friends)
                if kind == "P2M":
                    payee = merchants[rng.choice(len(merchants), p=merchant_p)]
                rows.append((ts, c, payee, amount, kind, device,
                             home if rng.random() < 0.95 else CITIES[rng.integers(len(CITIES))], 0, ""))

            if rng.random() < 0.015:  # genuine burst: splitting a trip/dinner bill with several new contacts
                t = START + pd.Timedelta(days=d, hours=float(np.clip(rng.normal(usual_hour + 4, 2), 0, 23)))
                for _ in range(rng.integers(3, 7)):
                    t = t + pd.Timedelta(minutes=float(rng.uniform(1, 10)))
                    rows.append((t, c, new_payee(), round(float(rng.uniform(200, 3000)), 2), "P2P", device, home, 0, ""))

            if d == fraud_day:
                base = START + pd.Timedelta(days=d, hours=float(rng.uniform(0, 24)))
                if fraud_type == "ato":
                    fdev = f"X{c:05d}" if rng.random() < 0.7 else device  # 30%: remote-access malware on the victim's own phone
                    hour = float(np.clip(rng.normal(usual_hour, 2), 0, 23.9)) if stealth else \
                        float(rng.choice([rng.uniform(0, 5), rng.uniform(8, 23)], p=[0.6, 0.4]))
                    t = START + pd.Timedelta(days=d, hours=hour)
                    city = CITIES[rng.integers(len(CITIES))] if rng.random() < 0.5 else home
                    for k in range(rng.integers(1, 5)):
                        amt = (round(typical * rng.uniform(1.2, 4), 2) if stealth else
                               float(rng.choice(ROUND_AMOUNTS)) if rng.random() < 0.6 else round(typical * rng.uniform(5, 40), 2))
                        t = t + pd.Timedelta(minutes=float(rng.uniform(20, 300) if stealth else rng.uniform(1, 12)))
                        rows.append((t, c, new_payee(mule=True), amt, "P2P", fdev, city, 1, "ato"))
                    device = fdev if rng.random() < 0.2 else device  # sometimes the attacker keeps access
                elif fraud_type == "burst":
                    t = base
                    mules = [new_payee(mule=True) for _ in range(rng.integers(2, 5))]
                    for k in range(rng.integers(2, 4) if stealth else rng.integers(5, 13)):
                        t = t + pd.Timedelta(minutes=float(rng.uniform(15, 90) if stealth else rng.uniform(0.5, 6)))
                        amt = round(float(typical * rng.uniform(1, 3) if stealth else
                                          rng.uniform(1_000, 9_999) if rng.random() < 0.7 else rng.uniform(200, 1_500)), 2)
                        rows.append((t, c, mules[k % len(mules)], amt, "P2P", device, home, 1, "burst"))
                else:  # collect-request scam
                    t = START + pd.Timedelta(days=d, hours=float(np.clip(rng.normal(usual_hour, 2), 8, 22)))
                    m = new_payee(mule=True)
                    for k in range(rng.integers(1, 3)):
                        t = t + pd.Timedelta(minutes=float(rng.uniform(2, 30)))
                        amt = round(typical * rng.uniform(1.5, 5), 2) if stealth else float(rng.choice(ROUND_AMOUNTS[:6]))
                        rows.append((t, c, m, amt, "COLLECT", device, home, 1, "collect"))

    df = pd.DataFrame(rows, columns=["ts", "customer_id", "payee_id", "amount", "txn_type", "device_id", "city",
                                     "is_fraud", "fraud_type"])
    df["payee_account_age_days"] = df["payee_id"].map(payee_age)
    df["ts"] = df["ts"].dt.round("s")
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:07d}" for i in range(len(df))])
    df["customer_id"] = "U" + df["customer_id"].astype(str).str.zfill(5)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=6000)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "transactions.csv"))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = simulate(a.customers, a.days, seed=a.seed)
    df.to_csv(out, index=False)
    print(f"{len(df):,} transactions, {df.is_fraud.sum():,} fraud ({100 * df.is_fraud.mean():.2f}%)")
    print(df[df.is_fraud == 1].fraud_type.value_counts().to_string())
