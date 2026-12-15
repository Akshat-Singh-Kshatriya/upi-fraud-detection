from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from fraud import train as train_mod
from fraud.features import FEATURES, FeatureStore
from fraud.rules import evaluate as eval_rules
from fraud.simulate import simulate

T0 = datetime(2026, 11, 1, 12, 0)


def txn(minutes, payee="P1", amount=500.0, device="D1", city="Mumbai", kind="P2P", age=400):
    return {"customer_id": "U1", "payee_id": payee, "amount": amount, "device_id": device, "city": city,
            "txn_type": kind, "payee_account_age_days": age, "ts": T0 + timedelta(minutes=minutes)}


# ---------- feature store ----------

def test_features_use_only_the_past():
    fs = FeatureStore()
    f = fs.features(txn(0))
    assert f["history_count"] == 0 and f["txn_count_24h"] == 0  # nothing known yet
    fs.update(txn(0))
    f2 = fs.features(txn(10))
    assert f2["history_count"] == 1 and f2["txn_count_1h"] == 1 and f2["is_new_payee"] == 0


def test_velocity_and_new_payee_window():
    fs = FeatureStore()
    for i in range(4):
        t = txn(i * 5, payee=f"N{i}")
        fs.update(t, fs.features(t)["is_new_payee"])
    f = fs.features(txn(25, payee="N9"))
    assert f["txn_count_1h"] == 4 and f["new_payees_1h"] == 5
    later = fs.features(txn(60 * 25, payee="N10"))  # 25 hours later: windows have emptied
    assert later["txn_count_1h"] == 0 and later["txn_count_24h"] == 0


def test_new_device_and_amount_spike():
    fs = FeatureStore()
    for i in range(10):
        fs.update(txn(i * 600, amount=400 + i))
    f = fs.features(txn(7000, payee="MULE", amount=40_000, device="EVIL"))
    assert f["is_new_device"] == 1 and f["new_device_new_payee"] == 1
    assert f["amount_vs_max"] > 50 and f["amount_z"] > 3


# ---------- rules ----------

def test_rules():
    fs = FeatureStore()
    for i in range(10):
        fs.update(txn(i * 600, amount=1000))
    decision, hits = eval_rules(fs.features(txn(7000, payee="MULE", amount=20_000, device="EVIL")))
    assert decision == "BLOCK" and hits[0]["rule"] == "R1_ATO_PATTERN"
    decision, hits = eval_rules(fs.features(txn(7000, payee="M2", amount=10_000, kind="COLLECT", age=3)))
    assert decision == "STEP_UP" and any(h["rule"] == "R3_COLLECT_TO_NEW_ACCOUNT" for h in hits)
    assert eval_rules(fs.features(txn(7000, amount=900)))[0] == "ALLOW"


# ---------- model ----------

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fraud")
    train_mod.MODELS = tmp
    df = simulate(n_customers=1500, days=30, seed=11)
    return train_mod.train(df)


def test_simulator_fraud_rate():
    df = simulate(n_customers=800, days=30, seed=5)
    assert 0.002 < df.is_fraud.mean() < 0.03
    assert set(df.loc[df.is_fraud == 1, "fraud_type"]) == {"ato", "burst", "collect"}
    assert df.ts.is_monotonic_increasing


def test_model_quality_on_future_data(trained):
    m = trained["metrics"]
    assert m["pr_auc"] > 0.5, m
    assert m["recall_txn"] > 0.7, m
    assert m["genuine_challenged_pct"] < 3.0, m   # under 3% of genuine payments get an extra check
    assert m["recall_txn"] >= m["recall_rules_only"]  # the model adds value over rules alone
    assert trained["thresholds"]["block"] > trained["thresholds"]["step_up"]


def test_payee_network_feature_counts_other_senders():
    fs = FeatureStore()
    for i, cust in enumerate(["U1", "U2", "U3"]):
        t = {**txn(i), "customer_id": cust, "payee_id": "MULE"}
        fs.update(t)
    assert fs.features({**txn(10), "customer_id": "U4", "payee_id": "MULE"})["payee_distinct_senders"] == 3
    assert fs.features({**txn(10), "customer_id": "U1", "payee_id": "MULE"})["payee_distinct_senders"] == 2


# ---------- deep learning ----------

def test_sequence_index_only_looks_back_within_customer():
    from fraud.deep import SEQ_LEN, prepare
    df = pd.DataFrame({"ts": pd.date_range("2026-11-01", periods=12, freq="h"),
                       "customer_id": ["A", "B"] * 6, "is_fraud": 0})
    X = pd.DataFrame(np.random.default_rng(0).random((12, len(FEATURES))), columns=FEATURES)
    _, idx, _, _ = prepare(df, X)
    assert idx.shape == (12, SEQ_LEN)
    for i in range(12):
        row = idx[i][idx[i] >= 0]
        assert row[-1] == i                                    # last step is the current payment
        assert (df.customer_id[row] == df.customer_id[i]).all()  # never mixes customers
        assert (np.diff(row) > 0).all()                        # strictly past -> present


def test_gru_and_autoencoder_shapes():
    import torch
    from fraud.deep import AutoEncoder, SeqFraudNet
    n = len(FEATURES)
    assert SeqFraudNet(n)(torch.zeros(4, 8, n)).shape == (4,)
    assert AutoEncoder(n)(torch.zeros(4, n)).shape == (4, n)


# ---------- SQL parity ----------

def _db_ready():
    try:
        from fraud.db import connect
        with connect() as c:
            return c.execute("SELECT to_regclass('fraud.transactions')").fetchone()[0] is not None
    except Exception:
        return False


@pytest.mark.skipif(not _db_ready(), reason="run python -m fraud.db first")
def test_sql_velocity_matches_python_feature_store():
    from fraud.db import DATABASE_URL, connect, named_queries, query_df
    from fraud.train import DATA
    with connect() as c:
        sql = query_df(c, named_queries()["velocity_features"]).set_index("txn_id")
    df = pd.read_csv(DATA / "transactions.csv", parse_dates=["ts"]).sort_values("ts", kind="stable").reset_index(drop=True)
    py = FeatureStore().featurise_history(df).set_index(df["txn_id"])
    sql = sql.loc[py.index]
    # identical except for payments sharing the exact same second (window "peers"), which are vanishingly rare
    assert (sql["txn_count_1h"].astype(int) == py["txn_count_1h"]).mean() > 0.999
    assert (sql["txn_count_24h"].astype(int) == py["txn_count_24h"]).mean() > 0.999


# ---------- end-to-end scorer ----------

@pytest.mark.skipif(not (train_mod.ROOT / "models" / "fraud_xgb.json").exists(), reason="run python -m fraud.train first")
def test_scorer_allows_normal_and_stops_takeover():
    from fraud.scorer import FraudScorer
    s = FraudScorer()
    hist = pd.read_csv(train_mod.ROOT / "data" / "transactions.csv", parse_dates=["ts"])
    legit = hist[hist.is_fraud == 0]
    cust = legit.customer_id.value_counts().index[0]
    mine = legit[legit.customer_id == cust]
    t = hist.ts.max() + timedelta(hours=10)
    ok = s.score({"customer_id": cust, "payee_id": mine.payee_id.mode()[0], "amount": float(mine.amount.median()),
                  "txn_type": "P2M", "device_id": mine.device_id.iloc[-1], "city": mine.city.mode()[0], "ts": t})
    assert ok["decision"] == "ALLOW" and ok["top_reasons"] == []
    bad = s.score({"customer_id": cust, "payee_id": "MULE-X", "amount": 49_999.0, "txn_type": "P2P",
                   "device_id": "NEW-PHONE", "city": "Kolkata", "payee_account_age_days": 10,
                   "ts": t.replace(hour=2) + timedelta(days=1)})
    assert bad["decision"] == "BLOCK" and bad["top_reasons"] and bad["customer_message"]
    with pytest.raises(ValueError):
        s.score({"customer_id": cust, "amount": 10})  # missing fields
