"""Score three payments for one customer and print the decisions.  Run:  python demo.py"""
import json
import sys
from datetime import timedelta

import pandas as pd

from fraud.scorer import FraudScorer
from fraud.train import DATA

sys.stdout.reconfigure(encoding="utf-8")

hist = pd.read_csv(DATA / "transactions.csv", parse_dates=["ts"])
legit = hist[hist.is_fraud == 0]
cust = legit.customer_id.value_counts().index[0]  # a customer with plenty of history
mine = legit[legit.customer_id == cust]
device, city = mine.device_id.iloc[-1], mine.city.mode()[0]
usual_payee = mine.payee_id.mode()[0]

scorer = FraudScorer()
print(f"Customer {cust}: {len(mine)} past payments, typical ₹{mine.amount.median():,.0f}")


def show(title, ts, **payment):
    r = scorer.score({"customer_id": cust, "city": city, "ts": ts, **payment})
    print(f"\n=== {title} ===")
    print(f"decision={r['decision']}  score={r['fraud_score']}  latency={r['latency_ms']} ms")
    for h in r["rules_triggered"]:
        print(f"  rule  {h['rule']}: {h['description']} -> {h['action']}")
    for x in r["top_reasons"]:
        print(f"  model {x['why']} (value {x['value']}, impact +{x['impact']})")
    if r["customer_message"]:
        print(f"  message to customer: {r['customer_message']}")


t = hist.ts.max() + timedelta(hours=10)
show("Normal payment to a regular payee", t, payee_id=usual_payee, amount=round(mine.amount.median(), 2),
     device_id=device, txn_type="P2M", payee_account_age_days=900)
t += timedelta(hours=3)
show("Collect-request scam: new 5-day-old payee, round amount", t, payee_id="M900001", amount=24_999,
     device_id=device, txn_type="COLLECT", payee_account_age_days=5)
t = t.replace(hour=2, minute=10) + timedelta(days=1)
show("Account takeover: new phone at 2 AM, ₹49,999 to a new payee", t, payee_id="M900002", amount=49_999,
     device_id="ATTACKER-PHONE", txn_type="P2P", payee_account_age_days=12, city="Kolkata")
print("\nTest-set recall by fraud type:", json.dumps(scorer.metrics["recall_by_fraud_type"]))
