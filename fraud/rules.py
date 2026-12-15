"""Deterministic rules that run alongside the model.

Rules catch known patterns instantly and are easy for audit/compliance to read;
the model catches the subtle combinations rules miss. Final decision = the stricter
of the two.
"""
SEVERITY = {"ALLOW": 0, "STEP_UP": 1, "BLOCK": 2}

RULES = [
    ("R1_ATO_PATTERN", "BLOCK",
     "New device + first-time payee + amount ≥ 5× customer's largest past payment",
     lambda f: f["new_device_new_payee"] == 1 and f["amount_vs_max"] >= 5 and f["history_count"] >= 5),
    ("R2_PAYEE_BURST", "STEP_UP",
     "≥ 4 different new payees paid within 1 hour",
     lambda f: f["new_payees_1h"] >= 4),
    ("R3_COLLECT_TO_NEW_ACCOUNT", "STEP_UP",
     "Collect request ≥ ₹5,000 from a payee account opened < 30 days ago",
     lambda f: f["type_collect"] == 1 and f["amount"] >= 5_000 and f["payee_account_age_days"] < 30),
    ("R4_LARGE_NEW_PAYEE", "STEP_UP",
     "≥ ₹1,00,000 to a first-time payee (cooling-period check)",
     lambda f: f["is_new_payee"] == 1 and f["amount"] >= 100_000),
    ("R5_VELOCITY", "STEP_UP",
     "6th (or later) payment within 1 hour",
     lambda f: f["txn_count_1h"] >= 5),
]


def evaluate(features: dict) -> tuple[str, list[dict]]:
    hits = [{"rule": rid, "action": act, "description": desc} for rid, act, desc, cond in RULES if cond(features)]
    decision = max((h["action"] for h in hits), key=SEVERITY.get, default="ALLOW")
    return decision, hits


def stricter(a: str, b: str) -> str:
    return a if SEVERITY[a] >= SEVERITY[b] else b
