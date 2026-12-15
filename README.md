# Real-time UPI fraud detection: XGBoost + rules + deep learning (GRU, autoencoder) + PostgreSQL

A fraud engine (`FraudScorer` in `fraud/scorer.py`, plain Python) that scores each UPI payment in **~1 to 2 ms** and returns **ALLOW / STEP_UP (extra confirmation) / BLOCK**
with plain-language reasons. It covers three real Indian scam patterns: **account takeover / SIM swap**, **remote-access
payment bursts**, and **"approve this collect request" social engineering**, including mule-account rings.

## Results (test window = last 5 days, 45,719 payments, 151 fraud; model never saw these days)

| Model | ROC-AUC | PR-AUC | Recall @ 2% alert budget | Fraud ₹ caught @ 2% |
|---|---|---|---|---|
| **XGBoost + rules (production)** | **0.999** | **0.952** | **98.7%** | **99.9%** |
| GRU over the last 8 payments (PyTorch) | 0.997 | 0.792 | 96.7% | 98.6% |
| Autoencoder, **no fraud labels** (PyTorch) | 0.924 | 0.143 | 45.0% | 68.7% |
| Ensemble XGBoost + GRU | 0.999 | 0.914 | 98.7% | 98.9% |

Production decision policy on the same test window:
- **94% of fraud transactions caught**, 97.7% of fraud value.
- Only **1.7% of genuine payments get an extra confirmation**, and just 10 of 45,568 genuine payments were blocked.
- **Rules alone catch only 23.8%**: the model adds the subtle cases ("low-and-slow" fraud that mimics normal behaviour).
- Thresholds were chosen by **cost**: missed-fraud ₹ vs ₹25 friction per unnecessary step-up. BLOCK only above 85% precision.

**Why XGBoost stays in production:** it is the most accurate here, has ~1 ms latency, and gives per-payment SHAP reasons
that ops teams and the customer message can use. The **GRU** reaches 97% recall from raw sequences, which makes it a
strong challenger. The **autoencoder** catches 45% of fraud with zero labels, a safety net for brand-new scam types
before any chargebacks arrive.

## SQL (PostgreSQL) highlights (`sql/02_analysis.sql`, output in `reports/sql_insights.md`)
- **Velocity features with time-RANGE windows:** `COUNT(*) OVER (PARTITION BY customer_id ORDER BY ts RANGE INTERVAL '1 hour' PRECEDING)`. A test proves the SQL matches the Python feature store on 275k payments (>99.9% identical).
- **Mule hunting:** young accounts receiving from many unrelated customers. The top 25 candidates are all confirmed mules.
- **ATO signature:** first payment from a new device to a new payee has a 38% fraud rate vs 0.2% baseline.
- Daily loss with running totals and 7-day moving averages; fraud by hour and by payee-account age.

## Architecture
```
simulate.py ─► transactions.csv ─COPY─► PostgreSQL (fraud.transactions) ─► analysis SQL / velocity parity
                    │
features.py  FeatureStore: point-in-time features, SAME code offline & online (no train/serve skew, no leakage)
                    │        velocity 1h/24h · new payee/device · payee network (distinct senders) · amount z-score · hour profile
train.py     time split 20/5/5 days → XGBoost → cost-based thresholds → rules (rules.py) → metrics
deep.py      GRU sequence model · autoencoder · ensemble → models/dl_comparison.json
scorer.py    FraudScorer.score(payment) → features → model → rules → decision + SHAP reasons + customer message
demo.py      scores 3 payments: normal, collect scam, account takeover
```

### How one payment is scored (`fraud/scorer.py`)
1. **Features** from the customer's history: is this payee new? device new? how many payments in the last hour? is the amount unusual?
2. **Model**: XGBoost gives a fraud probability.
3. **Decision**: probability vs cost-based thresholds, plus hard business rules; the stricter wins.
4. **Explanation**: SHAP values give the top reasons ("payee account opened 5 days ago").
5. **Update history**, so the next payment sees this one.

In a bank this function would sit behind the payment switch; wrapping it in a web service is an engineering detail.

## Run it
```powershell
pip install -r requirements.txt
python -m fraud.simulate     # 275k payments, 0.33% fraud
python -m fraud.train        # XGBoost + thresholds
python -m fraud.deep         # GRU + autoencoder benchmark (~1 min on CPU)
$env:DATABASE_URL = "postgresql://postgres:<your-password>@localhost:5432/bankml"; python -m fraud.db
python demo.py               # normal payment vs collect scam vs account takeover
pytest                       # 11 tests
```

## Honest limitations
- **Synthetic data:** real fraud data is confidential. Simulated fraud is cleaner than reality, so absolute scores are optimistic; the *relative* comparisons (rules vs model, XGBoost vs DL, cost trade-offs) are the point.
- **Label delay:** real fraud labels arrive weeks later via complaints and chargebacks. Production would retrain on matured labels and use the autoencoder in the meantime.
- **Next steps:** graph features (payee-to-payee money flow), streaming with Kafka/Flink, and adversarial drift monitoring.
