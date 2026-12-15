-- Fraud analytics queries. Each is named with "-- name:" so fraud/sql_reports.py can run them.

-- name: velocity_features
-- Real-time velocity features computed with time-RANGE window functions (used for the parity check vs Python)
SELECT txn_id,
       COUNT(*) OVER w1h - 1                                                     AS txn_count_1h,
       COUNT(*) OVER w24h - 1                                                    AS txn_count_24h,
       EXTRACT(EPOCH FROM ts - LAG(ts) OVER (PARTITION BY customer_id ORDER BY ts, txn_id)) / 60 AS mins_since_last
FROM fraud.transactions
WINDOW w1h  AS (PARTITION BY customer_id ORDER BY ts RANGE BETWEEN INTERVAL '1 hour'   PRECEDING AND CURRENT ROW),
       w24h AS (PARTITION BY customer_id ORDER BY ts RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW);

-- name: fraud_by_hour
-- When does fraud happen? Fraud rate and value by hour of day
SELECT EXTRACT(HOUR FROM ts)::int                         AS hour,
       COUNT(*)                                           AS txns,
       SUM(is_fraud)                                      AS fraud_txns,
       ROUND(100.0 * AVG(is_fraud), 3)                    AS fraud_rate_pct,
       ROUND(SUM(amount) FILTER (WHERE is_fraud = 1))     AS fraud_value
FROM fraud.transactions
GROUP BY 1
ORDER BY 1;

-- name: fraud_by_type_and_payee_age
-- Collect requests to young accounts are the scam hot-spot
SELECT txn_type,
       CASE WHEN payee_account_age_days < 30 THEN '1. < 30 days'
            WHEN payee_account_age_days < 180 THEN '2. 30-180 days' ELSE '3. 180+ days' END AS payee_age,
       COUNT(*)                                           AS txns,
       ROUND(100.0 * AVG(is_fraud), 3)                    AS fraud_rate_pct
FROM fraud.transactions
GROUP BY 1, 2
ORDER BY 1, 2;

-- name: mule_account_candidates
-- Mule hunting: young accounts receiving money from many unrelated customers
WITH payee_stats AS (
    SELECT payee_id,
           MAX(payee_account_age_days)                    AS account_age_days,
           COUNT(DISTINCT customer_id)                    AS distinct_senders,
           COUNT(*)                                       AS inbound_txns,
           SUM(amount)                                    AS inbound_value,
           MAX(ts) - MIN(ts)                              AS active_span,
           AVG(is_fraud)                                  AS confirmed_fraud_share
    FROM fraud.transactions
    WHERE txn_type <> 'P2M'
    GROUP BY payee_id
)
SELECT payee_id, account_age_days, distinct_senders, inbound_txns, ROUND(inbound_value) AS inbound_value,
       active_span, ROUND(100 * confirmed_fraud_share, 1) AS confirmed_fraud_pct,
       DENSE_RANK() OVER (ORDER BY distinct_senders DESC, inbound_value DESC) AS risk_rank
FROM payee_stats
WHERE distinct_senders >= 3 AND account_age_days < 365
ORDER BY risk_rank
LIMIT 25;

-- name: daily_fraud_loss
-- Daily fraud losses with running total and 7-day moving average
WITH daily AS (
    SELECT ts::date AS day, SUM(amount) FILTER (WHERE is_fraud = 1) AS fraud_value, COUNT(*) AS txns
    FROM fraud.transactions GROUP BY 1
)
SELECT day, txns, ROUND(COALESCE(fraud_value, 0)) AS fraud_value,
       ROUND(SUM(COALESCE(fraud_value, 0)) OVER (ORDER BY day))                                       AS cumulative_loss,
       ROUND(AVG(COALESCE(fraud_value, 0)) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)) AS loss_7d_avg
FROM daily
ORDER BY day;

-- name: new_device_first_payee
-- Account-takeover signature: first payment from a never-seen device going to a never-paid payee
WITH flagged AS (
    SELECT t.*,
           ROW_NUMBER() OVER (PARTITION BY customer_id, device_id ORDER BY ts) = 1 AS first_on_device,
           ROW_NUMBER() OVER (PARTITION BY customer_id, payee_id  ORDER BY ts) = 1 AS first_to_payee,
           ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY ts)          > 1 AS has_history
    FROM fraud.transactions t
)
SELECT (first_on_device AND has_history) AS new_device,
       first_to_payee                    AS new_payee,
       COUNT(*)                          AS txns,
       ROUND(100.0 * AVG(is_fraud), 2)   AS fraud_rate_pct
FROM flagged
GROUP BY 1, 2
ORDER BY 4 DESC;
