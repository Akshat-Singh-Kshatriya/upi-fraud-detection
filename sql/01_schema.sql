-- UPI transaction log (one row per payment) as a fraud team's warehouse would hold it
DROP SCHEMA IF EXISTS fraud CASCADE;
CREATE SCHEMA fraud;

CREATE TABLE fraud.transactions (
    txn_id                  text PRIMARY KEY,
    ts                      timestamp NOT NULL,
    customer_id             text NOT NULL,
    payee_id                text NOT NULL,
    amount                  numeric(14, 2) NOT NULL CHECK (amount > 0),
    txn_type                text NOT NULL CHECK (txn_type IN ('P2P', 'P2M', 'COLLECT')),
    device_id               text NOT NULL,
    city                    text NOT NULL,
    is_fraud                smallint NOT NULL,      -- confirmed later via chargeback / customer complaint
    fraud_type              text,
    payee_account_age_days  int NOT NULL
);
CREATE INDEX ON fraud.transactions (customer_id, ts);
CREATE INDEX ON fraud.transactions (payee_id, ts);
