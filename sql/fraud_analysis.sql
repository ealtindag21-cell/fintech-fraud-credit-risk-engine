-- ============================================================================
-- European FinTech Payment Fraud & Risk SQL Analytics
-- Database: data/fintech_transactions.db (SQLite)
-- ============================================================================

-- 1. Executive Portfolio Fraud Summary
SELECT
    COUNT(*) AS total_transactions,
    SUM(is_fraud) AS fraud_transactions,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(SUM(amount_eur), 2) AS total_volume_eur,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_eur ELSE 0 END), 2) AS fraud_loss_eur,
    ROUND(100.0 * SUM(CASE WHEN is_fraud = 1 THEN amount_eur ELSE 0 END) / SUM(amount_eur), 2) AS fraud_volume_bps_pct
FROM transactions;

-- 2. Fraud Exposure by Merchant Category (MCC)
SELECT
    merchant_category,
    COUNT(*) AS tx_count,
    SUM(is_fraud) AS fraud_count,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(AVG(amount_eur), 2) AS avg_ticket_eur,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_eur ELSE 0 END), 2) AS fraud_loss_eur
FROM transactions
GROUP BY merchant_category
ORDER BY fraud_loss_eur DESC;

-- 3. Cross-Border & Card-Not-Present (CNP) Risk Matrix
SELECT
    CASE WHEN is_cross_border = 1 THEN 'Cross-Border' ELSE 'Domestic' END AS geo_type,
    CASE WHEN is_card_present = 1 THEN 'Card Present (POS)' ELSE 'Card-Not-Present (Online)' END AS channel,
    COUNT(*) AS tx_count,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_eur ELSE 0 END), 2) AS fraud_loss_eur
FROM transactions
GROUP BY geo_type, channel
ORDER BY fraud_rate_pct DESC;

-- 4. Velocity & Device Risk Signal Analysis
SELECT
    CASE
        WHEN tx_velocity_24h <= 2 THEN '1. Low (0-2 tx/24h)'
        WHEN tx_velocity_24h <= 5 THEN '2. Medium (3-5 tx/24h)'
        ELSE '3. High Burst (6+ tx/24h)'
    END AS velocity_band,
    CASE WHEN device_trust_score < 40 THEN 'Low Device Trust (<40)' ELSE 'Trusted Device (>=40)' END AS device_status,
    COUNT(*) AS tx_count,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct
FROM transactions
GROUP BY velocity_band, device_status
ORDER BY velocity_band, device_status;

-- 5. European Corridor Breakdown (Issuing Country)
SELECT
    country,
    COUNT(*) AS tx_count,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 2) AS fraud_rate_pct,
    ROUND(SUM(amount_eur), 2) AS total_volume_eur,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount_eur ELSE 0 END), 2) AS fraud_loss_eur
FROM transactions
GROUP BY country
ORDER BY fraud_loss_eur DESC;

-- 6. High-Value Suspicious Transactions Queue (CTE + Window Function)
WITH flagged_alerts AS (
    SELECT
        tx_id,
        country,
        merchant_category,
        amount_eur,
        tx_velocity_24h,
        device_trust_score,
        is_cross_border,
        RANK() OVER (
            PARTITION BY country
            ORDER BY amount_eur DESC, tx_velocity_24h DESC
        ) AS country_risk_rank
    FROM transactions
    WHERE (is_cross_border = 1 AND device_trust_score < 45)
       OR tx_velocity_24h >= 6
)
SELECT
    tx_id,
    country,
    merchant_category,
    amount_eur,
    tx_velocity_24h,
    device_trust_score,
    country_risk_rank
FROM flagged_alerts
WHERE country_risk_rank <= 5
ORDER BY country, country_risk_rank;
