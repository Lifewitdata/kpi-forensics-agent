-- Data-quality profile: duplicates and null customer ids
SELECT COUNT(*) AS rows_total,
       COUNT(DISTINCT order_id) AS distinct_orders,
       SUM(CASE WHEN customer_id IS NULL THEN 1 ELSE 0 END) AS null_customers
FROM orders;
