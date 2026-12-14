-- Daily reported revenue trend (read-only, validated by the agent)
SELECT order_date,
       COUNT(*) AS orders,
       SUM(reported_revenue) AS revenue
FROM orders
GROUP BY order_date
ORDER BY order_date;
