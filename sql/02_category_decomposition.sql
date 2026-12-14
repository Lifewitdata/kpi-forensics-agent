-- Category decomposition: orders, revenue, revenue per order
SELECT category,
       COUNT(*) AS orders,
       SUM(reported_revenue) AS revenue,
       SUM(reported_revenue) / NULLIF(COUNT(*), 0) AS revenue_per_order
FROM orders
GROUP BY category
ORDER BY revenue DESC;
