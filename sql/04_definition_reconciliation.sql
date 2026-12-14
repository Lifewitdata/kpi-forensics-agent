-- Definition reconciliation: reported revenue vs recomputed net completed
SELECT SUM(reported_revenue) AS reported_revenue,
       SUM(CASE WHEN status = 'completed' THEN net_revenue ELSE 0 END)
           AS recomputed_net_completed
FROM orders;
