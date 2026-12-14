-- Phase 2b: intent-to-treat readout for visit and conversion.
-- Two-proportion z-test (pooled SE) + 95% CI on the absolute lift (unpooled SE).
-- p-values are converted from z in Python; everything else is pure SQL.

-- name: readout
WITH arms AS (
  SELECT
    SUM(CASE WHEN treatment = 1 THEN 1 ELSE 0 END)          AS n_t,
    SUM(CASE WHEN treatment = 0 THEN 1 ELSE 0 END)          AS n_c,
    SUM(CASE WHEN treatment = 1 THEN visit ELSE 0 END)      AS visit_t,
    SUM(CASE WHEN treatment = 0 THEN visit ELSE 0 END)      AS visit_c,
    SUM(CASE WHEN treatment = 1 THEN conversion ELSE 0 END) AS conv_t,
    SUM(CASE WHEN treatment = 0 THEN conversion ELSE 0 END) AS conv_c
  FROM ${TABLE}
),
long AS (
  SELECT 'visit' AS metric, n_t, n_c, visit_t AS x_t, visit_c AS x_c FROM arms
  UNION ALL
  SELECT 'conversion', n_t, n_c, conv_t, conv_c FROM arms
),
rates AS (
  SELECT
    metric, n_t, n_c, x_t, x_c,
    x_t / n_t                  AS p_t,
    x_c / n_c                  AS p_c,
    (x_t + x_c) / (n_t + n_c)  AS p_pool
  FROM long
)
SELECT
  metric, n_t, n_c, x_t, x_c, p_t, p_c,
  p_t - p_c                                                         AS abs_lift,
  p_t / p_c - 1                                                     AS rel_lift,
  (p_t - p_c) - 1.959964 * SQRT(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c) AS abs_ci_low,
  (p_t - p_c) + 1.959964 * SQRT(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c) AS abs_ci_high,
  (p_t - p_c) / SQRT(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))   AS z
FROM rates
ORDER BY metric DESC;
