-- Phase 2a: sample ratio mismatch (SRM).
-- The campaign was designed to hold out ~15% of users (Diemert et al., 2018).
-- Chi-square goodness-of-fit, 1 d.o.f.; p-value is computed from chi2 in Python
-- (BigQuery has no chi-square CDF). Rule of thumb: chi2 > 10.83 <=> p < 0.001.

-- name: srm
WITH counts AS (
  SELECT
    SUM(CASE WHEN treatment = 1 THEN 1 ELSE 0 END) AS n_treatment,
    SUM(CASE WHEN treatment = 0 THEN 1 ELSE 0 END) AS n_control,
    COUNT(*)                                       AS n
  FROM ${TABLE}
)
SELECT
  n_treatment,
  n_control,
  n_treatment / n                                          AS observed_treatment_share,
  0.85                                                     AS intended_treatment_share,
  POW(n_treatment - 0.85 * n, 2) / (0.85 * n)
    + POW(n_control - 0.15 * n, 2) / (0.15 * n)            AS chi2
FROM counts;
