-- Phase 2c: exposure / non-compliance.
-- Not every treated user actually saw an ad. Compare:
--   (a) ITT            treatment vs control (causal, diluted by unexposed users)
--   (b) CACE (Wald/IV) ITT / exposure rate  (causal effect on users who saw ads)
--   (c) naive          exposed vs unexposed (NOT causal: exposure is self-selected)

-- name: exposure_funnel
SELECT
  treatment,
  exposure,
  COUNT(*)        AS n_users,
  AVG(visit)      AS visit_rate,
  AVG(conversion) AS conversion_rate
FROM ${TABLE}
GROUP BY treatment, exposure
ORDER BY treatment, exposure;

-- name: itt_vs_cace_vs_naive
WITH s AS (
  SELECT
    AVG(CASE WHEN treatment = 1 THEN conversion END) AS conv_t,
    AVG(CASE WHEN treatment = 0 THEN conversion END) AS conv_c,
    AVG(CASE WHEN treatment = 1 THEN exposure   END) AS expo_t,
    AVG(CASE WHEN treatment = 0 THEN exposure   END) AS expo_c,
    AVG(CASE WHEN exposure  = 1 THEN conversion END) AS conv_exposed,
    AVG(CASE WHEN exposure  = 0 THEN conversion END) AS conv_unexposed
  FROM ${TABLE}
)
SELECT
  conv_t - conv_c                                   AS itt_conversion,
  expo_t - expo_c                                   AS compliance_rate,
  (conv_t - conv_c) / (expo_t - expo_c)             AS cace_conversion,
  conv_exposed - conv_unexposed                     AS naive_exposed_minus_unexposed,
  (conv_exposed - conv_unexposed) / ((conv_t - conv_c) / (expo_t - expo_c)) AS naive_overstatement_x
FROM s;
