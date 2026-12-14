-- BigQuery-only (uses RAND(); DuckDB's equivalent is random()).
-- name: size_matched_duplicate_share
-- Raw duplicate shares differ by arm (17.9% treatment vs 4.5% control) only because a
-- duplicate group must sit inside one arm, and the treatment arm is 5.7x larger, so
-- identical feature rows collide more often. Downsampling treatment to the control
-- arm's size removes that effect: if the shares then match, duplicates are a property
-- of the coarse features, not a logging fault in one arm.
WITH base AS (
  SELECT * FROM ${TABLE}
  WHERE treatment = 0 OR RAND() < 2096937 / 11882655
)
SELECT
  treatment,
  SUM(n)                                           AS n_users,
  SUM(CASE WHEN n > 1 THEN n ELSE 0 END) / SUM(n)  AS share_rows_in_duplicate_groups
FROM (
  SELECT treatment, COUNT(*) AS n
  FROM base
  GROUP BY f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
           treatment, conversion, visit, exposure
)
GROUP BY treatment
ORDER BY treatment;
