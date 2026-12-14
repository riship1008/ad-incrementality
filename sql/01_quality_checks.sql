-- Phase 1: data-quality checks on the raw experiment log.
-- Dialect: BigQuery Standard SQL (also runs unchanged in DuckDB).
-- ${TABLE} is replaced by the runner, e.g. `my-project.criteo.criteo_uplift`.

-- name: row_count_and_nulls
SELECT
  COUNT(*)                                        AS n_rows,
  COUNT(*) - COUNT(f0)  + COUNT(*) - COUNT(f1)  + COUNT(*) - COUNT(f2)
  + COUNT(*) - COUNT(f3)  + COUNT(*) - COUNT(f4)  + COUNT(*) - COUNT(f5)
  + COUNT(*) - COUNT(f6)  + COUNT(*) - COUNT(f7)  + COUNT(*) - COUNT(f8)
  + COUNT(*) - COUNT(f9)  + COUNT(*) - COUNT(f10) + COUNT(*) - COUNT(f11)
                                                  AS null_feature_cells,
  COUNT(*) - COUNT(treatment) + COUNT(*) - COUNT(conversion)
  + COUNT(*) - COUNT(visit) + COUNT(*) - COUNT(exposure)
                                                  AS null_label_cells
FROM ${TABLE};

-- name: label_domains
-- Every label must be binary.
SELECT
  SUM(CASE WHEN treatment  NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_treatment,
  SUM(CASE WHEN conversion NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_conversion,
  SUM(CASE WHEN visit      NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_visit,
  SUM(CASE WHEN exposure   NOT IN (0, 1) THEN 1 ELSE 0 END) AS bad_exposure
FROM ${TABLE};

-- name: duplicate_rows
-- Exact duplicates across all 16 columns. Features are anonymised/discretised
-- user signals, so identical rows can be distinct users; we report, not drop.
SELECT
  COUNT(*)            AS duplicated_groups,
  SUM(n)              AS rows_in_duplicated_groups,
  SUM(n) - COUNT(*)   AS excess_rows
FROM (
  SELECT COUNT(*) AS n
  FROM ${TABLE}
  GROUP BY f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
           treatment, conversion, visit, exposure
  HAVING COUNT(*) > 1
);

-- name: logical_consistency
-- Funnel and design rules that must hold in a clean log.
SELECT
  SUM(CASE WHEN conversion = 1 AND visit = 0 THEN 1 ELSE 0 END)    AS conversion_without_visit,
  SUM(CASE WHEN treatment = 0 AND exposure = 1 THEN 1 ELSE 0 END)  AS control_users_exposed
FROM ${TABLE};

-- name: split_and_base_rates
SELECT
  treatment,
  COUNT(*)                         AS n_users,
  COUNT(*) / SUM(COUNT(*)) OVER () AS share_of_users,
  AVG(visit)                       AS visit_rate,
  AVG(conversion)                  AS conversion_rate,
  AVG(exposure)                    AS exposure_rate
FROM ${TABLE}
GROUP BY treatment
ORDER BY treatment;

-- name: duplicate_share_by_arm
-- If duplicates were a logging bug that hit one arm, they could bias the readout.
-- Similar shares across arms => they reflect coarse features, not a pipeline fault.
-- (GROUP BY, not a window: BigQuery can't PARTITION BY FLOAT64 columns.)
SELECT
  treatment,
  SUM(n)                                              AS n_users,
  SUM(CASE WHEN n > 1 THEN n ELSE 0 END) / SUM(n)     AS share_rows_in_duplicate_groups
FROM (
  SELECT treatment, COUNT(*) AS n
  FROM ${TABLE}
  GROUP BY f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
           treatment, conversion, visit, exposure
)
GROUP BY treatment
ORDER BY treatment;
