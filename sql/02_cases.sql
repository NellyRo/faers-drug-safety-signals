-- Case-level deduplication, following FDA's recommendation for the quarterly extracts:
-- a case (caseid) can be re-reported as follow-up versions within and across quarters, so only
-- the latest version is kept (highest caseversion, then latest FDA receipt date, then highest
-- primaryid). Cases listed in any quarter's deleted-case file are removed.

CREATE OR REPLACE TABLE cases AS
WITH ranked AS (
    SELECT
        *,
        row_number() OVER (
            PARTITION BY caseid
            ORDER BY TRY_CAST(caseversion AS INTEGER) DESC NULLS LAST,
                     fda_dt DESC NULLS LAST,
                     TRY_CAST(primaryid AS BIGINT) DESC
        ) AS rn
    FROM raw_demo
)
SELECT
    TRY_CAST(primaryid AS BIGINT)                           AS primaryid,
    caseid,
    TRY_CAST(caseversion AS INTEGER)                        AS caseversion,
    quarter,
    TRY_STRPTIME(fda_dt, '%Y%m%d')::DATE                    AS fda_date,
    -- Age in years; FAERS age units: DEC(ade), YR, MON, WK, DY, HR.
    CASE age_cod
        WHEN 'YR'  THEN TRY_CAST(age AS DOUBLE)
        WHEN 'DEC' THEN TRY_CAST(age AS DOUBLE) * 10
        WHEN 'MON' THEN TRY_CAST(age AS DOUBLE) / 12
        WHEN 'WK'  THEN TRY_CAST(age AS DOUBLE) / 52.18
        WHEN 'DY'  THEN TRY_CAST(age AS DOUBLE) / 365.25
        WHEN 'HR'  THEN TRY_CAST(age AS DOUBLE) / 8766
    END                                                     AS age_years,
    CASE sex WHEN 'F' THEN 'Female' WHEN 'M' THEN 'Male' END AS sex,
    rept_cod                                                AS report_type,
    occp_cod                                                AS reporter_occupation,
    occr_country                                            AS country
FROM ranked
WHERE rn = 1
  AND caseid NOT IN (SELECT caseid FROM raw_deleted);

-- Serious outcomes (death, life-threatening, hospitalisation, disability, congenital anomaly,
-- required intervention, other serious) for the kept versions.
CREATE OR REPLACE TABLE case_outcomes AS
SELECT DISTINCT c.primaryid, o.outc_cod
FROM cases c
JOIN raw_outc o ON TRY_CAST(o.primaryid AS BIGINT) = c.primaryid;
