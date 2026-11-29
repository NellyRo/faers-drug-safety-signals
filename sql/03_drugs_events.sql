-- Case-level suspect drugs (as RxNorm ingredients) and reported events (MedDRA preferred terms).
-- Inputs: cases (02), raw_drug, raw_reac, and ingredient_map(name, ingredient), loaded by
-- src/build_database.py from the RxNav cache (one row per string -> ingredient pair).

-- Primary (PS) and secondary (SS) suspect drugs only; concomitant (C) and interacting (I)
-- drugs are not attributed the event. Multi-ingredient products are split on '\' so that
-- each ingredient is counted; strings RxNav cannot resolve are kept as written.
CREATE OR REPLACE TABLE case_drugs AS
WITH suspect AS (
    SELECT TRY_CAST(d.primaryid AS BIGINT) AS primaryid,
           lower(trim(coalesce(nullif(trim(d.prod_ai), ''), d.drugname))) AS prod_ai
    FROM raw_drug d
    WHERE d.role_cod IN ('PS', 'SS')
),
kept AS (
    SELECT s.* FROM suspect s JOIN cases c USING (primaryid)
),
split AS (
    SELECT primaryid, trim(unnest(string_split(replace(prod_ai, '/', '\'), '\'))) AS name
    FROM kept
)
SELECT DISTINCT s.primaryid, coalesce(m.ingredient, s.name) AS ingredient,
       (m.ingredient IS NOT NULL) AS rxnorm_mapped
FROM split s
LEFT JOIN ingredient_map m ON m.name = s.name
WHERE s.name <> '';

CREATE OR REPLACE TABLE case_events AS
SELECT DISTINCT c.primaryid, trim(r.pt) AS pt
FROM raw_reac r
JOIN cases c ON TRY_CAST(r.primaryid AS BIGINT) = c.primaryid
WHERE trim(coalesce(r.pt, '')) <> '';

-- The analysis population: cases with at least one suspect drug and at least one event.
CREATE OR REPLACE TABLE analysis_cases AS
SELECT primaryid FROM (SELECT DISTINCT primaryid FROM case_drugs)
INTERSECT
SELECT primaryid FROM (SELECT DISTINCT primaryid FROM case_events);
