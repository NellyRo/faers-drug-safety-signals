-- Case counts for disproportionality analysis.
--   n11 = cases reporting drug D and event E      n1. = cases reporting drug D (any event)
--   n.1 = cases reporting event E (any drug)       N   = all cases in the analysis population
-- The 2x2 table for (D, E) is a = n11, b = n1. - n11, c = n.1 - n11, d = N - a - b - c.

CREATE OR REPLACE TABLE drug_totals AS
SELECT cd.ingredient, count(DISTINCT cd.primaryid) AS n_drug
FROM case_drugs cd JOIN analysis_cases USING (primaryid)
GROUP BY 1;

CREATE OR REPLACE TABLE event_totals AS
SELECT ce.pt, count(DISTINCT ce.primaryid) AS n_event
FROM case_events ce JOIN analysis_cases USING (primaryid)
GROUP BY 1;

CREATE OR REPLACE TABLE pair_counts AS
SELECT cd.ingredient, ce.pt, count(*) AS n11
FROM case_drugs cd
JOIN case_events ce USING (primaryid)
JOIN analysis_cases USING (primaryid)
GROUP BY 1, 2;

CREATE OR REPLACE TABLE contingency AS
SELECT
    p.ingredient, p.pt, p.n11, d.n_drug, e.n_event,
    (SELECT count(*) FROM analysis_cases) AS n_total
FROM pair_counts p
JOIN drug_totals d USING (ingredient)
JOIN event_totals e USING (pt);

-- Outcome-level counts for grouped events (a case counts once if it reports any PT in the
-- group). outcome_pt(outcome, pt) is loaded by src/build_database.py from src/outcomes.py.
CREATE OR REPLACE TABLE outcome_cases AS
SELECT DISTINCT o.outcome, ce.primaryid
FROM case_events ce
JOIN outcome_pt o ON lower(o.pt) = lower(ce.pt)
JOIN analysis_cases USING (primaryid);

CREATE OR REPLACE TABLE outcome_contingency AS
WITH n11 AS (
    SELECT cd.ingredient, oc.outcome, count(DISTINCT oc.primaryid) AS n11
    FROM outcome_cases oc JOIN case_drugs cd USING (primaryid)
    GROUP BY 1, 2
),
ev AS (SELECT outcome, count(*) AS n_event FROM outcome_cases GROUP BY 1)
SELECT d.ingredient, ev.outcome, coalesce(n11.n11, 0) AS n11, d.n_drug, ev.n_event,
       (SELECT count(*) FROM analysis_cases) AS n_total
FROM drug_totals d
CROSS JOIN ev
LEFT JOIN n11 ON n11.ingredient = d.ingredient AND n11.outcome = ev.outcome;
