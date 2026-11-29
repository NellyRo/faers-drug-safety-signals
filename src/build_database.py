"""Build data/faers.duckdb: load FAERS, deduplicate, normalise drugs and count drug-event pairs.

All data work is SQL (sql/01-04). Python only loads two small lookup tables into DuckDB (the
RxNav ingredient map and the outcome PT groups) and writes the processing summary.

Usage: python src/build_database.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from outcomes import outcome_pt_rows  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
DB_PATH = REPO_ROOT / "data" / "faers.duckdb"
SQL_DIR = REPO_ROOT / "sql"
SUMMARY = REPO_ROOT / "reports" / "processing_summary.json"
SQL_FILES = ["01_load.sql", "02_cases.sql", "03_drugs_events.sql", "04_contingency.sql"]

log = logging.getLogger("build")


def sql_statements(path: Path, params: dict[str, str]) -> list[str]:
    """Split a .sql file into statements after removing comments and filling {{placeholders}}."""
    sql = path.read_text()
    for key, value in params.items():
        sql = sql.replace("{{" + key + "}}", value)
    if re.search(r"\{\{\w+\}\}", sql):
        raise ValueError(f"unfilled placeholder in {path.name}")
    sql = re.sub(r"--[^\n]*", "", sql)
    return [s.strip() for s in re.split(r";\s*(?:\n|$)", sql) if s.strip()]


def run_sql(con: duckdb.DuckDBPyConnection, name: str, params: dict[str, str]) -> None:
    for stmt in sql_statements(SQL_DIR / name, params):
        con.execute(stmt)


def load_lookups(con: duckdb.DuckDBPyConnection, rxnav_cache: Path) -> None:
    cache = json.loads(rxnav_cache.read_text())
    rows = [(name, ing) for name, ings in cache.items() for ing in ings]
    con.execute("CREATE OR REPLACE TABLE ingredient_map (name VARCHAR, ingredient VARCHAR)")
    con.executemany("INSERT INTO ingredient_map VALUES (?, ?)", rows)
    con.execute("CREATE OR REPLACE TABLE outcome_pt (outcome VARCHAR, pt VARCHAR)")
    con.executemany("INSERT INTO outcome_pt VALUES (?, ?)", outcome_pt_rows())


def summarise(con: duckdb.DuckDBPyConnection) -> dict:
    q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
    rejects = {t: q(f"SELECT count(*) FROM rejects_{t}") for t in ("demo", "drug", "reac", "outc")}
    per_quarter = con.execute(
        "SELECT quarter, count(*) FROM raw_demo GROUP BY 1 ORDER BY 1").fetchall()
    missing_pts = con.execute("""
        SELECT o.outcome, o.pt FROM outcome_pt o
        WHERE lower(o.pt) NOT IN (SELECT lower(pt) FROM event_totals) ORDER BY 1, 2""").fetchall()
    return {
        "quarters": [qtr for qtr, _ in per_quarter],
        "report_versions_loaded": q("SELECT count(*) FROM raw_demo"),
        "report_versions_per_quarter": dict(per_quarter),
        "rejected_rows": rejects,
        "distinct_caseids": q("SELECT count(DISTINCT caseid) FROM raw_demo"),
        "deleted_caseids_listed": q("SELECT count(*) FROM raw_deleted"),
        "cases_after_dedup": q("SELECT count(*) FROM cases"),
        "analysis_cases": q("SELECT count(*) FROM analysis_cases"),
        "suspect_drug_rows_kept": q("SELECT count(*) FROM case_drugs"),
        "share_suspect_drug_rows_rxnorm_mapped": q(
            "SELECT avg(rxnorm_mapped::INT) FROM case_drugs"),
        "distinct_ingredients": q("SELECT count(*) FROM drug_totals"),
        "distinct_pts": q("SELECT count(*) FROM event_totals"),
        "drug_event_pairs": q("SELECT count(*) FROM pair_counts"),
        "outcome_pts_absent_from_data": [list(r) for r in missing_pts],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rxnav_cache = RAW_DIR / "rxnav_ingredients.json"
    if not rxnav_cache.exists():
        sys.exit("data/raw/rxnav_ingredients.json is missing: run src/normalize_drugs.py first")
    DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(DB_PATH))
    load_lookups(con, rxnav_cache)
    for name in SQL_FILES:
        run_sql(con, name, {"raw_dir": str(RAW_DIR)})
        log.info("ran sql/%s", name)
    summary = summarise(con)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=float) + "\n")
    log.info("%s", json.dumps(summary, indent=2, default=float))
    con.close()


if __name__ == "__main__":
    main()
