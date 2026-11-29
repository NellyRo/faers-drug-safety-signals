"""Integrity checks on the real FAERS data, the DuckDB database and the reported results.
Skipped when the pipeline has not been run."""

import hashlib
import json
import re
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "faers.duckdb"
REPORTS = ROOT / "reports"

needs_raw = pytest.mark.skipif(not RAW.exists(), reason="run src/download_data.py first")
needs_db = pytest.mark.skipif(not DB.exists(), reason="run src/build_database.py first")
needs_results = pytest.mark.skipif(not (REPORTS / "results.json").exists(),
                                   reason="run src/analysis.py first")


@pytest.fixture(scope="module")
def con():
    c = duckdb.connect(str(DB), read_only=True)
    yield c
    c.close()


def q(con, sql):
    return con.execute(sql).fetchone()[0]


@needs_raw
def test_downloads_match_the_manifest():
    manifest = json.loads((REPORTS / "data_manifest.json").read_text())
    assert len(manifest["files"]) == 9
    for name, meta in {**manifest["files"], **manifest.get("derived", {})}.items():
        digest = hashlib.sha256((RAW / name).read_bytes()).hexdigest()
        assert digest == meta["sha256"], name


@needs_raw
@needs_db
def test_every_raw_row_is_loaded(con):
    """Rows per quarter equal the line counts of the FDA files: nothing was silently dropped."""
    loaded = dict(con.execute("SELECT quarter, count(*) FROM raw_demo GROUP BY 1").fetchall())
    for qdir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        with (qdir / "DEMO.txt").open("rb") as f:
            lines = sum(1 for line in f if line.strip()) - 1
        assert loaded[qdir.name] == lines, qdir.name
    # Reject tables are temporary, so the build records their counts in the summary.
    summary = json.loads((REPORTS / "processing_summary.json").read_text())
    assert summary["rejected_rows"] == {"demo": 0, "drug": 0, "reac": 0, "outc": 0}


@needs_db
def test_deduplication(con):
    assert q(con, "SELECT count(*) - count(DISTINCT caseid) FROM cases") == 0
    assert q(con, "SELECT count(*) FROM cases WHERE caseid IN (SELECT caseid FROM raw_deleted)") == 0
    # The kept version is the latest one recorded for its case.
    assert q(con, """
        SELECT count(*) FROM cases c
        JOIN (SELECT caseid, max(TRY_CAST(caseversion AS INT)) v FROM raw_demo GROUP BY 1) m
          USING (caseid)
        WHERE c.caseversion < m.v""") == 0


@needs_db
def test_contingency_tables_are_consistent(con):
    assert q(con, "SELECT count(*) FROM contingency WHERE n11 > n_drug OR n11 > n_event "
                  "OR n_drug > n_total OR n11 < 1") == 0
    assert q(con, "SELECT count(DISTINCT n_total) FROM contingency") == 1
    # Outcome-level counts never exceed the event total of the outcome.
    assert q(con, "SELECT count(*) FROM outcome_contingency WHERE n11 > n_event") == 0
    # Most suspect-drug records resolve to an RxNorm ingredient.
    assert q(con, "SELECT avg(rxnorm_mapped::INT) FROM case_drugs") > 0.95


@needs_results
def test_benchmark_results_are_valid():
    r = json.loads((REPORTS / "results.json").read_text())
    ref = r["reference_set"]
    assert ref["pairs_total"] == 399
    assert ref["positives_evaluated"] + ref["negatives_evaluated"] == ref["pairs_evaluated"]
    for row in ref["auc"]:
        assert 0 <= row["lo"] <= row["auc"] <= row["hi"] <= 1
    overall = {row["score"]: row for row in ref["auc"] if row["outcome"] == "all"}
    # Every method beats chance on the pooled benchmark (lower CI above 0.5).
    assert all(row["lo"] > 0.5 for row in overall.values())
    for rule in ref["threshold_rules"]:
        assert rule["tp"] + rule["fn"] == ref["positives_evaluated"]
        assert rule["fp"] + rule["tn"] == ref["negatives_evaluated"]


@needs_results
def test_readme_quotes_current_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    r = json.loads((REPORTS / "results.json").read_text())
    summary = json.loads((REPORTS / "processing_summary.json").read_text())
    overall = {row["score"]: row for row in r["reference_set"]["auc"] if row["outcome"] == "all"}
    for score in ("IC025", "EB05", "ROR lower 95%", "PRR"):
        row = overall[score]
        text = f"{row['auc']:.2f} ({row['lo']:.2f}–{row['hi']:.2f})"
        assert text in readme, f"{score}: {text}"
    assert f"{summary['cases_after_dedup']:,}" in readme
    assert f"{summary['report_versions_loaded']:,}" in readme
    assert re.search(rf"{r['reference_set']['positives_evaluated']}\s+positive", readme)
