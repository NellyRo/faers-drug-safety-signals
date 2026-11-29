"""Unit tests for the SQL layer on small hand-built FAERS fixtures."""

import sys
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build_database import SQL_FILES, run_sql, sql_statements  # noqa: E402

DEMO_HEADER = ("primaryid$caseid$caseversion$i_f_code$event_dt$mfr_dt$init_fda_dt$fda_dt$rept_cod$"
               "auth_num$mfr_num$mfr_sndr$lit_ref$age$age_cod$age_grp$sex$e_sub$wt$wt_cod$rept_dt$"
               "to_mfr$occp_cod$reporter_country$occr_country")
DRUG_HEADER = ("primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$val_vbm$route$dose_vbm$"
               "cum_dose_chr$cum_dose_unit$dechal$rechal$lot_num$exp_dt$nda_num$dose_amt$dose_unit$"
               "dose_form$dose_freq")


def demo(primaryid, caseid, version, fda_dt, age="50", age_cod="YR", sex="F"):
    fields = [primaryid, caseid, version, "F", "", "", "", fda_dt, "EXP", "", "", "", "", age,
              age_cod, "", sex, "Y", "", "", "", "", "MD", "US", "US"]
    return "$".join(map(str, fields))


def drug(primaryid, caseid, seq, role, name, prod_ai):
    return "$".join(map(str, [primaryid, caseid, seq, role, name, prod_ai] + [""] * 14))


@pytest.fixture
def con(tmp_path):
    """Two quarters of fixture data: case 1 has two versions; case 3 is deleted later."""
    q1, q2 = tmp_path / "2025Q1", tmp_path / "2025Q2"
    q1.mkdir(); q2.mkdir()
    (q1 / "DEMO.txt").write_text("\n".join([DEMO_HEADER,
        demo(11, 1, 1, "20250105", age="6", age_cod="MON"),
        demo(21, 2, 1, "20250110", age="4", age_cod="DEC", sex="M"),
        demo(31, 3, 1, "20250111")]) + "\n")
    (q2 / "DEMO.txt").write_text("\n".join([DEMO_HEADER,
        demo(12, 1, 2, "20250402")]) + "\n")
    (q1 / "DRUG.txt").write_text("\n".join([DRUG_HEADER,
        drug(11, 1, 1, "PS", "ZOLOFT", "SERTRALINE HYDROCHLORIDE"),
        drug(21, 2, 1, "PS", "COMBO", "DRUG A\\DRUG B"),
        drug(21, 2, 2, "C", "ASPIRIN", "ASPIRIN"),          # concomitant: not a suspect
        drug(31, 3, 1, "PS", "ZOLOFT", "SERTRALINE")]) + "\n")
    (q2 / "DRUG.txt").write_text("\n".join([DRUG_HEADER,
        drug(12, 1, 1, "PS", "ZOLOFT", "SERTRALINE HYDROCHLORIDE"),
        drug(12, 1, 2, "SS", "LIPITOR", "ATORVASTATIN CALCIUM")]) + "\n")
    (q1 / "REAC.txt").write_text("primaryid$caseid$pt$drug_rec_act\n11$1$Nausea$\n21$2$Rash$\n"
                                 "21$2$Acute kidney injury$\n31$3$Nausea$\n")
    (q2 / "REAC.txt").write_text("primaryid$caseid$pt$drug_rec_act\n12$1$Nausea$\n"
                                 "12$1$Renal failure$\n")
    for q in (q1, q2):
        (q / "OUTC.txt").write_text("primaryid$caseid$outc_cod\n")
    (q1 / "DELETED.txt").write_text("\n")
    (q2 / "DELETED.txt").write_text("\n3\n")

    c = duckdb.connect()
    c.execute("CREATE TABLE ingredient_map (name VARCHAR, ingredient VARCHAR)")
    c.executemany("INSERT INTO ingredient_map VALUES (?, ?)", [
        ("sertraline hydrochloride", "sertraline"), ("sertraline", "sertraline"),
        ("atorvastatin calcium", "atorvastatin")])
    c.execute("CREATE TABLE outcome_pt (outcome VARCHAR, pt VARCHAR)")
    c.executemany("INSERT INTO outcome_pt VALUES (?, ?)", [
        ("acute_kidney_injury", "Acute kidney injury"), ("acute_kidney_injury", "Renal failure")])
    for name in SQL_FILES:
        run_sql(c, name, {"raw_dir": str(tmp_path)})
    yield c
    c.close()


def test_statement_splitter_and_placeholders(tmp_path):
    f = tmp_path / "x.sql"
    f.write_text("-- comment; with semicolon\nSELECT 1;\nSELECT '{{a}}';\n")
    assert sql_statements(f, {"a": "b"}) == ["SELECT 1", "SELECT 'b'"]
    with pytest.raises(ValueError):
        sql_statements(f, {})


def test_dedup_keeps_latest_version_and_removes_deleted_cases(con):
    rows = con.execute("SELECT caseid, primaryid, caseversion FROM cases ORDER BY caseid").fetchall()
    assert rows == [("1", 12, 2), ("2", 21, 1)]


def test_age_units_are_converted_to_years(con):
    ages = dict(con.execute("SELECT caseid, age_years FROM cases").fetchall())
    assert ages["2"] == pytest.approx(40)         # 4 decades
    # Case 1's kept version reports 50 years (the 6-month value was in the old version).
    assert ages["1"] == pytest.approx(50)


def test_suspect_drugs_are_split_normalised_and_concomitants_dropped(con):
    drugs = con.execute("SELECT primaryid, ingredient, rxnorm_mapped FROM case_drugs "
                        "ORDER BY 1, 2").fetchall()
    assert drugs == [(12, "atorvastatin", True), (12, "sertraline", True),
                     (21, "drug a", False), (21, "drug b", False)]


def test_contingency_counts(con):
    n_total = con.execute("SELECT count(*) FROM analysis_cases").fetchone()[0]
    assert n_total == 2
    row = con.execute("SELECT n11, n_drug, n_event FROM contingency "
                      "WHERE ingredient = 'sertraline' AND pt = 'Nausea'").fetchone()
    assert row == (1, 1, 1)
    # Outcome groups count a case once even if it reports two PTs of the group.
    oc = dict(con.execute("SELECT ingredient, n11 FROM outcome_contingency "
                          "WHERE outcome = 'acute_kidney_injury'").fetchall())
    assert oc["sertraline"] == 1 and oc["atorvastatin"] == 1 and oc["drug a"] == 1
    n_event = con.execute("SELECT DISTINCT n_event FROM outcome_contingency").fetchall()
    assert n_event == [(2,)]
