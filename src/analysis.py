"""Signal detection, benchmark against the OMOP reference set, and a GLP-1 RA case study.

Reads data/faers.duckdb (src/build_database.py) and writes to reports/:
  results.json, mgps_prior.json, reference_set_scores.csv, glp1_signals.csv,
  roc_reference_set.png, auc_by_outcome.png, glp1_signals.png

Usage: python src/analysis.py [--bootstrap 2000]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyreadr  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from outcomes import (GLP1_OUTCOMES, GLP1_RAS, OUTCOME_LABELS,  # noqa: E402
                      REFERENCE_OUTCOMES)
from signals import MGPSPrior, all_statistics, fit_mgps_prior, squash  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "faers.duckdb"
RAW_DIR = REPO_ROOT / "data" / "raw"
REPORTS = REPO_ROOT / "reports"
SEED = 20261129

# Score used for ranking, per method: point estimate and lower bound.
SCORES = {
    "PRR": "prr", "ROR": "ror", "ROR lower 95%": "ror_lo",
    "IC": "ic", "IC025": "ic025", "EBGM": "ebgm", "EB05": "eb05",
}
SIGNAL_RULES = {
    "PRR (Evans: PRR>=2, chi2>=4, n>=3)": "signal_prr",
    "ROR (lower 95% > 1, n>=3)": "signal_ror",
    "IC025 > 0": "signal_ic",
    "EB05 >= 2": "signal_ebgm",
}

# Palette (categorical, fixed order; validated for colour-vision deficiency).
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

log = logging.getLogger("analysis")


def style(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)


def load_reference(con, ingredient_lookup: dict[str, list[str]]) -> pd.DataFrame:
    ref = pyreadr.read_r(str(RAW_DIR / "omopReferenceSet.rda"))["omopReferenceSet"]
    ref = ref.assign(exposure=ref["exposureName"].astype(str).str.strip().str.lower(),
                     outcome=ref["outcomeName"].astype(str).map(REFERENCE_OUTCOMES))
    in_faers = set(r[0] for r in con.execute("SELECT ingredient FROM drug_totals").fetchall())

    def to_ingredient(name: str):
        candidates = ingredient_lookup.get(name, []) or [name]
        present = [c for c in candidates if c in in_faers]
        return present[0] if present else None

    ref["ingredient"] = ref["exposure"].map(to_ingredient)
    return ref[["exposure", "ingredient", "outcome", "groundTruth"]].rename(
        columns={"groundTruth": "truth"})


def bootstrap_auc(y, s, n_boot: int, rng) -> tuple[float, float, float]:
    y, s = np.asarray(y), np.asarray(s)
    auc = roc_auc_score(y, s)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    boots = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--reuse-prior", action="store_true",
                   help="reuse reports/mgps_prior.json instead of refitting (for quick re-runs)")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rng = np.random.default_rng(SEED)
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # ------------------------------------------------------------ MGPS prior on all PT pairs
    pairs = con.execute("SELECT * FROM contingency").df()
    pairs["expected"] = pairs["n_drug"] * pairs["n_event"] / pairs["n_total"]
    sq_n, sq_e, sq_w = squash(pairs["n11"].to_numpy(), pairs["expected"].to_numpy())
    if args.reuse_prior:
        saved = json.loads((REPORTS / "mgps_prior.json").read_text())
        prior = MGPSPrior(saved["alpha1"], saved["beta1"], saved["alpha2"], saved["beta2"],
                          saved["P"])
    else:
        prior = fit_mgps_prior(sq_n, sq_e, n_star=1, weights=sq_w)
    log.info("MGPS prior: %s", prior)
    (REPORTS / "mgps_prior.json").write_text(json.dumps(
        {"fitted_on_pairs": int(len(pairs)), "squashed_points": int(len(sq_n)), "n_star": 1,
         **prior.as_dict()}, indent=2) + "\n")

    pair_stats = all_statistics(pairs, prior)
    signal_counts = {rule: int(pair_stats[col].sum()) for rule, col in SIGNAL_RULES.items()}

    # ------------------------------------------------------------ outcome-level statistics
    oc = all_statistics(con.execute("SELECT * FROM outcome_contingency").df(), prior)

    # ------------------------------------------------------------ OMOP reference set
    lookup = json.loads((RAW_DIR / "rxnav_ingredients.json").read_text())
    ref = load_reference(con, lookup)
    scored = ref.merge(oc, on=["ingredient", "outcome"], how="left")
    covered = scored["ingredient"].notna()
    eval_df = scored[covered].copy()
    for col in SCORES.values():
        # A drug never reported with the outcome has no ratio estimate: rank it lowest.
        floor = np.nanmin(eval_df[col].to_numpy()) - 1 if eval_df[col].notna().any() else 0
        eval_df[col + "_score"] = eval_df[col].fillna(floor)
    for col in SIGNAL_RULES.values():
        eval_df[col] = eval_df[col].fillna(False).astype(bool)

    auc_rows = []
    for outcome in [None] + list(REFERENCE_OUTCOMES.values()):
        sub = eval_df if outcome is None else eval_df[eval_df["outcome"] == outcome]
        for label, col in SCORES.items():
            auc, lo, hi = bootstrap_auc(sub["truth"], sub[col + "_score"], args.bootstrap, rng)
            auc_rows.append({"outcome": outcome or "all", "score": label, "auc": auc,
                             "lo": lo, "hi": hi, "n_pos": int(sub["truth"].sum()),
                             "n_neg": int((sub["truth"] == 0).sum())})
    aucs = pd.DataFrame(auc_rows)

    rule_rows = []
    y = eval_df["truth"].to_numpy() == 1
    for label, col in SIGNAL_RULES.items():
        flag = eval_df[col].to_numpy()
        tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
        fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
        rule_rows.append({"rule": label, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                          "ppv": tp / (tp + fp) if tp + fp else float("nan")})
    rules = pd.DataFrame(rule_rows)

    scored_out = scored[["exposure", "ingredient", "outcome", "truth", "n11", "n_drug", "n_event",
                         "expected", "prr", "ror", "ror_lo", "ror_hi", "ic", "ic025", "ebgm",
                         "eb05", "signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]]
    scored_out.to_csv(REPORTS / "reference_set_scores.csv", index=False, float_format="%.4g")

    # ------------------------------------------------------------ GLP-1 RA case study
    glp1 = oc[oc["ingredient"].isin(GLP1_RAS) & oc["outcome"].isin(GLP1_OUTCOMES)].copy()
    glp1 = glp1.sort_values(["outcome", "ingredient"])
    glp1[["ingredient", "outcome", "n11", "n_drug", "expected", "prr", "ror", "ror_lo", "ror_hi",
          "ic025", "ebgm", "eb05", "signal_prr", "signal_ror", "signal_ic", "signal_ebgm"]].to_csv(
        REPORTS / "glp1_signals.csv", index=False, float_format="%.4g")

    # ------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(6.4, 6), dpi=200)
    for (label, col), colour in zip([("ROR lower 95%", "ror_lo"), ("IC025", "ic025"),
                                     ("EB05", "eb05"), ("PRR", "prr")], COLOURS):
        fpr, tpr, _ = roc_curve(eval_df["truth"], eval_df[col + "_score"])
        auc = aucs[(aucs.outcome == "all") & (aucs.score == label)].iloc[0]
        ax.plot(fpr, tpr, color=colour, linewidth=2,
                label=f"{label}  AUC {auc.auc:.2f} ({auc.lo:.2f}-{auc.hi:.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xlabel("1 - specificity (negative controls flagged)", color=INK2)
    ax.set_ylabel("Sensitivity (known adverse reactions flagged)", color=INK2)
    ax.set_title("Signal detection vs the OMOP reference set\n"
                 f"FAERS 2024 Q4-2026 Q3, {int(y.sum())} positive and {int((~y).sum())} negative controls",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_reference_set.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    outcomes_order = list(REFERENCE_OUTCOMES.values())
    shown = ["ROR lower 95%", "IC025", "EB05"]
    width = 0.25
    for i, (label, colour) in enumerate(zip(shown, COLOURS)):
        sub = aucs[aucs.score == label].set_index("outcome").loc[outcomes_order]
        x = np.arange(len(outcomes_order)) + (i - 1) * width
        ax.errorbar(x, sub.auc, yerr=[sub.auc - sub.lo, sub.hi - sub.auc], fmt="o", color=colour,
                    markersize=6, linewidth=1.6, capsize=0, label=label)
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xticks(np.arange(len(outcomes_order)))
    ax.set_xticklabels([f"{OUTCOME_LABELS[o]}\n(+{int(aucs[(aucs.outcome == o)].n_pos.iloc[0])} / "
                        f"-{int(aucs[(aucs.outcome == o)].n_neg.iloc[0])})" for o in outcomes_order],
                       fontsize=9, color=INK2)
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("AUC (95% bootstrap CI)", color=INK2)
    ax.set_title("Discrimination by outcome (positive / negative controls)", color=INK,
                 fontsize=11, loc="left")
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(REPORTS / "auc_by_outcome.png")
    plt.close(fig)

    # One forest plot on a shared log axis: outcomes as groups, drugs as coloured rows.
    from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402
    rows_per_group = len(GLP1_RAS) + 1
    fig, ax = plt.subplots(figsize=(10, 11), dpi=200)
    ytick_pos, ytick_lab = [], []
    for g, outcome in enumerate(GLP1_OUTCOMES):
        base = -g * rows_per_group
        ax.text(0.012, base + 0.15, OUTCOME_LABELS[outcome], fontsize=10, color=INK,
                fontweight="bold", transform=ax.get_yaxis_transform(), va="bottom")
        sub = glp1[glp1.outcome == outcome].set_index("ingredient").reindex(GLP1_RAS)
        for i, (drug, colour) in enumerate(zip(GLP1_RAS, COLOURS)):
            yy = base - 0.8 - i * 0.9
            ytick_pos.append(yy); ytick_lab.append(drug)
            row = sub.loc[drug]
            n = 0 if pd.isna(row.n11) else int(row.n11)
            if pd.isna(row.ror) or n < 3:
                ax.text(0.06, yy, f"n = {n} (too few reports)", fontsize=8, color=INK2, va="center")
                continue
            ax.plot([row.ror_lo, row.ror_hi], [yy, yy], color=colour, linewidth=2)
            ax.plot(row.ror, yy, "o", color=colour, markersize=6)
            ax.text(1.02, yy, f"{row.ror:.1f} ({row.ror_lo:.1f}-{row.ror_hi:.1f})  n={n:,}",
                    fontsize=8, color=INK, va="center", ha="left",
                    transform=ax.get_yaxis_transform())
    ax.axvline(1, color=INK2, linewidth=0.9)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 250)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10, 30, 100]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_lab, fontsize=8.5, color=INK2)
    ax.set_ylim(min(ytick_pos) - 0.8, 0.9)
    ax.set_xlabel("Reporting odds ratio vs all other drugs (95% CI, log scale)", color=INK2)
    ax.set_title("GLP-1 receptor agonists: disproportionality for label and safety-review events\n"
                 "FAERS 2024 Q4-2026 Q3", color=INK, fontsize=11, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.008, "Disproportionality is not risk: GLP-1 RA reporting is heavily stimulated "
             "(media attention, litigation).", fontsize=7.5, color=INK2)
    fig.text(0.64, 0.955, "ROR (95% CI), reports", fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.015, 0.8, 1))
    fig.savefig(REPORTS / "glp1_signals.png")
    plt.close(fig)

    # ------------------------------------------------------------ results.json
    not_found = sorted(set(ref.loc[~covered, "exposure"]))
    results = {
        "mgps_prior": prior.as_dict(),
        "pairs_analysed": int(len(pairs)),
        "signals_among_all_pairs": signal_counts,
        "reference_set": {
            "pairs_total": int(len(ref)), "pairs_evaluated": int(covered.sum()),
            "positives_evaluated": int(eval_df.truth.sum()),
            "negatives_evaluated": int((eval_df.truth == 0).sum()),
            "drugs_not_found_in_faers": not_found,
            "pairs_with_zero_reports": int((eval_df["n11"] == 0).sum()),
            "auc": aucs.to_dict(orient="records"),
            "threshold_rules": rules.to_dict(orient="records"),
        },
        "glp1_case_study": glp1[["ingredient", "outcome", "n11", "expected", "ror", "ror_lo",
                                 "ror_hi", "ic025", "ebgm", "eb05", "signal_ror",
                                 "signal_ebgm"]].to_dict(orient="records"),
    }
    (REPORTS / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(aucs[aucs.outcome == "all"].to_string(index=False))
    print(rules.to_string(index=False))
    print(glp1[["ingredient", "outcome", "n11", "ror", "ror_lo", "ebgm", "eb05"]].to_string(index=False))
    print("not found:", not_found, "signal counts:", signal_counts)


if __name__ == "__main__":
    main()
