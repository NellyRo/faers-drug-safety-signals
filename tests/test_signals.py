"""Unit tests for the disproportionality statistics (no downloaded data needed)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signals import (MGPSPrior, all_statistics, eb_quantile, ebgm,  # noqa: E402
                     expected, fit_mgps_prior, information_component, mgps_log_likelihood, prr,
                     ror, squash)

FIXTURES = ROOT / "tests" / "fixtures"


def test_prr_and_ror_match_hand_calculation():
    # a=20, b=980, c=180, d=98820  (drug 1,000 cases, event 200 cases, N = 100,000)
    est, lo, hi, chi2 = prr(20, 1000, 200, 100_000)
    assert est == pytest.approx((20 / 1000) / (180 / 99_000))
    se = math.sqrt(1 / 20 - 1 / 1000 + 1 / 180 - 1 / 99_000)
    assert lo == pytest.approx(est * math.exp(-1.959964 * se), rel=1e-5)
    assert hi == pytest.approx(est * math.exp(1.959964 * se), rel=1e-5)
    assert chi2 > 4
    r, rlo, rhi = ror(20, 1000, 200, 100_000)
    assert r == pytest.approx((20 * 98_820) / (980 * 180))
    se = math.sqrt(1 / 20 + 1 / 980 + 1 / 180 + 1 / 98_820)
    assert rlo == pytest.approx(r * math.exp(-1.959964 * se), rel=1e-5)
    assert rlo < r < rhi


def test_ratios_are_undefined_without_reports_and_ic_is_not():
    est, lo, hi, chi2 = prr(0, 1000, 200, 100_000)
    assert np.isnan(est) and np.isnan(chi2)
    assert np.isnan(ror(0, 1000, 200, 100_000)[0])
    ic, ic025, ic975 = information_component(0, 1000, 200, 100_000)
    # E = 2: IC = log2(0.5 / 2.5) < 0 and the interval is well defined.
    assert ic == pytest.approx(math.log2(0.5 / 2.5))
    assert ic025 < ic < ic975


def test_ic_is_shrunk_towards_zero_for_small_counts():
    # Same observed/expected ratio (4x) but more data -> IC closer to log2(4) = 2.
    small = information_component(4, 100, 100, 10_000)[0]
    large = information_component(400, 1000, 1000, 10_000)[0]
    assert 0 < small < large < 2


def _log_lik(prior, n, e):
    return mgps_log_likelihood(prior, n, e, n_star=0)


def _simulate(prior, size, seed):
    rng = np.random.default_rng(seed)
    e = rng.gamma(0.8, 2.0, size=size)
    comp1 = rng.random(size) < prior.p
    lam = np.where(comp1, rng.gamma(prior.alpha1, 1 / prior.beta1, size),
                   rng.gamma(prior.alpha2, 1 / prior.beta2, size))
    return rng.poisson(lam * e), e


def test_mgps_fit_recovers_a_well_separated_prior():
    true = MGPSPrior(alpha1=2.0, beta1=10.0, alpha2=4.0, beta2=1.0, p=0.6)
    n, e = _simulate(true, 40_000, seed=1)
    fit = fit_mgps_prior(n, e, n_star=0)
    assert fit.p == pytest.approx(true.p, abs=0.05)
    assert fit.alpha1 / fit.beta1 == pytest.approx(0.2, rel=0.15)
    assert fit.alpha2 / fit.beta2 == pytest.approx(4.0, rel=0.1)


def test_mgps_fit_reaches_at_least_the_true_likelihood():
    # Overlapping components are weakly identified, but the fit must not be a poor local optimum.
    true = MGPSPrior(alpha1=0.5, beta1=0.4, alpha2=3.0, beta2=1.0, p=0.7)
    n, e = _simulate(true, 40_000, seed=1)
    fit = fit_mgps_prior(n, e, n_star=0)
    assert _log_lik(fit, n, e) >= _log_lik(true, n, e) - 1e-6


def test_ebgm_shrinks_small_counts_and_eb05_brackets():
    prior = MGPSPrior(0.2, 0.1, 2.0, 4.0, 1 / 3)
    n = np.array([1, 10, 100])
    e = np.array([0.1, 1.0, 10.0])          # raw ratio 10 in every case
    g = ebgm(n, e, prior)
    assert g[0] < g[1] < g[2] < 10          # more evidence -> closer to the raw ratio
    lo, hi = eb_quantile(n, e, prior, 0.05), eb_quantile(n, e, prior, 0.95)
    assert np.all(lo < g) and np.all(g < hi)


@pytest.mark.parametrize("theta_name", ["prior_A", "prior_B"])
def test_posterior_matches_openebgm_at_fixed_prior(theta_name):
    """EBGM, EB05 and EB95 agree with openEBGM 0.11.0 on 3,000 real FAERS pairs."""
    sample = pd.read_csv(FIXTURES / "mgps_sample.csv")
    ref = json.loads((FIXTURES / "openebgm_reference.json").read_text())["fixed_theta"][theta_name]
    t = ref["theta"]
    prior = MGPSPrior(t["alpha1"], t["beta1"], t["alpha2"], t["beta2"], t["P"])
    n, e = sample["N"].to_numpy(), sample["E"].to_numpy()
    np.testing.assert_allclose(ebgm(n, e, prior), ref["ebgm"], rtol=1e-6)
    np.testing.assert_allclose(eb_quantile(n, e, prior, 0.05), ref["eb05"], rtol=1e-4)
    np.testing.assert_allclose(eb_quantile(n, e, prior, 0.95), ref["eb95"], rtol=1e-4)


def test_prior_fit_is_at_least_as_good_as_openebgm():
    """On the same pairs, the fitted prior reaches openEBGM's (autoHyper) maximum likelihood."""
    sample = pd.read_csv(FIXTURES / "mgps_sample.csv")
    t = json.loads((FIXTURES / "openebgm_reference.json").read_text())["autoHyper_theta"]
    theirs = MGPSPrior(t["alpha1"], t["beta1"], t["alpha2"], t["beta2"], t["P"])
    n, e = sample["N"].to_numpy(), sample["E"].to_numpy()
    ours = fit_mgps_prior(n, e, n_star=1)
    assert mgps_log_likelihood(ours, n, e, 1) >= mgps_log_likelihood(theirs, n, e, 1) - 1e-3
    # Both land on the same boundary solution (see README): matching rate of component 1.
    assert ours.beta1 == pytest.approx(theirs.beta1, rel=0.05)


def test_squashing_preserves_the_fit():
    rng = np.random.default_rng(3)
    true = MGPSPrior(alpha1=2.0, beta1=10.0, alpha2=4.0, beta2=1.0, p=0.6)
    n, e = _simulate(true, 30_000, seed=3)
    keep = n >= 1
    sq_n, sq_e, sq_w = squash(n[keep], e[keep])
    assert len(sq_n) < keep.sum() / 2 and sq_w.sum() == keep.sum()
    exact = fit_mgps_prior(n, e, n_star=1)
    squashed = fit_mgps_prior(sq_n, sq_e, n_star=1, weights=sq_w)
    g_exact = ebgm(n[keep], e[keep], exact)
    g_squashed = ebgm(n[keep], e[keep], squashed)
    assert np.max(np.abs(g_squashed / g_exact - 1)) < 0.03


def test_signal_flags_follow_the_published_rules():
    df = pd.DataFrame({"n11": [2, 30, 30], "n_drug": [100, 1000, 1000],
                       "n_event": [100, 2000, 300], "n_total": [100_000] * 3})
    out = all_statistics(df, MGPSPrior(0.2, 0.1, 2.0, 4.0, 1 / 3))
    assert not out.loc[0, "signal_prr"]               # fewer than 3 reports
    assert not out.loc[1, "signal_prr"]               # PRR ~ 1.5
    assert out.loc[2, "signal_prr"] and out.loc[2, "signal_ror"] and out.loc[2, "signal_ic"]
    assert np.allclose(out["expected"], expected(df.n_drug, df.n_event, df.n_total))
