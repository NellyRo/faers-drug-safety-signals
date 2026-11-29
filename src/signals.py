"""Disproportionality statistics for spontaneous-report data.

All functions take case counts from the 2x2 table of a drug-event pair:

                      event E      not E
    drug D            a = n11      b = n1. - n11
    not D             c = n.1 - n11 d = N - a - b - c

and the expected count under independence, E = n1. * n.1 / N.

Methods
-------
* **PRR** (proportional reporting ratio) with a 95% CI and the Yates chi-square; the Evans
  et al. (2001) signal criterion is PRR >= 2, chi-square >= 4 and a >= 3.
* **ROR** (reporting odds ratio) with a 95% CI; signal if the lower bound > 1 and a >= 3.
* **IC** (information component, BCPNN; Noren et al. 2006 / 2013) with the IC025 lower credibility
  bound from the closed-form approximation; signal if IC025 > 0.
* **EBGM** (empirical Bayes geometric mean, MGPS; DuMouchel 1999) with the EB05 lower bound.
  The two-component gamma mixture prior is fitted by maximum likelihood to all pairs with
  n11 >= 1 (zero-truncated likelihood, as in the openEBGM R package); signal if EB05 >= 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats

Z95 = stats.norm.ppf(0.975)


def expected(n_drug, n_event, n_total):
    return np.asarray(n_drug, float) * np.asarray(n_event, float) / np.asarray(n_total, float)


def two_by_two(n11, n_drug, n_event, n_total):
    a = np.asarray(n11, float)
    b = np.asarray(n_drug, float) - a
    c = np.asarray(n_event, float) - a
    d = np.asarray(n_total, float) - a - b - c
    return a, b, c, d


def prr(n11, n_drug, n_event, n_total):
    """Return (prr, lo95, hi95, chi2_yates). Undefined cells (a = 0 or c = 0) give NaN."""
    a, b, c, d = two_by_two(n11, n_drug, n_event, n_total)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = (a / (a + b)) / (c / (c + d))
        se = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
        lo, hi = est * np.exp(-Z95 * se), est * np.exp(Z95 * se)
        n = a + b + c + d
        chi2 = n * (np.abs(a * d - b * c) - n / 2) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    bad = (a == 0) | (c == 0)
    return (np.where(bad, np.nan, est), np.where(bad, np.nan, lo),
            np.where(bad, np.nan, hi), np.where(bad, np.nan, chi2))


def ror(n11, n_drug, n_event, n_total):
    """Return (ror, lo95, hi95). Any zero cell gives NaN."""
    a, b, c, d = two_by_two(n11, n_drug, n_event, n_total)
    with np.errstate(divide="ignore", invalid="ignore"):
        est = (a * d) / (b * c)
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        lo, hi = est * np.exp(-Z95 * se), est * np.exp(Z95 * se)
    bad = (a == 0) | (b == 0) | (c == 0) | (d == 0)
    return np.where(bad, np.nan, est), np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def information_component(n11, n_drug, n_event, n_total):
    """Return (IC, IC025, IC975): shrunk log2 observed-to-expected ratio (Noren et al. 2013)."""
    n = np.asarray(n11, float)
    e = expected(n_drug, n_event, n_total)
    ic = np.log2((n + 0.5) / (e + 0.5))
    k = n + 0.5
    ic025 = ic - 3.3 * k ** -0.5 - 2.0 * k ** -1.5
    ic975 = ic + 2.4 * k ** -0.5 - 0.5 * k ** -1.5
    return ic, ic025, ic975


# ---------------------------------------------------------------- MGPS / EBGM

@dataclass(frozen=True)
class MGPSPrior:
    alpha1: float
    beta1: float
    alpha2: float
    beta2: float
    p: float

    def as_dict(self) -> dict:
        return {"alpha1": self.alpha1, "beta1": self.beta1, "alpha2": self.alpha2,
                "beta2": self.beta2, "P": self.p}


def _log_nb(n, e, alpha, beta):
    """log P(N = n) when N ~ Poisson(lambda * E) and lambda ~ Gamma(alpha, rate = beta)."""
    return (special.gammaln(alpha + n) - special.gammaln(alpha) - special.gammaln(n + 1)
            + n * np.log(e / (e + beta)) + alpha * np.log(beta / (e + beta)))


# Starting points: the openEBGM default first, then a few spread-out alternatives, because the
# mixture likelihood can have local optima.
STARTS = [(0.2, 0.1, 2.0, 4.0, 1 / 3), (0.5, 0.5, 3.0, 1.0, 0.5), (1.0, 2.0, 2.0, 0.5, 0.7),
          (0.1, 0.1, 5.0, 5.0, 0.2)]


def mgps_log_likelihood(prior: MGPSPrior, n, e, n_star: int = 1, weights=None) -> float:
    """Log-likelihood of counts under the gamma-mixture prior, truncated at n < n_star."""
    n = np.asarray(n, float)
    e = np.asarray(e, float)
    w = np.ones_like(n) if weights is None else np.asarray(weights, float)
    with np.errstate(divide="ignore"):
        lp, lq = np.log(prior.p), np.log1p(-prior.p)
    l1, l2 = _log_nb(n, e, prior.alpha1, prior.beta1), _log_nb(n, e, prior.alpha2, prior.beta2)
    log_f = np.logaddexp(lp + l1, lq + l2)
    if n_star > 0:
        below = np.zeros_like(e)
        for k in range(n_star):
            kk = np.full_like(e, k)
            below += (prior.p * np.exp(_log_nb(kk, e, prior.alpha1, prior.beta1))
                      + (1 - prior.p) * np.exp(_log_nb(kk, e, prior.alpha2, prior.beta2)))
        log_f = log_f - np.log1p(-np.clip(below, 0, 1 - 1e-12))
    return float(np.sum(w * log_f))


def squash(n11, e, max_count: int = 5, keep_pts: int = 100):
    """Data squashing (DuMouchel et al. 2001, as in openEBGM::squashData) to speed up fitting.

    For each small count n = 1..max_count, pairs are sorted by E; the keep_pts pairs with the
    largest E stay as they are and the rest are averaged in consecutive bins (50 pairs for n <= 2,
    25 otherwise), each bin carrying its size as a likelihood weight. Larger counts are kept exactly.
    Returns (n, e, weight).
    """
    n = np.asarray(n11, float)
    e = np.asarray(e, float)
    out_n, out_e, out_w = [], [], []
    for count in np.unique(n):
        ee = np.sort(e[n == count])
        bin_size = 50 if count <= 2 else 25
        if count > max_count or len(ee) <= keep_pts + bin_size:
            out_n.append(np.full(len(ee), count)); out_e.append(ee); out_w.append(np.ones(len(ee)))
            continue
        head, tail = ee[:-keep_pts], ee[-keep_pts:]
        n_bins = int(np.ceil(len(head) / bin_size))
        bins = np.array_split(head, n_bins)
        out_n.append(np.full(n_bins + len(tail), count))
        out_e.append(np.r_[[b.mean() for b in bins], tail])
        out_w.append(np.r_[[len(b) for b in bins], np.ones(len(tail))])
    return np.concatenate(out_n), np.concatenate(out_e), np.concatenate(out_w)


def fit_mgps_prior(n11, e, n_star: int = 1, starts=STARTS, weights=None) -> MGPSPrior:
    """Maximum-likelihood fit of the two-gamma mixture prior on pairs with n11 >= n_star.

    Duplicate (n, E) pairs are collapsed and weighted, which makes fitting millions of pairs fast
    without changing the likelihood.
    """
    n = np.asarray(n11, float)
    e = np.asarray(e, float)
    keep = n >= n_star
    n, e = n[keep], e[keep]
    if weights is None:
        # Collapse identical (n, E) pairs: many pairs share the same small drug and event totals.
        uniq, weights = np.unique(np.stack([n, e]), axis=1, return_counts=True)
        un, ue = uniq[0], uniq[1]
    else:
        un, ue, weights = n, e, np.asarray(weights, float)[keep]

    def objective(theta):
        a1, b1, a2, b2 = np.exp(theta[:4])
        prior = MGPSPrior(a1, b1, a2, b2, float(special.expit(theta[4])))
        return -mgps_log_likelihood(prior, un, ue, n_star, weights)

    best = None
    for start in starts:
        x = np.r_[np.log(start[:4]), special.logit(start[4])]
        for method in ("L-BFGS-B", "Nelder-Mead", "L-BFGS-B"):
            res = optimize.minimize(objective, x, method=method, options={"maxiter": 20000})
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
            x = res.x if np.isfinite(res.fun) else x
    a1, b1, a2, b2 = np.exp(best.x[:4])
    p = float(special.expit(best.x[4]))
    # Label components so that component 1 has the smaller prior mean (alpha / beta).
    if a1 / b1 > a2 / b2:
        a1, b1, a2, b2, p = a2, b2, a1, b1, 1 - p
    return MGPSPrior(float(a1), float(b1), float(a2), float(b2), p)


def _posterior_weight(n, e, prior: MGPSPrior):
    l1 = np.log(prior.p) + _log_nb(n, e, prior.alpha1, prior.beta1)
    l2 = np.log1p(-prior.p) + _log_nb(n, e, prior.alpha2, prior.beta2)
    return np.exp(l1 - np.logaddexp(l1, l2))


def ebgm(n11, e, prior: MGPSPrior):
    """Empirical Bayes geometric mean: exp(E[log lambda | n]) under the fitted prior."""
    n = np.asarray(n11, float)
    e = np.asarray(e, float)
    q = _posterior_weight(n, e, prior)
    elog = (q * (special.digamma(prior.alpha1 + n) - np.log(prior.beta1 + e))
            + (1 - q) * (special.digamma(prior.alpha2 + n) - np.log(prior.beta2 + e)))
    return np.exp(elog)


def eb_quantile(n11, e, prior: MGPSPrior, prob: float = 0.05, tol: float = 1e-8):
    """Quantile of the posterior gamma mixture of lambda (EB05 for prob = 0.05), by bisection."""
    n = np.asarray(n11, float)
    e = np.asarray(e, float)
    q = _posterior_weight(n, e, prior)
    s1, r1 = prior.alpha1 + n, prior.beta1 + e
    s2, r2 = prior.alpha2 + n, prior.beta2 + e

    def cdf(x):
        return q * special.gammainc(s1, r1 * x) + (1 - q) * special.gammainc(s2, r2 * x)

    lo = np.minimum(stats.gamma.ppf(prob, s1, scale=1 / r1), stats.gamma.ppf(prob, s2, scale=1 / r2))
    hi = np.maximum(stats.gamma.ppf(prob, s1, scale=1 / r1), stats.gamma.ppf(prob, s2, scale=1 / r2))
    for _ in range(200):
        mid = (lo + hi) / 2
        below = cdf(mid) < prob
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
        if np.max(hi - lo) < tol:
            break
    return (lo + hi) / 2


def all_statistics(df, prior: MGPSPrior):
    """Add every statistic and signal flag to a frame with n11, n_drug, n_event, n_total."""
    out = df.copy()
    args = (out["n11"], out["n_drug"], out["n_event"], out["n_total"])
    out["expected"] = expected(*args[1:])
    out["prr"], out["prr_lo"], out["prr_hi"], out["chi2"] = prr(*args)
    out["ror"], out["ror_lo"], out["ror_hi"] = ror(*args)
    out["ic"], out["ic025"], out["ic975"] = information_component(*args)
    out["ebgm"] = ebgm(out["n11"], out["expected"], prior)
    out["eb05"] = eb_quantile(out["n11"], out["expected"], prior, 0.05)
    out["eb95"] = eb_quantile(out["n11"], out["expected"], prior, 0.95)
    a = out["n11"]
    out["signal_prr"] = (out["prr"] >= 2) & (out["chi2"] >= 4) & (a >= 3)
    out["signal_ror"] = (out["ror_lo"] > 1) & (a >= 3)
    out["signal_ic"] = out["ic025"] > 0
    out["signal_ebgm"] = out["eb05"] >= 2
    return out
