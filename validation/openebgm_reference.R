# Reference values for tests/test_signals.py, computed with the openEBGM R package
# (Canida & Ihrie, R Journal 2017) on a random sample of 3,000 real FAERS drug-event pairs
# (tests/fixtures/mgps_sample.csv, columns N and E):
#   1. EBGM, EB05 and EB95 at two fixed priors (tests/fixtures/mgps_theta.json), which checks the
#      posterior formulas independently of model fitting;
#   2. the maximum-likelihood prior fitted by autoHyper (no squashing, N* = 1), which the Python
#      fit must match or beat in log-likelihood.
#
# Usage (from the repository root): Rscript validation/openebgm_reference.R
suppressPackageStartupMessages({ library(openEBGM); library(jsonlite) })
d <- read.csv("tests/fixtures/mgps_sample.csv")
thetas <- fromJSON("tests/fixtures/mgps_theta.json")

posterior <- function(th) {
  theta <- unlist(th[c("alpha1", "beta1", "alpha2", "beta2", "P")])
  # Both priors lie inside openEBGM's default plausibility bounds (each parameter in [0.25, 10],
  # each prior mean alpha / beta in [0.5, 2]), so openEBGM uses them unchanged.
  qn <- Qn(theta, N = d$N, E = d$E)
  list(theta = th,
       ebgm = ebgm(theta, N = d$N, E = d$E, qn = qn, digits = 10),
       eb05 = quantBisect(5, theta_hat = theta, N = d$N, E = d$E, qn = qn, digits = 10),
       eb95 = quantBisect(95, theta_hat = theta, N = d$N, E = d$E, qn = qn, digits = 10))
}

# Same starting points as src/signals.py (openEBGM default first).
starts <- data.frame(alpha1 = c(0.2, 0.5, 1.0, 0.1), beta1 = c(0.1, 0.5, 2.0, 0.1),
                     alpha2 = c(2.0, 3.0, 2.0, 5.0), beta2 = c(4.0, 1.0, 0.5, 5.0),
                     p = c(1/3, 0.5, 0.7, 0.2))
fit <- autoHyper(data.frame(N = d$N, E = d$E), theta_init = starts,
                 squashed = FALSE, zeroes = FALSE, N_star = 1, conf_ints = FALSE)
est <- fit$estimates

out <- list(
  openEBGM_version = as.character(packageVersion("openEBGM")),
  fixed_theta = lapply(thetas, posterior),
  autoHyper_theta = list(alpha1 = est[[1]], beta1 = est[[2]], alpha2 = est[[3]],
                         beta2 = est[[4]], P = est[[5]])
)
write_json(out, "tests/fixtures/openebgm_reference.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
print(out$autoHyper_theta)
