suppressPackageStartupMessages({
  library(haven)
  library(survival)
})

df <- read_dta("diaspora_enfranchisement_data.dta")

controls <- c("colbrit", "colfren", "colspan", "legengl", "lngdp", "lnpop", "lndur")
dat <- df[df$`_st` == 1 & df$trenchfilt == 0, ]
vars_used <- c("_t0", "_t", "_d", "k6delta", controls)
dat <- dat[complete.cases(dat[, vars_used]), ]

m <- coxph(Surv(`_t0`, `_t`, `_d`) ~ k6delta + colbrit + colfren + colspan +
             legengl + lngdp + lnpop + lndur, data = dat, ties = "breslow")

z <- summary(m)$coefficients["k6delta", "z"]
n <- m$n

rz <- tanh(abs(z) * sqrt(1 / (n - 3)))
d_est <- sign(z) * 2 * rz / sqrt(1 - rz^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
