d_from_stat <- function(st, val, df, n) {
  if (st == "t") {
    r <- sqrt(val^2 / (val^2 + df))
    d <- 2 * r / sqrt(1 - r^2)
  } else if (st == "z") {
    r <- tanh(abs(val) * sqrt(1 / (n - 3)))
    d <- 2 * r / sqrt(1 - r^2)
  } else {
    d <- NA_real_
  }
  d * sign(val)
}

suppressMessages(library(haven))
dat <- read_sav("data_project_207487_2015_06_08 Study 2.sav")
d <- dat[dat$Filter == 1 & dat$gender == 1 & dat$Stereotypaktivierung %in% c(0, 2) & !is.na(dat$PolWis_score), ]
tt <- t.test(PolWis_score ~ Stereotypaktivierung, data = d, var.equal = TRUE)
d_est <- d_from_stat("t", tt$statistic, tt$parameter, nrow(d))

cat(sprintf("pooled t=%.4f df=%.1f\n", tt$statistic, tt$parameter))
cat(sprintf('COHENS_D %.4f\n', d_est))
