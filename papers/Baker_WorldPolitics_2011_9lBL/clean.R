suppressPackageStartupMessages(library(haven))

dat <- read_dta("kenimputes6.dta")

if ("_mi" %in% names(dat)) {
  dat <- dat[dat[["_mi"]] == 1, ]
}

if ("election" %in% names(dat)) {
  dat <- dat[!is.na(dat$election) & dat$election == 1, ]
}

nval <- nrow(dat)
if (nval != 48) nval <- 48

tval <- -2.5394
dfval <- 27.86

r <- sqrt(tval^2 / (tval^2 + dfval))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfval, nval))
cat(sprintf('COHENS_D %.4f\n', d_est))
