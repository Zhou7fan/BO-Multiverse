suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
})

fn  <- "study 1 revision_1.sav"
raw <- read_sav(fn)

dat <- as.data.frame(suppressWarnings(
  lapply(raw, function(x) as.numeric(haven::zap_labels(x)))
))
names(dat) <- names(raw)

dat$wtp_test <- rowMeans(cbind(dat$income_en, dat$tax_en,
                               dat$not_my_money_re), na.rm = TRUE)

x  <- dat$wtp_test
gg <- dat$gp_E_I
ok <- is.finite(x) & is.finite(gg)
tt <- suppressWarnings(t.test(x[ok] ~ gg[ok], var.equal = TRUE))
tval <- unname(tt$statistic)
dfval <- unname(tt$parameter)
n <- sum(ok)

r <- sqrt(tval^2 / (tval^2 + dfval))
d_est <- 2 * r / sqrt(1 - r^2) * sign(tval)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfval, n))

cat(sprintf('COHENS_D %.4f\n', d_est))
