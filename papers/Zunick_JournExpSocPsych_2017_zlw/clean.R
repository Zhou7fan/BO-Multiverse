suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
})
dat <- read_sav("data.sav")
dat <- dat %>%
  filter(as.numeric(exclude) == 0) %>%
  filter(!is.na(unsolvpass3m), !is.na(bf_wb), !is.na(bscsmean))
n <- nrow(dat)
mean_w <- mean(dat$bscsmean)
sd_w <- sd(dat$bscsmean)
low_w <- mean_w - sd_w
dat <- dat %>%
  mutate(
    bf_wb_c = bf_wb - mean(bf_wb),
    bscs_low_c = bscsmean - low_w
  )
mod_low <- lm(unsolvpass3m ~ bf_wb_c * bscs_low_c, data = dat)
tval <- summary(mod_low)$coefficients["bf_wb_c", "t value"]
dfv <- mod_low$df.residual
r <- sqrt(tval^2 / (tval^2 + dfv))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfv, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
