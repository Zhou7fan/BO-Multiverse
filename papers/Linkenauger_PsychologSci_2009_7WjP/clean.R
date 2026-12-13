library(haven)

data.wide <- read_sav("PerceivedArmLengthPsychScience.sav")
dat <- data.wide[as.numeric(data.wide$Handedness) == 2, ]

t_ratio <- t.test(dat$RatioLeft, dat$RatioRight, paired = TRUE)
tval <- as.numeric(t_ratio$statistic)
df_use <- as.numeric(t_ratio$parameter)
n_used <- sum(!is.na(dat$RatioLeft) & !is.na(dat$RatioRight))

r <- sqrt(tval^2 / (tval^2 + df_use))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df_use, n_used))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO t %.6f df=%.1f n=%d\n', tval, df_use, n_used))
