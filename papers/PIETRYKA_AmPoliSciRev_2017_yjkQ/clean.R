library(dplyr)
library(readr)

df_A <- read_tsv("Alexandria_Data.tsv", show_col_types = FALSE)

A_all <- glm(
  turnout ~ hhwealth + hhwealthlog + midstatus + highstatus + owner +
    age + agelog + usborn + church + z1ev + z1elite_avgprox,
  data = df_A,
  family = binomial(link = "logit")
)

coefs <- summary(A_all)$coefficients
zval <- as.numeric(coefs["z1elite_avgprox", "z value"])
n_obs <- nobs(A_all)

r <- tanh(abs(zval) * sqrt(1 / (n_obs - 3)))
d_est <- sign(zval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', zval, 0, n_obs))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO z %.6f n=%d\n', zval, n_obs))
