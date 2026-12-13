suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
  library(sandwich)
})
df <- read_dta("BS09_DATA_main.dta")
df.nat <- df %>%
  filter(nENDinWAR1 != 1) %>%
  filter(!is.na(nwar1))
dat <- df.nat %>%
  select(nwar1, T2nemths1, nepolity1, postCW, victory, unintrvnALL, UNneaid1, eventno2, countryname) %>%
  na.omit()
m <- glm(nwar1 ~ T2nemths1 + nepolity1 + postCW + victory + unintrvnALL + UNneaid1 + eventno2,
         data = dat, family = binomial)
co <- summary(m)$coefficients
vc <- vcovCL(m, cluster = ~ countryname, data = dat, type = "HC0")
z <- co["T2nemths1", "Estimate"] / sqrt(vc["T2nemths1", "T2nemths1"])
n <- nrow(dat)
r <- tanh(abs(z) * sqrt(1 / (n - 3)))
d_est <- sign(z) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
