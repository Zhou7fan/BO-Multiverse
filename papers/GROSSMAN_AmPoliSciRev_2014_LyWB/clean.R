d_from_stat <- function(st, val, df, n) {
  if (st == "t") { r <- sqrt(val^2/(val^2+df)); d <- 2*r/sqrt(1-r^2) }
  else if (st == "z") { r <- tanh(abs(val)*sqrt(1/(n-3))); d <- 2*r/sqrt(1-r^2) }
  else if (st == "F") { r <- sqrt(val/(val+df)); d <- 2*r/sqrt(1-r^2) }
  else if (st == "chi2") { r <- tanh(sqrt(val)*sqrt(1/(n-3))); d <- 2*r/sqrt(1-r^2) }
  else d <- NA
  return(d * sign(val))
}
suppressMessages(library(haven)); suppressMessages(library(lme4))
d <- read_dta("DistrictFormation.dta")
d2 <- subset(d, ncounties != 1)
m <- glmer(splinter ~ DEC_rep + margA + ethdiff + ncounties + region2 + region3 + region4 + period3 + period4 + (1|id), data = d2, family = binomial)
z <- coef(summary(m))["DEC_rep", "z value"]
d_est <- d_from_stat("z", z, NA, nobs(m))
cat(sprintf("DEC_rep z=%.4f  d=%.6f\n", z, d_est))
cat(sprintf('COHENS_D %.4f\n', d_est))
