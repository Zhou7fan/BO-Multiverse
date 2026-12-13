d_from_stat <- function(st, val, df, n) {
  if (st == "t") { r <- sqrt(val^2/(val^2+df)); d <- 2*r/sqrt(1-r^2) }
  else if (st == "z") { r <- tanh(abs(val)*sqrt(1/(n-3))); d <- 2*r/sqrt(1-r^2) }
  else if (st == "F") { r <- sqrt(val/(val+df)); d <- 2*r/sqrt(1-r^2) }
  else d <- NA
  return(d * sign(val))
}
suppressMessages(library(haven))
d <- read_sav("Liu Lamberton Haws JM 2015 Study 1a Data - Blinded.sav")
d2 <- d[d$exclude == 0, ]
m <- lm(dv_index3 ~ condition, data = d2)
f <- summary(m)$fstatistic["value"]
d_est <- d_from_stat("F", f, m$df.residual, nrow(d2))
cat(sprintf("dv_index3 ~ condition: F(1,%d)=%.4f  d=%.6f\n", m$df.residual, f, d_est))
cat(sprintf('COHENS_D %.4f\n', d_est))
