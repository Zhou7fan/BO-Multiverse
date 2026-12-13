suppressPackageStartupMessages(library(haven))
options(warn = -1)

dat <- read_dta("ZA4054.dta")

d0 <- dat[, c("V3", "V589", "V44", "V580", "V592", "V578", "V617")]
d0[] <- lapply(d0, function(x) as.numeric(haven::zap_labels(x)))

d0$maj_fedmin <- NA_real_
set_min <- function(d, ctry, lang, val) {
  idx <- which(d$V3 == ctry & d$V589 == lang)
  d$maj_fedmin[idx] <- val
  d
}
d0 <- set_min(d0, 4, 10, 0);  d0 <- set_min(d0, 4, 27, 1)
d0 <- set_min(d0, 8, 19, 0);  d0 <- set_min(d0, 8, 27, 1)
d0 <- set_min(d0, 9, 20, 0);  d0 <- set_min(d0, 9, 27, 1)
d0 <- set_min(d0, 14, 30, 0); d0 <- set_min(d0, 14, 28, 1)

d0$lr <- d0$V44
d0$lr[!is.na(d0$lr) & d0$lr %in% c(98, 99)] <- NA
d0$age <- d0$V580
d0$educ <- d0$V592
d0$educ[!is.na(d0$educ) & d0$educ == 4] <- NA
d0$female <- d0$V578 - 1
d0$income <- (-1 * d0$V617) + 4
d0$income[!is.na(d0$income) & d0$V617 == 6] <- NA

vars <- c("lr", "maj_fedmin", "age", "educ", "female", "income", "V3")
dm <- d0[complete.cases(d0[, vars]), ]

m <- lm(lr ~ maj_fedmin + age + educ + female + income + V3, data = dm)
co <- summary(m)$coefficients

tval <- co["maj_fedmin", "t value"]
df <- m$df.residual
n <- nobs(m)

r <- sqrt(tval^2 / (tval^2 + df))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
