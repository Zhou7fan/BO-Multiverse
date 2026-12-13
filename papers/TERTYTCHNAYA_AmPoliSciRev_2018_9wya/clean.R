library(haven)
library(sandwich)

d_z <- function(z, n) {
  r <- tanh(abs(z) * sqrt(1 / (n - 3)))
  2 * r / sqrt(1 - r^2) * sign(z)
}

d <- as.data.frame(haven::read_sav("DataJasper.sav"))

dv <- "difftrustaltpres"
iv <- "amountconverted"
ctrl <- c("y2", "y3", "y4", "agriloss", "affected_landsl")
ctrl <- ctrl[ctrl %in% names(d)]
cl <- "hhid"

vars <- unique(c(dv, iv, ctrl, cl))
dd <- d[complete.cases(d[, vars, drop = FALSE]), , drop = FALSE]
f <- as.formula(paste(dv, "~", paste(c(iv, ctrl), collapse = " + ")))
fit <- lm(f, data = dd)
cf <- coef(fit)
V <- sandwich::vcovCL(fit, cluster = dd[[cl]], type = "HC0")
se <- sqrt(V[iv, iv])
zval <- cf[[iv]] / se
nval <- nobs(fit)

d_est <- d_z(zval, nval)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', zval, 0, nval))
cat(sprintf('COHENS_D %.4f\n', d_est))
