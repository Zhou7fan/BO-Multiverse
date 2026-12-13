suppressMessages(library(haven))

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

data <- read_sav("POWER MAST MANI and PT EC RECODED data.sav")
data$cond <- factor(data$cond, levels = c(1, 2))
model_data <- subset(data, !is.na(x_ecall) & !is.na(cond))
fit <- lm(x_ecall ~ cond, data = model_data)
fs <- summary(fit)$fstatistic
Fval <- unname(fs["value"])
df1 <- unname(fs["numdf"])
df2 <- unname(fs["dendf"])
n <- nobs(fit)
tval <- summary(fit)$coefficients[2, "t value"]

d_est <- d_t(tval, df2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'F', Fval, df2, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
