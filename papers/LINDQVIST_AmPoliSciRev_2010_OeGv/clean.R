suppressPackageStartupMessages(library(readr))

d <- read_csv("polarizationdata.csv", show_col_types = FALSE)

sub <- d[!is.na(d$DEMO) & d$DEMO == 1 &
         !is.na(d$GOVCONS) & !is.na(d$SD_GOV) & !is.na(d$M_GOV), , drop = FALSE]

m <- lm(GOVCONS ~ SD_GOV + M_GOV, data = sub)

X <- model.matrix(m)
n <- nrow(X)
k <- ncol(X)
e <- resid(m)
w <- e^2 * n / (n - k)
vcov_hc1 <- solve(crossprod(X)) %*% crossprod(X * w, X) %*% solve(crossprod(X))
se_rob <- sqrt(vcov_hc1["SD_GOV", "SD_GOV"])
b <- coef(m)["SD_GOV"]

tval <- b / se_rob
df <- m$df.residual

r <- sqrt(tval^2 / (tval^2 + df))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('STAT_INFO t %.6f df=%.1f n=%d\n', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
