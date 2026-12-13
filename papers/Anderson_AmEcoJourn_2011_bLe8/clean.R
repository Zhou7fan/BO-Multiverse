suppressMessages(library(haven))

d <- read_dta("household.dta")
vars <- c("cropincacre", "literate", "totland", "bihar", "caste4", "caste5", "domlow")
d <- d[complete.cases(d[vars]), c(vars, "village")]
n <- nrow(d)

m <- lm(cropincacre ~ literate + totland + bihar + caste4 + caste5 + domlow, data = d)
X <- model.matrix(m)
u <- resid(m)
k <- ncol(X)
b <- coef(m)
G <- length(unique(d$village))

meat <- matrix(0, k, k)
for (g in unique(d$village)) {
  idx <- which(d$village == g)
  s <- crossprod(X[idx, , drop = FALSE], u[idx])
  meat <- meat + tcrossprod(s)
}
bread <- solve(crossprod(X))
cadj <- G / (G - 1) * (n - 1) / (n - k)
V <- cadj * (bread %*% meat %*% bread)
se <- sqrt(diag(V))
t_dom <- b["domlow"] / se["domlow"]

df_use <- G - 1
r <- sqrt(t_dom^2 / (t_dom^2 + df_use))
dval <- 2 * r / sqrt(1 - r^2)

cat(sprintf("domlow: coef=%.2f robustSE=%.2f t=%.4f, n=%d, clusters=%d\n",
            b["domlow"], se["domlow"], t_dom, n, G))
cat(sprintf('COHENS_D %.4f\n', dval))
cat(sprintf('STAT_INFO %s %.6f df=%.1f n=%d\n', "t", t_dom, df_use, n))
