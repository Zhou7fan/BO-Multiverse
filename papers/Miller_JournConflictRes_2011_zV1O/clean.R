library(haven)
dat <- read_dta("scamerica5_PFQSU.dta")

f1 <- lcoupsum ~ rcoupbin + rwar + cinc + polity2l + llrgdpch + ethfrac + regconf + forceend
f2 <- originit ~ cinc + polity2l + llrgdpch + ethfrac + regconf + nborder + lagforceend + lnumber

uv <- union(all.vars(f1), all.vars(f2))
dat <- dat[complete.cases(dat[, uv]), ]

mf1 <- model.frame(f1, dat)
y1 <- model.response(mf1)
x1 <- model.matrix(f1, mf1)
mf2 <- model.frame(f2, dat)
y2 <- model.response(mf2)
x2 <- model.matrix(f2, mf2)

X <- cbind(x1, x2)
X <- X[, unique(colnames(X)), drop = FALSE]

J2 <- matrix(0, ncol(X), ncol(x2))
for (i in seq_len(ncol(x2))) J2[match(colnames(x2)[i], colnames(X)), i] <- 1

m1 <- lm(y1 ~ X - 1)
m2 <- glm(y2 ~ X - 1, family = binomial(link = "probit"))

yhat1 <- m1$fitted.values
yhat2 <- as.numeric(X %*% coef(m2))
PI1 <- m1$coefficients
PI2 <- m2$coefficients
V0 <- vcov(m2)
sigma1sq <- sum(m1$residuals^2) / m1$df.residual
sigma12 <- 1 / length(y2) * sum(y2 * m1$residuals / dnorm(yhat2))

m2b <- glm(y2 ~ yhat1 + x2 - 1, family = binomial(link = "probit"))
sm2 <- summary(m2b)

gamma2 <- m2b$coefficients[1]
dd <- gamma2^2 * sigma1sq - 2 * gamma2 * sigma12
G <- cbind(PI1, J2)

XX <- crossprod(X)
GV <- t(G) %*% solve(V0)
GVG <- solve(GV %*% G)
Valpha2 <- GVG + dd * GVG %*% GV %*% solve(XX) %*% solve(V0) %*% G %*% GVG

se_corr <- sqrt(diag(Valpha2))
z <- coef(sm2)[1, 1] / se_corr[1]
n <- length(y2)

r <- tanh(z * sqrt(1 / (n - 3)))
d_est <- 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO z %.6f n=%d\n', z, n))
