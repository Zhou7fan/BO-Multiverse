suppressPackageStartupMessages(library(haven))

d <- read_dta("targeting.dta")

s <- subset(d, polrel == 1 & year >= 1941 & year <= 2000)

f5 <- attack1 ~ hostileMID + polity2 + s_un_reg + cap_2 + pwrratio + postArt56 +
  postCW + prgmyrs + NCAnosafetodate + cap_1 + contig + noattackyrs +
  `_spline1a` + `_spline2a` + `_spline3a`

cc <- complete.cases(s[, all.vars(f5)])
dat <- s[cc, ]

fit <- glm(f5, data = dat, family = binomial())
X <- model.matrix(fit)
y <- fit$y
p <- fit$fitted.values
b_hat <- coef(fit)
N <- nobs(fit)
k <- length(b_hat)

W <- p * (1 - p)
Qii <- lm.influence(lm.wfit(x = X, w = W, y = y))$hat / W
ksi <- 0.5 * Qii * (2 * p - 1)
bias <- coef(lm.wfit(x = X, w = W, y = ksi))
b <- b_hat - bias

s_i <- (y - p) * X
g <- rowsum(s_i, group = dat$dyadid)
G <- nrow(g)
meat <- crossprod(g)
H <- crossprod(X, W * X)
V <- solve(H) %*% meat %*% solve(H)
V <- V * (G / (G - 1))
V <- V * (N / (N + k))^2
se <- sqrt(diag(V))

z_val <- as.numeric(b["hostileMID"] / se["hostileMID"])
n_used <- N

r_val <- tanh(abs(z_val) * sqrt(1 / (n_used - 3)))
d_val <- 2 * r_val / sqrt(1 - r_val^2)
d_val <- d_val * sign(z_val)

cat(sprintf("hostileMID: b=%.4f se=%.4f z=%.4f p=%.4f n=%d\n",
            b["hostileMID"], se["hostileMID"], z_val,
            2 * pnorm(-abs(z_val)), n_used))
cat(sprintf('COHENS_D %.4f\n', d_val))
cat(sprintf('STAT_INFO %s %.6f df=%.1f n=%d\n', "z", z_val, NA, n_used))
