suppressMessages(library(haven))

d <- read_dta("Women in Leg CPS Replication Data 1 19 2009_1.dta")

d <- d[!is.na(d$electionrank) & !is.na(d$polity2) & d$polity2 >= 6 & !is.na(d$npctwomenlegsal), ]

vars <- c("npctwomenlegsal", "avg_ballot_0", "logm_dist", "yrssuffrage", "lnsgdppcuscon", "fempctlabor",
          "country", "electionrank")
d <- d[complete.cases(d[, vars]), ]
d <- d[order(d$country, d$electionrank), ]

y <- as.matrix(d[, "npctwomenlegsal", drop = FALSE])
X <- as.matrix(cbind("(Intercept)" = 1,
                     d[, c("avg_ballot_0", "logm_dist", "yrssuffrage", "lnsgdppcuscon", "fempctlabor")]))
ids <- unique(d$country)
n <- nrow(d)

m0 <- lm.fit(X, y)
e <- m0$residuals
rho <- rep(0, n)
for (i in ids) {
  idx <- which(d$country == i)
  Ti <- length(idx)
  if (Ti < 2) { rho[idx] <- 0; next }
  num <- sum(e[idx[-1]] * e[idx[-Ti]])
  den <- sum(e[idx]^2)
  rho_i <- if (den != 0) num / den else 0
  rho_i <- max(-0.999, min(0.999, rho_i))
  rho[idx] <- rho_i
}

ys <- numeric(n)
Xs <- matrix(0, n, ncol(X))
for (i in ids) {
  idx <- which(d$country == i)
  Ti <- length(idx)
  f1 <- sqrt(1 - rho[idx[1]]^2)
  ys[idx[1]] <- f1 * y[idx[1]]
  Xs[idx[1], ] <- f1 * X[idx[1], ]
  if (Ti >= 2) {
    for (j in 2:Ti) {
      ys[idx[j]] <- y[idx[j]] - rho[idx[j]] * y[idx[j - 1]]
      Xs[idx[j], ] <- X[idx[j], ] - rho[idx[j]] * X[idx[j - 1], ]
    }
  }
}

m1 <- lm.fit(Xs, ys)
b <- m1$coefficients
e_star <- m1$residuals
names(b) <- colnames(X)

tvals <- d$electionrank
k <- ncol(X)
XtXinv <- solve(crossprod(Xs))
XtOX <- matrix(0, k, k)
idx_list <- split(seq_len(n), d$country)
for (a in seq_along(idx_list)) {
  ia <- idx_list[[a]]; ta <- tvals[ia]
  for (bb in seq_along(idx_list)) {
    ib <- idx_list[[bb]]; tb <- tvals[ib]
    common <- intersect(ta, tb)
    if (length(common) == 0) next
    ea <- e_star[ia][match(common, ta)]
    eb <- e_star[ib][match(common, tb)]
    sig <- sum(ea * eb) / length(common)
    for (ct in common) {
      xa <- Xs[ia[match(ct, ta)], , drop = FALSE]
      xb <- Xs[ib[match(ct, tb)], , drop = FALSE]
      XtOX <- XtOX + sig * crossprod(xa, xb)
    }
  }
}
V <- XtXinv %*% XtOX %*% XtXinv
se <- sqrt(diag(V))
names(se) <- colnames(X)

b_ballot <- b["avg_ballot_0"]
se_ballot <- se["avg_ballot_0"]
z <- b_ballot / se_ballot

r_val <- tanh(abs(z) * sqrt(1 / (n - 3))) * sign(z)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z, 0.0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
