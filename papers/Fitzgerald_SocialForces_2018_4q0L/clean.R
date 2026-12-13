suppressMessages(library(haven))
d <- read_dta("osfdata/Processed files/compiled.dta")
epa <- read_dta("osfdata/Processed files/epa.dta")
d <- merge(d, epa, by = c("State", "year"), all.x = FALSE)
d <- d[d$year >= 7 & d$year <= 13, ]
d <- d[order(d$State, d$year), ]
stopifnot(nrow(d) == 350, length(unique(d$State)) == 50, length(unique(d$year)) == 7)
d$manu_gdp <- d$manuf / d$gdp * 100
d$ln_epa <- log(d$epa)
d$ln_wrkhrs <- log(d$wrkhrs)
d$ln_laborprod <- log(d$laborprod)
d$ln_pop <- log(d$pop)
d$ln_manu_gdp <- log(d$manu_gdp)
d$ln_energy <- log(d$energy)
d$ln_workpop <- log(d$workpop)
frm <- ln_epa ~ ln_wrkhrs + ln_laborprod + ln_pop + ln_manu_gdp +
  ln_energy + ln_workpop + factor(State) + factor(year)
X <- model.matrix(frm, data = d)
y <- d$ln_epa
panel <- d$State
n <- length(y)
panels <- unique(panel)
k <- ncol(X)
pw_est <- function(y, X, panel, maxit = 100, tol = 1e-7) {
  rho <- 0
  for (it in 1:maxit) {
    yT <- numeric(n)
    XT <- matrix(0, n, ncol(X))
    for (i in panels) {
      idx <- which(panel == i)
      Ti <- length(idx)
      w1 <- sqrt(1 - rho^2)
      yT[idx[1]] <- w1 * y[idx[1]]
      XT[idx[1], ] <- w1 * X[idx[1], ]
      if (Ti > 1) {
        yT[idx[-1]] <- y[idx[-1]] - rho * y[idx[-Ti]]
        XT[idx[-1], ] <- X[idx[-1], ] - rho * X[idx[-Ti], ]
      }
    }
    fit <- lm.fit(XT, yT)
    e <- as.numeric(yT - XT %*% fit$coefficients)
    num <- 0
    den <- 0
    for (i in panels) {
      idx <- which(panel == i)
      Ti <- length(idx)
      if (Ti > 1) {
        num <- num + sum(e[idx[-1]] * e[idx[-Ti]])
        den <- den + sum(e[idx[-Ti]]^2)
      }
    }
    newrho <- num / den
    if (abs(newrho - rho) < tol) {
      rho <- newrho
      break
    }
    rho <- newrho
  }
  yT <- numeric(n)
  XT <- matrix(0, n, ncol(X))
  for (i in panels) {
    idx <- which(panel == i)
    Ti <- length(idx)
    w1 <- sqrt(1 - rho^2)
    yT[idx[1]] <- w1 * y[idx[1]]
    XT[idx[1], ] <- w1 * X[idx[1], ]
    if (Ti > 1) {
      yT[idx[-1]] <- y[idx[-1]] - rho * y[idx[-Ti]]
      XT[idx[-1], ] <- X[idx[-1], ] - rho * X[idx[-Ti], ]
    }
  }
  fit <- lm.fit(XT, yT)
  b <- fit$coefficients
  e <- as.numeric(yT - XT %*% b)
  XpX_inv <- solve(crossprod(XT))
  V <- XpX_inv * (sum(e^2) / (n - k))
  se <- sqrt(diag(V))
  list(b = b, se = se, rho = rho)
}
res <- pw_est(y, X, panel)
iw <- which(colnames(X) == "ln_wrkhrs")
b_wrk <- res$b[iw]
se_wrk <- res$se[iw]
t_wrk <- b_wrk / se_wrk
df_est <- n - k
r_conv <- sqrt(t_wrk^2 / (t_wrk^2 + df_est))
d_est <- sign(t_wrk) * 2 * r_conv / sqrt(1 - r_conv^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', t_wrk, df_est, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
