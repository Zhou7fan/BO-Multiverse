suppressMessages(library(ordinal))
d <- read.delim("data.tab", stringsAsFactors = FALSE)
d$dv_f <- factor(d$dv, ordered = TRUE)
n <- nrow(d)
allvars <- c("lag_dv", "issue_linkage_structure", "agreement_importance",
             "qmv", "publicity", "lngdp", "foreignpolicy", "euro",
             "new_ms", "presidency", "parl_scrut")
cl_sandwich <- function(p, llf, Ainv, cluster) {
  eps <- 1e-5
  B <- matrix(0, length(p), length(p))
  for (g in unique(cluster)) {
    idx <- which(cluster == g)
    grad <- numeric(length(p))
    for (k in seq_along(p)) {
      e <- numeric(length(p))
      e[k] <- eps
      grad[k] <- (llf(p + e, idx) - llf(p - e, idx)) / (2 * eps)
    }
    B <- B + tcrossprod(grad)
  }
  G <- length(unique(cluster))
  Ainv %*% B %*% Ainv * (G / (G - 1))
}
clm_llf <- function(m, sgn) {
  y <- as.integer(m$y)
  J <- length(levels(m$y))
  nth <- J - 1
  dta <- m$model
  p <- coef(m)
  nm <- names(p)
  i_th <- grep("\\(Intercept\\)", nm)
  i_nom <- setdiff(grep("\\.", nm), i_th)
  i_loc <- setdiff(seq_along(p), c(i_th, i_nom))
  nom_names <- unique(sub("^[0-9]+\\|[0-9]+\\.", "", nm[i_nom]))
  loc_names <- nm[i_loc]
  Z <- if (length(nom_names) > 0) {
    Zm <- model.matrix(as.formula(paste("~", paste(nom_names, collapse = "+"))), data = dta)
    Zm[, colnames(Zm) != "(Intercept)", drop = FALSE]
  } else matrix(0, nrow = length(y), ncol = 0)
  X <- if (length(loc_names) > 0) {
    Xm <- model.matrix(as.formula(paste("~", paste(loc_names, collapse = "+"))), data = dta)
    Xm[, colnames(Xm) != "(Intercept)", drop = FALSE]
  } else matrix(0, nrow = length(y), ncol = 0)
  nK <- ncol(X)
  nL <- ncol(Z)
  force(y)
  force(X)
  force(Z)
  force(nth)
  force(nK)
  force(nL)
  force(sgn)
  function(pp, idx = NULL) {
    if (is.null(idx)) idx <- seq_along(y)
    th <- pp[i_th]
    bK <- if (nK > 0) pp[i_loc] else numeric(0)
    gL <- if (nL > 0) matrix(pp[i_nom], nrow = nth, ncol = nL) else matrix(0, nrow = nth, ncol = 0)
    nn <- length(idx)
    eta <- matrix(0, nn, nth)
    for (j in 1:nth)
      eta[, j] <- th[j] -
        (if (nK > 0) as.matrix(X[idx, , drop = FALSE]) %*% bK else 0) +
        sgn * (if (nL > 0) as.matrix(Z[idx, , drop = FALSE]) %*% gL[j, ] else 0)
    cumP <- plogis(eta)
    Pj <- cbind(cumP, 1) - cbind(0, cumP)
    sum(log(pmax(Pj[cbind(1:nn, y[idx])], 1e-300)))
  }
}
fit_clm <- function(loc_vars, nom_vars) {
  loc <- setdiff(loc_vars, nom_vars)
  lf <- if (length(loc) > 0) paste(loc, collapse = " + ") else "1"
  m <- clm(as.formula(paste("dv_f ~", lf)),
           nominal = if (length(nom_vars) == 0) NULL
                     else as.formula(paste("~", paste(nom_vars, collapse = " + "))),
           data = d)
  ll_p <- clm_llf(m, +1)
  ll_m <- clm_llf(m, -1)
  sgn <- if (abs(ll_p(coef(m)) - as.numeric(logLik(m))) <
             abs(ll_m(coef(m)) - as.numeric(logLik(m)))) +1 else -1
  stopifnot(abs(clm_llf(m, sgn)(coef(m)) - as.numeric(logLik(m))) < 1e-3)
  V <- cl_sandwich(coef(m), clm_llf(m, sgn), vcov(m), d$i_bargain)
  list(b = coef(m), V = V, se = sqrt(diag(V)), m = m)
}
nom_set <- character(0)
for (iter in 1:10) {
  ps <- sapply(allvars, function(v) {
    r <- fit_clm(allvars, union(nom_set, v))
    bv <- r$b
    Vv <- r$V
    idx <- grep(paste0("\\.", v, "$"), names(bv))
    R <- matrix(0, 2, length(bv))
    R[1, idx[1]] <- 1
    R[1, idx[2]] <- -1
    R[2, idx[2]] <- 1
    R[2, idx[3]] <- -1
    W <- as.numeric(t(R %*% bv) %*% solve(R %*% Vv %*% t(R)) %*% (R %*% bv))
    pchisq(W, 2, lower.tail = FALSE)
  })
  names(ps) <- allvars
  add <- names(ps)[!is.na(ps) & ps < 0.05 & !(allvars %in% nom_set)]
  drop <- if (length(nom_set) > 0) nom_set[ps[nom_set] >= 0.05 | is.na(ps[nom_set])] else character(0)
  if (length(add) == 0 && length(drop) == 0) break
  nom_set <- setdiff(union(nom_set, add), drop)
}
cat("Autofit non-parallel set:", paste(nom_set, collapse = ", "), "\n")
r_fin <- fit_clm(allvars, nom_set)
b <- r_fin$b
se <- r_fin$se
cat(sprintf("issue_linkage_structure: coef = %.6f, clustered SE = %.6f\n",
            b["issue_linkage_structure"], se["issue_linkage_structure"]))
z_value <- as.numeric(b["issue_linkage_structure"] / se["issue_linkage_structure"])
r_value <- tanh(abs(z_value) * sqrt(1 / (n - 3)))
d_est <- sign(z_value) * 2 * r_value / sqrt(1 - r_value^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z_value, NA_real_, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
