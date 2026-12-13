dat <- read.csv("data.csv", stringsAsFactors = FALSE, check.names = FALSE)

if (!"MiniK_Total" %in% names(dat)) {
  mk <- grep("^MiniK_[0-9]+$", names(dat), value = TRUE)
  dat$MiniK_Total <- rowSums(dat[, mk, drop = FALSE])
}
if (!"DSM5_Total" %in% names(dat)) {
  ds <- grep("^DSM5_[0-9]+$", names(dat), value = TRUE)
  dat$DSM5_Total <- rowSums(dat[, ds, drop = FALSE])
}

vars <- c("DSM5_Total", "MiniK_Total", "Age")
dsub <- dat[complete.cases(dat[, vars, drop = FALSE]), vars, drop = FALSE]

m <- lm(DSM5_Total ~ MiniK_Total + Age, data = dsub)
co <- summary(m)$coefficients

tval <- unname(co["MiniK_Total", "t value"])
df <- unname(m$df.residual)
n <- as.integer(nobs(m))

d_est <- 2 * tval / sqrt(df)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
