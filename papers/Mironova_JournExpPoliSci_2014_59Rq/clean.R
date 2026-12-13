library(haven)

data <- read_dta("JEPS_replication_data.dta")

for (v in c("borderregion", "albregion", "serbregion", "regions", "serb", "d12outgroup")) {
  if (v %in% names(data)) data[[v]] <- as.numeric(data[[v]])
}

d <- subset(data, regions != 1)

res <- t.test(d12outgroup ~ serbregion, data = d, var.equal = FALSE)
tval <- unname(res$statistic)
dfval <- unname(res$parameter)
mf <- model.frame(d12outgroup ~ serbregion, data = d, na.action = na.omit)
n <- nrow(mf)

r <- sqrt(tval^2 / (tval^2 + dfval))
d_est <- 2 * r / sqrt(1 - r^2) * sign(tval)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', tval, dfval, n))

cat(sprintf('COHENS_D %.4f\n', d_est))
