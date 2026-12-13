suppressPackageStartupMessages(library(estimatr))
dat <- read.csv("final_data.csv", stringsAsFactors = FALSE)
for (v in c("zakaibag", "treated", "girl", "school_id")) {
  if (v %in% names(dat)) dat[[v]] <- as.numeric(dat[[v]])
}
g <- subset(dat, girl == 1)
g <- g[complete.cases(g[, c("zakaibag", "treated", "school_id")]), ]
m <- lm_robust(zakaibag ~ treated, data = g, clusters = school_id, se_type = "stata")
s <- summary(m)$coefficients
tval <- s["treated", "t value"]
n <- m$nobs
df <- n - 2
r <- sqrt(tval^2 / (tval^2 + df))
d_est <- 2 * r / sqrt(1 - r^2) * sign(tval)
cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
