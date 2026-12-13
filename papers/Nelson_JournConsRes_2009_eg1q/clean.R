library(readxl)

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

dat <- read_excel("study 2 data.xlsx")
dat$condition <- factor(dat$condition, levels = c("good", "no"))
t_res <- t.test(enjoyrelativ ~ condition, data = dat, var.equal = TRUE)
t_stat <- unname(t_res$statistic)
df <- unname(t_res$parameter)
n <- sum(complete.cases(dat$enjoyrelativ, dat$condition))

d_est <- d_t(t_stat, df)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', t_stat, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
