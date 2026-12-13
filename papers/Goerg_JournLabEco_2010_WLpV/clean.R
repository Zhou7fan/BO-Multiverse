suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
})

ds <- read_dta("data_revision.dta")

d <- ds %>%
  mutate(
    bonus_num = as.numeric(bonus),
    work_num = as.numeric(work)
  ) %>%
  filter(
    treatment %in% c("345COM", "444COM"),
    !is.na(bonus_num), bonus_num == 4,
    !is.na(work_num)
  ) %>%
  mutate(
    treatment = factor(treatment, levels = c("345COM", "444COM"))
  )

tt <- t.test(work_num ~ treatment, data = d, var.equal = TRUE)

n <- nrow(d)
df <- unname(tt$parameter)
stat <- unname(tt$statistic)

r <- sqrt(stat^2 / (stat^2 + df))
d_est <- sign(stat) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', stat, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
