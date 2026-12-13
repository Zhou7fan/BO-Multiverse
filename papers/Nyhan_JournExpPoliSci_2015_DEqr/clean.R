suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
})

dat <- read_dta("causal-replication.dta")

num <- function(x) {
  if (inherits(x, "haven_labelled")) x <- as.numeric(x)
  if (is.factor(x)) x <- as.numeric(as.character(x))
  suppressWarnings(as.numeric(x))
}

dat$outcome <- num(dat[["resigninvest"]])
dat$denial_num <- num(dat[["denial"]])
dat$causal_num <- num(dat[["causal"]])
dat$innuendo_num <- num(dat[["innuendo"]])

dat <- dat %>%
  mutate(condition = case_when(
    denial_num == 1 ~ "denial",
    causal_num == 1 ~ "causal",
    innuendo_num == 1 ~ "innuendo",
    TRUE ~ NA_character_
  ))

dat$w <- num(dat[["aw"]])

model_data <- dat %>%
  filter(!is.na(outcome), !is.na(condition), !is.na(w), w > 0) %>%
  mutate(condition = factor(condition, levels = c("denial", "causal", "innuendo")))

fit <- lm(outcome ~ condition, data = model_data, weights = w)
cf <- summary(fit)$coefficients
tval <- cf["conditioncausal", "t value"]
df <- fit$df.residual
n <- nrow(model_data)

r_val <- sqrt(tval^2 / (tval^2 + df)) * sign(tval)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
