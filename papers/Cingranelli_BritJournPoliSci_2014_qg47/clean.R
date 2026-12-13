library(haven)
library(dplyr)
library(MASS)

rep_data <- read_dta("S0007123413000070sup002.dta")

rep_data <- rep_data %>%
  mutate(year = as.integer(year)) %>%
  filter(year != 2008) %>%
  filter(is.na(tax_rev_new) | tax_rev_new <= 100) %>%
  mutate(income_log = log(income))

model <- polr(
  as.factor(ciri_physint) ~ ciri_physint_lag +
    tax_rev_new +
    tot_rev_new +
    log_pop +
    income_log +
    p_democ +
    extconf +
    intconf +
    ukcol,
  data = rep_data,
  Hess = TRUE
)

z_val <- summary(model)$coefficients["tax_rev_new", "t value"]
n_obs <- nrow(model$model)

r_val <- tanh(abs(z_val) * sqrt(1 / (n_obs - 3))) * sign(z_val)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z_val, 0.0, n_obs))
cat(sprintf('COHENS_D %.4f\n', d_est))
