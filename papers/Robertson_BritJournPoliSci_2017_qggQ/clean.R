suppressPackageStartupMessages({
  library(haven)
  library(MASS)
})

robertson <- haven::read_dta("election monitors BJPS.dta")

robertson$vote <- 0
robertson$vote[robertson$non_voter == 1] <- "Non-voter"
robertson$vote[robertson$opp_voter == 1] <- "Opposition"
robertson$vote[robertson$regime_voter == 1] <- "Regime"
robertson$vote <- factor(robertson$vote, levels = c("Opposition", "Regime", "Non-voter"))

robertson$golos_correct <- factor(robertson$golos_correct)

fit <- MASS::polr(ordered(fraud_ordered) ~ vote * golos_correct +
                    polnews + state_tv + vkont + odno + livej + facebook +
                    org_empl + fin_stat + educ + sex + age + moscow + famecon + round,
                  data = robertson, method = "logistic")

b <- coef(fit)["golos_correct1"]
se <- sqrt(vcov(fit)["golos_correct1", "golos_correct1"])
z_val <- as.numeric(b / se)
n_obs <- nrow(model.frame(fit))

r_val <- tanh(abs(z_val) * sqrt(1 / (n_obs - 3))) * sign(z_val)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z_val, 0, n_obs))
cat(sprintf('COHENS_D %.4f\n', d_est))
