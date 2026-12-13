d_z <- function(z, n) {
  r <- tanh(abs(z) * sqrt(1 / (n - 3)))
  2 * r / sqrt(1 - r^2) * sign(z)
}

data <- read.csv("compressed_regression_dat.csv", stringsAsFactors = FALSE)

keep <- c("recog1duml", "nukeduma", "Dim.1", "Dim.2", "Dim.3")
dat_mod <- data[complete.cases(data[, keep]), ]

fit <- glm(recog1duml ~ nukeduma + Dim.1 + Dim.2 + Dim.3,
           data = dat_mod, family = binomial(link = "logit"))
coef_sum <- summary(fit)$coefficients
z_value <- coef_sum["nukeduma", "z value"]
n_obs <- nrow(dat_mod)

d_est <- d_z(z_value, n_obs)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z_value, 0, n_obs))
cat(sprintf('COHENS_D %.4f\n', d_est))
