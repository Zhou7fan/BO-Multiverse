d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

study1 <- read.csv('Study1Data.csv', stringsAsFactors = FALSE, na.strings = c('NA', '<NA>', ''))

att_pre <- rowMeans(study1[, c('att1', 'att2', 'att3')], na.rm = TRUE)
att_post <- rowMeans(study1[, c('att1_T2', 'att2_T2', 'att3_T2')], na.rm = TRUE)
cert <- rowMeans(study1[, paste0('cert', 1:7)], na.rm = TRUE)
hi <- pmax(study1$pos, study1$neg)
lo <- pmin(study1$pos, study1$neg)
amb <- (lo + hi) / 2 - (hi - lo)
change <- abs(att_post - att_pre)
att_extremity_pre <- abs(att_pre - 4)

dat <- data.frame(change = change, cert = cert, amb = amb, att_extremity_pre = att_extremity_pre)
dat <- dat[complete.cases(dat), ]

mod <- lm(change ~ cert * amb + att_extremity_pre, data = dat)
co <- summary(mod)$coefficients
int_name <- grep(':', rownames(co), value = TRUE)[1]
tval <- co[int_name, 't value']
df_res <- mod$df.residual
n_obs <- nobs(mod)

d_est <- d_t(tval, df_res)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df_res, n_obs))
cat(sprintf('COHENS_D %.4f\n', d_est))
