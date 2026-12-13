suppressMessages({library(haven); library(estimatr)})

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

d <- read_dta("table_7_gr10_yr1.dta")
d <- as.data.frame(d)

ctrl_nc <- subset(d, treatment == "C" & copier == 0)
imp_v <- ifelse(is.na(ctrl_nc$mat_score_gr10), 0, ctrl_nc$mat_score_gr10)
imp_m <- as.numeric(is.na(ctrl_nc$mat_score_gr10))
pc <- coef(lm(ctrl_nc$ali_stdscore_gr10 ~ imp_v + imp_m))

dv <- ifelse(is.na(d$mat_score_gr10), 0, d$mat_score_gr10)
dm <- as.numeric(is.na(d$mat_score_gr10))
pred <- pc[1] + pc[2] * dv + pc[3] * dm

ali_adj <- d$ali_stdscore_gr10
sel <- d$copier == 1 & pred < d$ali_stdscore_gr10
ali_adj[sel] <- pred[sel]
d$ali_adj <- ali_adj

m <- lm_robust(ali_adj ~ dum_treat2 + dum_treat3 + dum_treat4 +
                 mean_mat_score_gr10_year1 + mean_mat_score_gr11_year1 +
                 enlace12_math_score08 + enlace12_lang_score08 +
                 dum_region2 + dum_region3 + dum_region4 +
                 state7 + state12 + state11 + state21 + state24,
               data = d, clusters = clavecct, se_type = "stata")

i <- which(names(m$coefficients) == "dum_treat4")
tt <- m$statistic[i]
n <- m$nobs
G <- length(unique(d$clavecct))
df1 <- 86
d_est <- d_t(tt, df1)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d clusters=%d\n', 't', tt, df1, n, G))
cat(sprintf('COHENS_D %.4f\n', d_est))
