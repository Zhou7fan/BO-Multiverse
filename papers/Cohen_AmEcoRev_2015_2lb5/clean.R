d_from_stat <- function(st, val, df, n) {
  if (st == "t") { r <- sqrt(val^2/(val^2+df)); d <- 2*r/sqrt(1-r^2) }
  else if (st == "z") { r <- tanh(abs(val)*sqrt(1/(n-3))); d <- 2*r/sqrt(1-r^2) }
  else d <- NA
  return(d * sign(val))
}
suppressMessages(library(haven)); suppressMessages(library(fixest))
d <- read_dta("AER2013-0267_data-code/ACT_IllLvlMainWithMalProbs_FINAL_pub.dta")
d2 <- d[d$first_ep==1 & d$ex_post==0 & d$rdt_any==0, ]
d2$act_any <- as.integer(d2$act40 | d2$act60 | d2$act100)
m <- feols(took_act ~ act_any + i(totstrata) + ex_post + B_head_age_imputed + B_head_age_missing, data = d2, cluster = ~householdid)
tval <- summary(m)$coeftable["act_any", "t value"]
idx <- which(complete.cases(d2[, c("took_act", "act_any", "totstrata", "ex_post",
                                   "B_head_age_imputed", "B_head_age_missing", "householdid")]))
nc <- length(unique(d2$householdid[idx]))
df_use <- nc - 1
d_est <- d_from_stat("t", tval, df_use, length(idx))
cat(sprintf("act_any t=%.4f n=%d clusters=%d\n", tval, length(idx), nc))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO t %.6f df=%.1f n=%d\n', tval, df_use, length(idx)))
