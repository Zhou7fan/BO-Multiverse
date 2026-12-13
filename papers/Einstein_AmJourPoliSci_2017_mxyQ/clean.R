suppressPackageStartupMessages({
  library(haven)
  library(dplyr)
  library(estimatr)
})

df <- read_stata("HousingAuditAJPSFinalPublic_Unidentified.dta")

df <- df %>%
  mutate(
    is_excluded = is.na(Response_Dichotomous),
    race_group = case_when(
      grepl("hispanic", TreatmentGroup, ignore.case = TRUE) ~ "hisp",
      grepl("black", TreatmentGroup, ignore.case = TRUE) ~ "black",
      grepl("white", TreatmentGroup, ignore.case = TRUE) ~ "white",
      TRUE ~ NA_character_
    ),
    is_respond = case_when(
      Response_Dichotomous == 1 ~ TRUE,
      Response_Dichotomous == 0 ~ FALSE,
      TRUE ~ NA
    ),
    ProperName = suppressWarnings(as.numeric(ProperName))
  )

df_analytic_responds <- df %>%
  filter(!is_excluded, is_respond == TRUE, !is.na(ProperName), !is.na(race_group)) %>%
  mutate(race_group = factor(race_group, levels = c("hisp", "black", "white")))

model <- lm_robust(ProperName ~ race_group, data = df_analytic_responds, se_type = "HC2")

stat <- unname(model$statistic["race_groupwhite"])
if (is.na(stat) || length(stat) == 0) {
  cf <- model$statistic
  idx <- grep("white", names(cf))
  if (length(idx) > 0) {
    stat <- unname(cf[idx[1]])
  } else {
    stop("Cannot find white coefficient")
  }
}
stat <- abs(stat)

n <- as.integer(nobs(model))
rz <- tanh(abs(stat) * sqrt(1 / (n - 3)))
d_est <- sign(stat) * 2 * rz / sqrt(1 - rz^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', stat, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
