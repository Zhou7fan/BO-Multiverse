suppressPackageStartupMessages({
  library(haven)
  library(lme4)
  library(dplyr)
})

d <- read_dta("SANDERS_Replication.dta") %>%
  mutate(change_w3w2 = abs(w3pro - w2pro),
         w2pro2 = w2pro^2) %>%
  rename(RationalJustification = DQ_jlev,
         Group = small_gr)

controls <- c("female", "age", "education", "workingclass", "catholic", "protestant",
              "religios", "leftrigh", "leftrigh2", "leftparty2", "rightparty2",
              "v3q65_2", "v3q65_3", "v3q65_4", "v3q65_5", "know_change",
              "pressure_above_w2_pro", "pressure_below_w2_pro")

vars <- c("change_w3w2_log", "RationalJustification", "Group", controls)
d_complete <- d %>% filter(complete.cases(.[vars]))

form <- as.formula(paste("change_w3w2_log ~ RationalJustification +",
                         paste(controls, collapse = " + "),
                         "+ (1 | Group)"))

m <- suppressMessages(suppressWarnings(
  lmer(form, data = d_complete, REML = TRUE,
       control = lmerControl(optimizer = "bobyqa"))
))

coefs <- summary(m)$coefficients
z <- coefs["RationalJustification", "t value"]
n <- nobs(m)
d_est <- 2 * z / sqrt(n - 4)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
