library(haven)
library(dplyr)
library(sandwich)
d <- read_dta("GEM_Country_Year.dta")
d <- d %>%
  mutate(countryid = as.numeric(countryid),
         year = as.numeric(year),
         oecd = as.numeric(oecd))
form <- entre_ttl ~ factor(year) + factor(oecd) + medage_20_64
vars <- all.vars(form)
md <- d[complete.cases(d[, vars, drop = FALSE]), ]
m <- lm(form, data = md)
vc <- vcovCL(m, cluster = ~ countryid, data = md, type = "HC1")
est <- coef(m)["medage_20_64"]
se <- sqrt(vc["medage_20_64", "medage_20_64"])
tval <- as.numeric(est / se)
n <- nobs(m)
dfc <- length(unique(md$countryid)) - 1
r <- sqrt(tval^2 / (tval^2 + dfc))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfc, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
