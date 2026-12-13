library(haven)
library(dplyr)
library(sandwich)
df <- read_dta("replication.dta")
df <- df %>%
  filter(year >= 2000 & year <= 2011) %>%
  filter(provid != 540000) %>%
  mutate(year = as.integer(year),
         network = as.integer(bin_mleader2currentsec)) %>%
  arrange(cityid, year)
controls <- c("loggdp", "logpop", "startmsec_loggdp", "startmayor_loggdp",
              "startmsec_logpop", "startmayor_logpop", "startmsec_loginvest",
              "startmayor_loginvest", "mayorage", "msecage", "msec_female",
              "mayor_female", "msec_edu", "mayor_edu")
form <- as.formula(paste("gdpidx ~ network +", paste(controls, collapse = " + "),
                         "+ factor(cityid) + factor(year)"))
vars <- all.vars(form)
md <- df %>% select(all_of(vars)) %>% na.omit()
m <- lm(form, data = md)
vc <- vcovCL(m, cluster = ~ cityid, data = md, type = "HC1")
tval <- as.numeric(coef(m)["network"] / sqrt(vc["network", "network"]))
n <- nobs(m)
dfc <- length(unique(md$cityid)) - 1
r <- sqrt(tval^2 / (tval^2 + dfc))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfc, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
