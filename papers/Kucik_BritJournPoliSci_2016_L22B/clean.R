suppressMessages(library(haven))
suppressMessages(library(fixest))

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

d <- read_dta("S0007123414000520sup002.dta")
d <- subset(d, earlysettle == 1)
m <- feols(imports_post ~ complainant + imports_tminus1 + ln_gdp_resp + ln_gdp_part + dempair + ln_total_imports | dispute_combined, data = d, cluster = ~dispute_combined)
ct <- summary(m)$coeftable
tval <- ct["complainant", "t value"]
G <- length(unique(d$dispute_combined))
df <- G - 1
n <- nrow(d)

d_est <- d_t(tval, df)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
