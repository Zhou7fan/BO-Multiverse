suppressMessages(library(haven))
suppressMessages(library(fixest))

d <- read_dta("DATA_1900_2004.dta")
d <- d[d$year >= 1960 & d$year <= 2004, ]
d$yearmo <- d$year * 1000 + d$month
d$statemo <- d$stfips * 1000 + d$month

for (i in 2:12) {
  mf <- as.numeric(d$month == i)
  d[[paste0("sh_0000_m", i)]] <- d$sh_0000 * mf
  d[[paste0("sh_4564_m", i)]] <- d$sh_4564 * mf
  d[[paste0("sh_6599_m", i)]] <- d$sh_6599 * mf
  d[[paste0("lri_m", i)]] <- d$lri * mf
}

d <- d[order(d$stfips, d$year, d$month), ]
d$b10_4 <- d$b10_4 + d$b10_3 + d$b10_2 + d$b10_1

lag1 <- function(x, g) {
  out <- c(NA, x[-length(x)])
  out[!duplicated(g)] <- NA
  out
}
d$L1_b10_4 <- lag1(d$b10_4, d$stfips)
d$L1_b10_9 <- lag1(d$b10_9, d$stfips)
d$L1_b10_10 <- lag1(d$b10_10, d$stfips)
d$D1_b10_4 <- d$b10_4 - d$L1_b10_4
d$D1_b10_9 <- d$b10_9 - d$L1_b10_9
d$D1_b10_10 <- d$b10_10 - d$L1_b10_10

d$i2_b10_4 <- d$i2_ac * d$b10_4
d$i2_b10_9 <- d$i2_ac * d$b10_9
d$i2_b10_10 <- d$i2_ac * d$b10_10
d$L1i2_b10_4 <- lag1(d$i2_b10_4, d$stfips)
d$L1i2_b10_9 <- lag1(d$i2_b10_9, d$stfips)
d$L1i2_b10_10 <- lag1(d$i2_b10_10, d$stfips)
d$D1i2_b10_4 <- d$i2_b10_4 - d$L1i2_b10_4
d$D1i2_b10_9 <- d$i2_b10_9 - d$L1i2_b10_9
d$D1i2_b10_10 <- d$i2_b10_10 - d$L1i2_b10_10

d$year2 <- d$year * d$year
d$yearmo_f <- factor(d$yearmo)
d$statemo_f <- factor(d$statemo)

mfe <- c(paste0("sh_0000_m", 2:12), paste0("sh_4564_m", 2:12),
         paste0("sh_6599_m", 2:12), paste0("lri_m", 2:12))
rhs <- c("D1_b10_4", "D1_b10_9", "D1_b10_10", "L1_b10_4", "L1_b10_9", "L1_b10_10",
         "D1i2_b10_4", "D1i2_b10_9", "D1i2_b10_10", "L1i2_b10_4", "L1i2_b10_9", "L1i2_b10_10",
         "devp25", "devp75", "sh_0000", "sh_4564", "sh_6599", "lri", "i2_ac", mfe)
f <- as.formula(paste("lndrate ~", paste(rhs, collapse = " + "),
                      "+ i(statemo_f, year) + i(statemo_f, year2)",
                      "| yearmo_f + statemo_f"))

m <- feols(f, data = d, weights = ~totalpop, cluster = ~stfips)
ct <- summary(m)$coeftable
tval <- ct["L1i2_b10_10", "t value"]
bval <- ct["L1i2_b10_10", "Estimate"]
seval <- ct["L1i2_b10_10", "Std. Error"]
n <- summary(m)$nobs
G <- length(unique(d$stfips))
df_use <- G - 1

r <- sqrt(tval^2 / (tval^2 + df_use))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf("L1i2_b10_10: b=%.4f se=%.4f t=%.4f n=%d G=%d\n", bval, seval, tval, n, G))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO t %.6f df=%.1f n=%d\n', tval, df_use, n))
