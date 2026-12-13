d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

exp1 <- read.csv("1-s2.0-S0010027717300987-mmc1.csv", header = TRUE, stringsAsFactors = FALSE, check.names = FALSE)
exp1$v_NoCue <- suppressWarnings(as.numeric(as.character(exp1$v_NoCue)))
exp1$v_85dBCue <- suppressWarnings(as.numeric(as.character(exp1$v_85dBCue)))
exp1 <- exp1[!is.na(exp1$v_NoCue) & !is.na(exp1$v_85dBCue), ]

tt <- t.test(exp1$v_NoCue, exp1$v_85dBCue, paired = TRUE)
tval <- unname(tt$statistic)
df1 <- unname(tt$parameter)
n <- nrow(exp1)

d_est <- d_t(tval, df1)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df1, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
