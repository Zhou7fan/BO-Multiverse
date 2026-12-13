options(warn = -1)

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

dat <- read.csv("Study1Data.csv", check.names = FALSE, stringsAsFactors = FALSE)

condition <- tolower(trimws(as.character(dat[["Condition"]])))
race <- tolower(trimws(as.character(dat[["Race"]])))
x <- dat[["WhiteBlackBIAT"]]

idx <- !is.na(condition) & condition == "good" & !is.na(race) & race == "black"
fc <- grep("^filter", names(dat), value = TRUE)[1]
fv <- dat[[fc]]
idx <- idx & !is.na(fv) & fv == 1
ok <- idx & !is.na(x)

tt <- t.test(x[ok], mu = 0)
value <- as.numeric(tt$statistic)
df <- as.numeric(tt$parameter)
n <- sum(ok)

d_est <- d_t(value, df)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', value, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
