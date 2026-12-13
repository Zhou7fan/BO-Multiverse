suppressPackageStartupMessages(library(readxl))

f <- list.files(pattern = "\\.xls$", full.names = TRUE)[1]
df <- read_excel(f, skip = 1, sheet = 3)
df <- df[df$ID != "14", ]
tt <- t.test(Intimacy ~ cnd, data = df, var.equal = TRUE)

tval <- unname(tt$statistic)
dfval <- unname(tt$parameter)
nval <- nrow(df)

r <- sqrt(tval^2 / (tval^2 + dfval))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, dfval, nval))
cat(sprintf('COHENS_D %.4f\n', d_est))
