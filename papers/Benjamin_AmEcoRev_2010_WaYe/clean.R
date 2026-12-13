suppressPackageStartupMessages(library(haven))

df_1 <- read_dta("Experiment1.dta")
df_1A <- df_1[df_1$raceA == 1, , drop = FALSE]

idx <- setdiff(29:74, c(32, 73))
mat <- df_1A[, idx, drop = FALSE]
mat <- lapply(mat, function(x) tolower(as.character(x)))
mat <- as.data.frame(mat, stringsAsFactors = FALSE)
is_code <- as.matrix(mat == "a")
pc <- rowSums(is_code, na.rm = TRUE) / length(idx)
trt <- df_1A$qnaire
ok <- !is.na(pc) & is.finite(pc) & !is.na(trt)
g <- factor(trt[ok])
tt <- t.test(pc[ok] ~ g, var.equal = TRUE)

t_val <- as.numeric(tt$statistic)
df <- as.numeric(tt$parameter)
n <- sum(ok)

d_est <- 2 * t_val / sqrt(df)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', t_val, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
