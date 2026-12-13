files <- c("Estimation Data - Kuo (JWzJ).csv", "Data.csv")
file_use <- files[file.exists(files)][1]
df <- read.csv(file_use, stringsAsFactors = FALSE, check.names = FALSE)

vars <- c("OUTCOME", "P95", "P02", "P10", "P13", "P15", "COH1DUR", "AGE")
dsub <- df[complete.cases(df[, vars, drop = FALSE]), , drop = FALSE]

fit <- suppressWarnings(nnet::multinom(OUTCOME ~ P95 + P02 + P10 + P13 + P15 + COH1DUR + AGE,
                                       data = dsub, maxit = 500, trace = FALSE))

sm <- summary(fit)
zmat <- sm$coefficients / sm$standard.errors
z_val <- zmat["3", "P13"]
n_val <- nrow(dsub)

r_val <- tanh(abs(z_val) * sqrt(1 / (n_val - 3))) * sign(z_val)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z_val, 0, n_val))
cat(sprintf('COHENS_D %.4f\n', d_est))
