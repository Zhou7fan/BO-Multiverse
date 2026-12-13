library(haven)
data <- read_sav("Study 1.sav")
names(data) <- c("age", "gender", "religion", "politics1", "politics2",
                 "closeRelationships", "superiors", "israeliNGOs", "externalNGOs")
wsc <- data[, c("closeRelationships", "superiors", "israeliNGOs", "externalNGOs")]
wsc_complete <- na.omit(wsc)
n_subj <- nrow(wsc_complete)
k <- ncol(wsc_complete)
Y <- as.matrix(wsc_complete)
grand_mean <- mean(Y)
subject_means <- rowMeans(Y)
condition_means <- colMeans(Y)
SS_error <- sum((Y - subject_means - matrix(condition_means, nrow = n_subj, ncol = k, byrow = TRUE) + grand_mean)^2)
df_error <- (n_subj - 1) * (k - 1)
MS_error <- SS_error / df_error
c_weights <- c(-1, 0, 0, 1)
C <- sum(c_weights * condition_means)
SE_C <- sqrt(MS_error * sum(c_weights^2) / n_subj)
t_stat <- C / SE_C
d_est <- 2 * t_stat / sqrt(df_error)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', t_stat, df_error, nrow(data) * k))
cat(sprintf('COHENS_D %.4f\n', d_est))
