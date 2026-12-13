df <- haven::read_dta("final_data.dta")
df <- as.data.frame(df)
df$complaints_2008 <- as.numeric(df$complaints_2008)
df$first_A <- as.numeric(df$first_A)

dat <- df[complete.cases(df$complaints_2008, df$first_A), c("complaints_2008", "first_A")]

tt <- t.test(complaints_2008 ~ first_A, data = dat, var.equal = TRUE)

t_val <- unname(tt$statistic)
df_val <- unname(tt$parameter)
n <- nrow(dat)

r <- sqrt(t_val^2 / (t_val^2 + df_val))
d_est <- sign(t_val) * 2 * r / sqrt(1 - r^2)

cat(sprintf("RESULT stat=t value=%.6f df=%.1f n=%d\n", t_val, df_val, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
