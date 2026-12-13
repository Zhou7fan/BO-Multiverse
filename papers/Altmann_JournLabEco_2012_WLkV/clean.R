suppressPackageStartupMessages(library(haven))

data <- read_dta("Data_complete_JOLE_110527.dta")
data$treat <- as.numeric(data$treat)

data_filt <- subset(data, treat %in% c(1, 2) & !is.na(effort_t1))
data_filt$treat <- factor(data_filt$treat, levels = c(1, 2))

wt <- wilcox.test(effort_t1 ~ treat, data = data_filt, exact = FALSE, correct = FALSE)

W <- as.numeric(wt$statistic)
lev <- levels(data_filt$treat)
n1 <- sum(data_filt$treat == lev[1] & !is.na(data_filt$effort_t1))
n2 <- sum(data_filt$treat == lev[2] & !is.na(data_filt$effort_t1))
n <- n1 + n2

r <- rank(data_filt$effort_t1, ties.method = "average")
tab <- table(r)
tie_sum <- sum(tab^3 - tab)

sigma <- sqrt((n1 * n2 / 12) * ((n + 1) - tie_sum / (n * (n - 1))))
z <- (W - n1 * n2 / 2) / sigma

rz <- tanh(abs(z) * sqrt(1 / (n - 3)))
d_est <- sign(z) * 2 * rz / sqrt(1 - rz^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
