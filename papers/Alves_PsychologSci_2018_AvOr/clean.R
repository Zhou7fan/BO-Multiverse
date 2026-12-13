dat <- read.delim("Exp1.dat", check.names = FALSE, stringsAsFactors = FALSE)
cond_col <- grep("condition", names(dat), ignore.case = TRUE, value = TRUE)[1]
if (is.na(cond_col)) cond_col <- grep("cond", names(dat), ignore.case = TRUE, value = TRUE)[1]
pref_col <- grep("preference", names(dat), ignore.case = TRUE, value = TRUE)[1]
if (is.na(pref_col)) pref_col <- grep("pref", names(dat), ignore.case = TRUE, value = TRUE)[1]
dat <- dat[!is.na(dat[[cond_col]]) & !is.na(dat[[pref_col]]), ]
dat[[cond_col]] <- factor(dat[[cond_col]])
dat[[pref_col]] <- factor(dat[[pref_col]])
tab <- table(dat[[cond_col]], dat[[pref_col]])
chi <- chisq.test(tab, correct = FALSE)
n <- as.integer(sum(tab))
r <- tanh(sqrt(as.numeric(chi$statistic)) * sqrt(1 / (n - 3)))
d_est <- 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'chi2', chi$statistic, chi$parameter, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
