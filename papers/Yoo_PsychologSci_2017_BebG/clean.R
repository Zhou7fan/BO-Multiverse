dat <- read.csv("dataset.csv", stringsAsFactors = FALSE, na.strings = c("", "NA"))
dat <- subset(dat, chol_med == "No")

pos_items <- c("cheerful", "good_spir", "extr_happy", "calm_peace", "satisf",
               "full_life", "enthus", "attent", "proud", "active")
neg_items <- c("sad", "nervous", "restless", "hopeless", "effort", "worthless",
               "afraid", "jittery", "irritable", "ashamed", "upset")

dat$pos_affect <- rowMeans(dat[, pos_items], na.rm = TRUE)
dat$neg_affect <- rowMeans(dat[, neg_items], na.rm = TRUE)

dat$hdl_chol_log <- log(dat$hdl_chol)
dat$pos_affect_log <- log(dat$pos_affect)
dat$neg_affect_log <- log(dat$neg_affect)

dat$country <- factor(dat$country, levels = c("American", "Japanese"))
dat$gender <- factor(dat$gender)
dat$heart_dis <- factor(dat$heart_dis)
dat$hypertens <- factor(dat$hypertens)
dat$stroke <- factor(dat$stroke)
dat$diabetes <- factor(dat$diabetes)
dat$educ <- as.numeric(dat$educ)

mod <- lm(hdl_chol_log ~ age + gender + educ + country * pos_affect_log +
            neg_affect_log + heart_dis + hypertens + stroke + diabetes,
          data = dat)

co <- summary(mod)$coefficients
tval <- co["pos_affect_log", "t value"]
df <- mod$df.residual
n_report <- nrow(dat)

r <- sqrt(tval^2 / (tval^2 + df))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df, as.integer(n_report)))
cat(sprintf('COHENS_D %.4f\n', d_est))
