suppressPackageStartupMessages({
  library(readxl)
  library(dplyr)
  library(tidyr)
  library(lme4)
})
xdata <- readxl::read_excel("data.xlsx")
getv <- function(df, pattern) {
  nm <- names(df)
  i <- grep(pattern, nm, ignore.case = TRUE)[1]
  if (is.na(i)) return(rep(NA_real_, nrow(df)))
  df[[i]]
}
tr <- getv(xdata, "Treatment")
keep <- !is.na(tr) & tr > 2
trust <- xdata[keep, , drop = FALSE]
sent0 <- getv(trust, "Sent_Class")
trust <- trust[!is.na(sent0), , drop = FALSE]
response_v <- getv(trust, "Participated")
treatment_v <- getv(trust, "Treatment")
female_v <- getv(trust, "Female")
tutorial_v <- getv(trust, "Tutorial")
commerce_v <- getv(trust, "Commerce")
sent_num <- getv(trust, "Sent_Class")
dat <- data.frame(
  response = factor(response_v),
  treatment_factor = factor(treatment_v),
  Sex = factor(ifelse(female_v == 1, "female", "male")),
  commerce = factor(ifelse(!is.na(commerce_v) & commerce_v == 1, "commerce", "other")),
  tutorial = factor(tutorial_v),
  sent_num = as.numeric(sent_num)
)
zscore <- function(x) {
  x <- as.numeric(x)
  (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
}
dat$z_sent <- zscore(dat$sent_num)
m <- glmer(response ~ z_sent + treatment_factor + Sex + commerce + (1 | tutorial),
           data = dat, family = binomial,
           control = glmerControl(optimizer = "bobyqa"))
co <- summary(m)$coefficients
zval <- co["z_sent", "z value"]
n <- nrow(dat)
r <- tanh(abs(zval) * sqrt(1 / (n - 3)))
d_est <- sign(zval) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', zval, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
