suppressPackageStartupMessages(library(haven))

dat <- read_sav("Study1.sav")

cond_raw <- dat$condition
if (inherits(cond_raw, "haven_labelled")) {
  cond_chr <- as.character(haven::as_factor(cond_raw))
} else {
  cond_chr <- as.character(cond_raw)
}
cond_chr <- trimws(cond_chr)
cond_l <- tolower(cond_chr)
cond2 <- ifelse(cond_l %in% c("1", "camera", "observed"), "Camera",
         ifelse(cond_l %in% c("2", "no camera", "unobserved"), "No camera", cond_chr))

dat_clean <- data.frame(
  p_food_size = as.numeric(dat$Q27.0),
  condition = factor(cond2, levels = c("Camera", "No camera")),
  stringsAsFactors = FALSE
)

d <- dat_clean[!is.na(dat_clean$p_food_size) & !is.na(dat_clean$condition), , drop = FALSE]

tt <- t.test(p_food_size ~ condition, data = d, var.equal = TRUE)

n <- nrow(d)
stat <- unname(tt$statistic)
df <- unname(tt$parameter)

n1 <- sum(d$condition == "Camera")
n2 <- sum(d$condition == "No camera")
d_est <- stat * sqrt(1 / n1 + 1 / n2)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', stat, df, n))

cat(sprintf('COHENS_D %.4f\n', d_est))
