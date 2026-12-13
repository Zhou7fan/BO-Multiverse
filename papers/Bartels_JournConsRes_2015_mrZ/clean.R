suppressPackageStartupMessages({
  library(readr)
})

data <- read_csv("DVD_data.csv", show_col_types = FALSE)

data$oppcost <- factor(data$oppcost, labels = c("no reminder", "reminder"))
data$buyDVD <- ifelse(data$notBuy == 1, 1,
                      ifelse(data$notBuy == 2, 0, NA_real_))

model1 <- glm(buyDVD ~ oppcost * ZFINAL,
              family = binomial(link = "logit"),
              data = data)

coefs <- summary(model1)$coefficients
int_name <- grep("oppcost.*:.*ZFINAL|ZFINAL.*:.*oppcost",
                 rownames(coefs), value = TRUE)[1]
z_value <- abs(unname(coefs[int_name, "z value"]))

n <- nobs(model1)
d_est <- 2 * (z_value / sqrt(n)) / sqrt(1 - (z_value^2 / n))

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'z', z_value, 0, n))

cat(sprintf('COHENS_D %.4f\n', d_est))
