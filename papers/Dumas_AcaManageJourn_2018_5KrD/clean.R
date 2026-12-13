library(haven)

data <- read_sav("Dumas Perry-Smith AMJ 2018 vars.sav")
data <- as.data.frame(data)

data <- data[!is.na(data$employ) & as.numeric(data$employ) %in% 1:3, ]

data$gender_recode <- as.factor(as.numeric(data$gender_recode))
data$position <- as.factor(as.numeric(data$position))
data$singchild1 <- as.numeric(data$singchild1)

model <- lm(engwkabs ~ gender_recode + age + position + singchild1, data = data)

sm <- summary(model)
coefs <- sm$coefficients
idx <- grep("^singchild1", rownames(coefs))[1]
tval <- coefs[idx, "t value"]
df <- model$df.residual
n <- nobs(model)

r_val <- sqrt(tval^2 / (tval^2 + df)) * sign(tval)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', tval, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
