library(readr)
library(dplyr)

dt <- as.data.frame(read_csv("Benin2012survey.csv"))

dt1 <- dt %>%
  filter(!is.na(BoniVote),
         passage %in% c("Control", "Femme", "FonFemme"),
         FonGroup == 1)

dt1$passage <- factor(dt1$passage, levels = c("Control", "Femme", "FonFemme"))
contrasts(dt1$passage) <- contr.helmert(3)

m <- lm(BoniVote ~ passage, data = dt1)

t_val <- summary(m)$coefficients["passage2", "t value"]
df <- summary(m)$df[2]
n <- length(residuals(m))

r_val <- sqrt(t_val^2 / (t_val^2 + df)) * sign(t_val)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=t value=%.6f df=%.1f n=%d\n', t_val, df, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
