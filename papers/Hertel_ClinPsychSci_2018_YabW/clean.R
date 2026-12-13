suppressPackageStartupMessages({
  library(haven)
  library(car)
})

options(contrasts = c("contr.sum", "contr.poly"))

df <- read_sav("Ashley_labels.sav")
df[] <- lapply(df, function(x) { attributes(x) <- NULL; x })

df$Group <- factor(df$Group, levels = c(1, 2), labels = c("Nonruminator", "Ruminator"))
df$CB <- factor(df$CB)

df$supp_effect <- df$FAbaseC - df$FAsuppC

model <- aov(supp_effect ~ Group * CB, data = df)
a <- car::Anova(model, type = 3)

Fval <- a["Group", "F value"]
df2 <- a["Residuals", "Df"]
n <- nrow(df)

d_est <- 2 * sqrt(Fval / df2)

cat(sprintf('RESULT stat=F value=%.6f df=%.1f n=%d\n', Fval, df2, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO F %.6f df=%.1f n=%d\n', Fval, df2, n))
