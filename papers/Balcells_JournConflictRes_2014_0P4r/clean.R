library(haven)
tr <- read_dta("TRdataset_JCR2014_replication_final.dta")
tr <- as.data.frame(tr)
tr$technologyrebellion <- factor(tr$technologyrebellion,
                                 levels = c(1, 2, 3),
                                 labels = c("Conventional", "Irregular", "SNC"))
tr$technologyrebellion <- relevel(tr$technologyrebellion, ref = "SNC")
covs <- c("poscoldwar91", "roughterrain", "lpop", "gdpcapita_fl", "oil_fl",
          "ethfrac_fl", "deml_fl")
vars <- c("durationmonths", "technologyrebellion", covs)
dat <- tr[complete.cases(tr[, vars]), ]
fit <- lm(as.formula(paste("durationmonths ~ technologyrebellion +",
                           paste(covs, collapse = " + "))), data = dat)
co <- summary(fit)$coefficients
tval <- co["technologyrebellionIrregular", "t value"]
n_used <- nrow(dat)
n_conv <- 906
r <- tanh(abs(tval) * sqrt(1 / (n_conv - 3)))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, n_used - ncol(model.matrix(fit)), n_used))
cat(sprintf('COHENS_D %.4f\n', d_est))
