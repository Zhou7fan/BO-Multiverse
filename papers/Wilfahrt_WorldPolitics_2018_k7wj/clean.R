suppressMessages(library(haven))

data <- read_dta("VillageData.dta")
data <- zap_formats(data)
data$CR_2002_num <- as.factor(data$CR_2002_num)

dd <- data[data$UrbanCommune_02 == 0 & data$Touba != 1, ]

fml <- as.formula(paste("New_Schools_T1 ~ Congruence_20km_T1 + Latitude*Longitude +",
                        "Village_Elevation + LnD_waterway + Mangrove +",
                        "LL_Rainforest_grassland + Sahel_Grassland_Bush +",
                        "LnPop2011 + Pop_Dens_3km + Perc_CR_Mouride_T1 +",
                        "D_School_02_sqrt + Student_Attendance_02_CR +",
                        "N_New_Schools_CR_T1 + PercVillages_Schools_CR02 +",
                        "Regional_Wealth"))
dd <- dd[complete.cases(dd[, all.vars(fml)]), ]

m <- glm(fml, data = dd, family = binomial(link = "logit"))
X <- model.matrix(m)
u <- resid(m, type = "response")
k <- ncol(X)
b <- coef(m)
n <- nrow(dd)
G <- length(unique(dd$CR_2002_num))
meat <- matrix(0, k, k)
for (g in unique(dd$CR_2002_num)) {
  idx <- which(dd$CR_2002_num == g)
  s <- crossprod(X[idx, , drop = FALSE], u[idx])
  meat <- meat + tcrossprod(s)
}
H <- crossprod(X, X * m$weights)
bread <- solve(H)
V <- (G / (G - 1)) * (bread %*% meat %*% bread)
se <- sqrt(diag(V))

z <- as.numeric(b["Congruence_20km_T1"] / se["Congruence_20km_T1"])

r <- tanh(abs(z) * sqrt(1 / (n - 3)))
d_est <- sign(z) * 2 * r / sqrt(1 - r^2)

cat(sprintf("Congruence_20km_T1: b=%.4f se=%.4f z=%.4f n=%d G=%d\n",
            b["Congruence_20km_T1"], se["Congruence_20km_T1"], z, n, G))
cat(sprintf('COHENS_D %.4f\n', d_est))
cat(sprintf('STAT_INFO z %.6f n=%d\n', z, n))
