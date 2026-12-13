d <- read.delim("Wright_Diehl_2014_JCR_1816-2001.tab", stringsAsFactors = FALSE)

m <- glm(cow5yrwi ~ mixed + terrXmixed + territor + jtdem + caprat + terrcount + rival,
         data = d, family = binomial)

z <- summary(m)$coefficients["terrXmixed", "z value"]
n <- length(residuals(m))

r_val <- tanh(abs(z) * sqrt(1 / (n - 3))) * sign(z)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z, 0, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
