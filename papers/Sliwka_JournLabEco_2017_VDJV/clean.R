suppressMessages(library(haven))

d <- read_dta("Data_Wage_Increases_JOLE.dta")

d1 <- d[!is.na(d$mainexp) & d$mainexp == 1, ]

out_sum <- aggregate(output ~ subject, data = d1, FUN = sum, na.rm = TRUE)
other   <- aggregate(cbind(tr1, tr2, tr3, ability) ~ subject,
                     data = d1, FUN = mean, na.rm = TRUE)
subj <- merge(out_sum, other, by = "subject")
subj$lnOutput <- log(subj$output + 1)

m <- lm(lnOutput ~ tr1 + tr2 + tr3 + ability, data = subj)
n <- nrow(subj)
k <- length(coef(m))
df <- n - k
X <- model.matrix(m)
u <- resid(m)
bread <- solve(crossprod(X))
V <- bread %*% (t(X) %*% (X * u^2)) %*% bread * (n / df)
se <- sqrt(diag(V))

b <- coef(m)["tr3"]
tval <- b / se["tr3"]

r <- sqrt(tval^2 / (tval^2 + df))
dval <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('COHENS_D %.4f\n', dval))
cat(sprintf('STAT_INFO %s %.6f df=%.1f n=%d\n', 't', tval, df, n))
