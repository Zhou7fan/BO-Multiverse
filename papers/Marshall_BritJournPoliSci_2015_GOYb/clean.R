suppressPackageStartupMessages(library(haven))

d <- haven::read_dta("Turnout.dta")
d <- as.data.frame(d)

d <- d[!is.na(d$turnout) & d$year >= 1970 & d$year <= 2007, , drop = FALSE]
d <- d[order(d$country, d$year), , drop = FALSE]
d$ldv <- ave(d$turnout, d$country, FUN = function(x) c(NA, x[-length(x)]))

controls <- c("ldv", "logreg", "vap3069", "timesince", "nopres", "cvfranklin",
              "mixed", "pr", "disrel", "enps", "closeness")

dsub <- d[complete.cases(d[, c("turnout", "logfdistock", controls, "country", "year")]), , drop = FALSE]

f <- as.formula(paste("turnout ~ logfdistock +",
                      paste(controls, collapse = " + "),
                      "+ factor(country)"))
m <- lm(f, data = dsub)

b <- coef(m)["logfdistock"]
se <- sqrt(diag(vcov(m)))["logfdistock"]
z_val <- b / se
n_val <- nrow(dsub)

r_val <- tanh(abs(z_val) * sqrt(1 / (n_val - 3))) * sign(z_val)
d_est <- 2 * r_val / sqrt(1 - r_val^2)

cat(sprintf('RESULT stat=z value=%.6f df=%.1f n=%d\n', z_val, 0, n_val))
cat(sprintf('COHENS_D %.4f\n', d_est))
