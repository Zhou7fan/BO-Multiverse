suppressMessages({library(haven); library(AER)})

d <- read_dta("data/data_graph/basesynthetic_control.dta")
d <- subset(d, year >= 1985)

w <- data.frame(id = c(14L, 11L), w = c(0.773, 0.227))
years <- sort(unique(d$year))

synth_series <- function(var) {
  m <- sapply(w$id, function(i) d[[var]][d$id == i])
  as.numeric(m %*% w$w)
}
den_series <- function(var) as.numeric(d[[var]][d$id == 4])

df <- rbind(
  data.frame(year = years, y = den_series("stop"),   mtrf = den_series("mtrf"), treatment = 1),
  data.frame(year = years, y = synth_series("stop"), mtrf = synth_series("mtrf"), treatment = 0)
)
df$netoftax    <- 1 - df$mtrf
df$reform      <- as.numeric(df$year >= 1991)
df$treat_after <- df$treatment * df$reform

fit <- ivreg(y ~ netoftax + factor(year) + treatment |
                 factor(year) + treatment + treat_after, data = df)
b     <- coef(fit)
V     <- vcov(fit)
X     <- model.matrix(fit)
xbar  <- colMeans(X)
ybar  <- mean(df$y)
j     <- which(names(b) == "netoftax")

elast   <- b[j] * xbar[j] / ybar
g       <- xbar[j] / ybar * (seq_along(b) == j) - (b[j] * xbar[j] / ybar^2) * xbar
se_elast <- sqrt(as.numeric(t(g) %*% V %*% g))

z <- elast / se_elast
n <- nrow(df)

r  <- tanh(z * sqrt(1 / (n - 3)))
dd <- 2 * r / sqrt(1 - r^2)

cat(sprintf('COHENS_D %.4f\n', dd))
cat(sprintf('STAT_INFO z %.6f df=0.0 n=%d\n', z, n))
