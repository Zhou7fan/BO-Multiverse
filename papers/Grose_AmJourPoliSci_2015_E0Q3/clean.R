d <- read.delim("study1replication071414final.tab", stringsAsFactors = FALSE)
sub <- d[d$respond_agree == 1 & d$respond_disagree == 1, ]
tb <- table(sub$comppro_pro, sub$comppro_anti)
b <- tb[1, 2]
c2 <- tb[2, 1]
chi2 <- (b - c2)^2 / (b + c2)
n <- as.integer(sum(tb))
r <- tanh(sqrt(chi2) * sqrt(1 / (n - 3)))
d_est <- 2 * r / sqrt(1 - r^2)
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'chi2', chi2, 1, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
