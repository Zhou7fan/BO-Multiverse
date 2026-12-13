suppressPackageStartupMessages(library(lavaan))
e <- new.env()
load("model1_r.EST_BS.RData", envir = e)
obj <- e[[ls(e)[1]]]
pe <- lavaan::parameterEstimates(obj, se = TRUE, zstat = TRUE)
i <- which(pe$label == "A2P6C1")[1]
zval <- pe$z[i]
dat <- NULL
if (file.exists("Hou 2017 CD.sav") && requireNamespace("haven", quietly = TRUE)) {
  dat <- tryCatch(haven::read_sav("Hou 2017 CD.sav"), error = function(e) NULL)
}
if (!is.null(dat)) {
  n <- nrow(dat)
} else {
  n <- lavaan::lavInspect(obj, "nobs")[[1]]
}
r <- tanh(abs(zval) * sqrt(1 / (n - 3)))
d_est <- 2 * r / sqrt(1 - r^2) * sign(zval)
cat(sprintf('RESULT stat=%s value=%.6f n=%d\n', 'z', zval, n))
cat(sprintf('COHENS_D %.4f\n', d_est))
