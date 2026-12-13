library(haven)
experiment <- read_dta("Data_Blora_Final.dta")
numify <- function(x) {
  if (is.factor(x)) {
    xc <- as.character(x)
    xn <- suppressWarnings(as.numeric(xc))
    if (all(is.na(xn))) {
      xl <- tolower(xc)
      out <- rep(NA_real_, length(xc))
      out[grepl("tax", xl)] <- 1
      out[grepl("wind", xl)] <- 0
      return(out)
    }
    return(xn)
  }
  suppressWarnings(as.numeric(x))
}
recode_missing <- function(x) {
  x <- numify(x)
  x[x %in% c(-9, -8, -7, 90, 99, 999, 9999)] <- NA
  x
}
get_tax <- function(x) {
  if (is.factor(x)) {
    xc <- tolower(as.character(x))
    out <- suppressWarnings(as.numeric(xc))
    out[grepl("tax", xc)] <- 1
    out[grepl("wind", xc)] <- 0
    return(out)
  }
  if (inherits(x, "haven_labelled")) {
    labs <- attr(x, "labels")
    vals <- suppressWarnings(as.numeric(x))
    if (!is.null(labs)) {
      ln <- names(labs)
      if (!is.null(ln) && any(grepl("tax", ln, ignore.case = TRUE))) {
        tax_val <- unname(labs[grepl("tax", ln, ignore.case = TRUE)][1])
        wind_val <- unname(labs[grepl("wind", ln, ignore.case = TRUE)][1])
        out <- rep(NA_real_, length(vals))
        out[vals == tax_val] <- 1
        out[vals == wind_val] <- 0
        if (all(is.na(out[!is.na(vals)]))) out <- vals
        return(out)
      }
    }
    return(vals)
  }
  suppressWarnings(as.numeric(x))
}
tax <- get_tax(experiment$taxgrp)
tax[!is.na(tax) & tax %in% c(-9, -8, -7, 90, 99, 999, 9999)] <- NA
ut <- sort(unique(na.omit(tax)))
if (length(ut) == 2 && all(ut %in% c(1, 2)) && !all(ut %in% c(0, 1))) {
  tax <- tax - 1
}
candidates <- grep("q147", names(experiment), value = TRUE, ignore.case = TRUE)
pref <- candidates[grep("REC2", candidates, ignore.case = TRUE)]
if (length(pref) == 0) pref <- candidates
if (length(pref) == 0) stop("No q147 variable found")
v <- pref[1]
y <- recode_missing(experiment[[v]])
ok <- complete.cases(y, tax) & tax %in% c(0, 1)
y2 <- y[ok]
g <- tax[ok]
y_tax <- y2[g == 1]
y_wind <- y2[g == 0]
tt <- t.test(y_tax, y_wind, var.equal = TRUE)
tval <- as.numeric(tt$statistic)
if (tval < 0) {
  tt <- t.test(y_wind, y_tax, var.equal = TRUE)
  tval <- as.numeric(tt$statistic)
  y1 <- y_wind
  y0 <- y_tax
} else {
  y1 <- y_tax
  y0 <- y_wind
}
n1 <- length(y1)
n0 <- length(y0)
sp <- sqrt(((n1 - 1) * var(y1) + (n0 - 1) * var(y0)) / (n1 + n0 - 2))
d_est <- (mean(y1) - mean(y0)) / sp
cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, as.numeric(tt$parameter), as.integer(n1 + n0)))
cat(sprintf('COHENS_D %.4f\n', d_est))
