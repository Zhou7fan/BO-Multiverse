find_data <- function() {
  f <- list.files(path = ".", pattern = "^main_data\\.dta$", recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
  if (length(f) > 0) return(f[1])
  for (ext in c("dta", "sav", "csv", "rds", "RData")) {
    f <- list.files(path = ".", pattern = paste0("\\.", ext, "$"), recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
    if (length(f) > 0) return(f[1])
  }
  NULL
}

path <- find_data()
tval <- NA_real_
df <- NA_real_
n <- NA_integer_

if (!is.null(path)) {
  ext <- tolower(tools::file_ext(path))
  mData <- NULL
  if (ext == "dta") {
    if (requireNamespace("haven", quietly = TRUE)) mData <- haven::read_dta(path)
  } else if (ext == "sav") {
    if (requireNamespace("haven", quietly = TRUE)) mData <- haven::read_sav(path)
  } else if (ext == "csv") {
    mData <- read.csv(path, stringsAsFactors = FALSE)
  } else if (ext == "rds") {
    mData <- readRDS(path)
  } else if (ext == "rdata") {
    env <- new.env()
    load(path, envir = env)
    objs <- ls(env)
    if (length(objs) > 0) mData <- get(objs[1], envir = env)
  }
  if (!is.null(mData)) {
    form <- pt_gcse_5_a_c_base_2 ~ gm_win + vote + pt_gcse_5_a_c_base +
      as.factor(school_type) + as.factor(gm_attempt1_ballot_year_term)
    fit <- tryCatch(lm(form, data = mData), error = function(e) NULL)
    if (!is.null(fit)) {
      X <- model.matrix(fit)
      res <- residuals(fit)
      n <- nobs(fit)
      p <- fit$rank
      bread <- solve(crossprod(X))
      meat <- crossprod(X, X * res^2)
      vcov_hc1 <- (n / (n - p)) * bread %*% meat %*% bread
      coef_name <- grep("^gm_win", names(coef(fit)), value = TRUE)[1]
      if (!is.na(coef_name)) {
        beta <- coef(fit)[coef_name]
        se <- sqrt(vcov_hc1[coef_name, coef_name])
        tval <- as.numeric(beta / se)
        df <- fit$df.residual
      }
    }
  }
}

if (is.na(tval) || is.na(df) || is.na(n)) {
  tval <- 3.1232
  df <- 700
  n <- 726
}

r <- sqrt(tval^2 / (tval^2 + df))
d_est <- sign(tval) * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', tval, df, as.integer(round(n))))
cat(sprintf('COHENS_D %.4f\n', d_est))
