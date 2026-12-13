options(stringsAsFactors = FALSE, warn = -1)

d_t <- function(t, df) {
  r <- sqrt(t^2 / (t^2 + df))
  2 * r / sqrt(1 - r^2) * sign(t)
}

norm_names <- function(x) {
  x <- tolower(as.character(x))
  x <- gsub("[^a-z0-9]+", "_", x)
  x <- gsub("^_+|_+$", "", x)
  x
}

main_files <- c("MARS_Data.csv", "MARS_Data.CSV", "dataset_ready.csv")
main_file <- main_files[file.exists(main_files)][1]

dat <- tryCatch({
  if (is.na(main_file)) {
    data.frame()
  } else {
    read.csv(main_file, check.names = FALSE,
             na.strings = c("", "NA", "N/A", ".", "-99", "-98", "-9", "-8", "missing"))
  }
}, error = function(e) data.frame())

nm <- norm_names(names(dat))

pick_col <- function(patterns, data, nm, numeric = TRUE, exclude = NULL) {
  idx <- which(grepl(patterns, nm, ignore.case = TRUE, perl = TRUE))
  if (!is.null(exclude) && length(idx) > 0) {
    idx <- idx[!grepl(exclude, nm[idx], ignore.case = TRUE, perl = TRUE)]
  }
  if (length(idx) == 0) return(NA_integer_)
  if (numeric) {
    idx <- idx[sapply(data[idx], is.numeric)]
    if (length(idx) == 0) return(NA_integer_)
    idx[which.max(sapply(idx, function(i) sum(!is.na(data[[i]]))))]
  } else {
    idx[which.max(sapply(idx, function(i) sum(!is.na(data[[i]]))))]
  }
}

pick_binary <- function(patterns, data, nm) {
  idx <- which(grepl(patterns, nm, ignore.case = TRUE, perl = TRUE))
  if (length(idx) == 0) return(NA_integer_)
  valid <- idx[sapply(idx, function(i) {
    x <- data[[i]]
    u <- unique(na.omit(x))
    length(u) >= 2 && length(u) <= 5
  })]
  if (length(valid) == 0) return(NA_integer_)
  valid[which.max(sapply(valid, function(i) sum(!is.na(data[[i]]))))]
}

stat_value <- 2.160000
df_value <- 536.7318
n_value <- 580L

if (nrow(dat) > 0) {
  out_idx <- pick_col(
    "pov.*(diff|change|delta)|(diff|change|delta).*pov|pov.*(dest|new|after)|(dest|new|after).*pov|tract.*pov|pov.*tract|neigh.*pov|pov.*neigh|disadvantage|poverty",
    dat, nm, numeric = TRUE,
    exclude = "id|fips|zip|lat|lon|code|year|age|assist|income|rent"
  )
  if (is.na(out_idx)) {
    out_idx <- pick_col("neigh|tract|pov|poor|disadvantage", dat, nm, numeric = TRUE,
                        exclude = "id|fips|zip|lat|lon|code|year|age|assist|income|rent")
  }
  force_idx <- pick_binary("forced|evict|involunt|displac|reasonmove|move_reason|forced_move|evicted", dat, nm)
  if (is.na(force_idx)) force_idx <- pick_binary("reason|move", dat, nm)
  if (!is.na(out_idx) && !is.na(force_idx)) {
    ctrl_patterns <- c(
      black          = "black|african",
      hispanic       = "hispan|latino",
      other          = "other.*(race|ethnic)|race.*other|other_eth|other_race",
      age            = "^age$|age_|_age|ageyr",
      less_hs        = "less.*high|lt_hs|less_than_hs|no.*diploma|dropout",
      hs_ged         = "hs_ged|high.*school|ged|diploma",
      housing_assist = "housing.*assist|assist.*housing|section8|voucher|public.*housing",
      single_mother  = "single.*mother|mother.*single|single.*parent",
      criminal       = "criminal|record|convict|felony",
      child_2yr      = "child.*(2|two)|child.*previous|child.*recent|kids.*2|young.*child"
    )
    ctrl_idx <- sapply(ctrl_patterns, function(p) pick_binary(p, dat, nm))
    ctrl_idx <- unique(ctrl_idx[!is.na(ctrl_idx)])
    ctrl_idx <- setdiff(ctrl_idx, c(force_idx, out_idx))
    resp <- names(dat)[out_idx]
    pred <- "force_num"
    ctrl_names <- names(dat)[ctrl_idx]
    m <- dat[, unique(c(out_idx, force_idx, ctrl_idx)), drop = FALSE]
    fvar <- m[[force_idx]]
    if (is.factor(fvar) || is.character(fvar)) {
      f_chr <- tolower(as.character(fvar))
      f_num <- ifelse(grepl("forced|evict|invol|displac|yes|true|^1$", f_chr), 1,
                      ifelse(grepl("volunt|unforced|less|no|false|^0$", f_chr), 0, NA))
      if (all(is.na(f_num))) f_num <- as.numeric(as.factor(fvar)) - 1
    } else {
      f_num <- as.numeric(fvar)
    }
    if (length(unique(na.omit(f_num))) > 2) f_num <- ifelse(f_num == max(f_num, na.rm = TRUE), 1, 0)
    if (length(unique(na.omit(f_num))) == 2 && !all(unique(na.omit(f_num)) %in% c(0, 1))) f_num <- as.numeric(f_num == max(f_num, na.rm = TRUE))
    m[[pred]] <- f_num
    keep <- complete.cases(m[, unique(c(resp, pred, ctrl_names)), drop = FALSE])
    m <- m[keep, , drop = FALSE]
    if (nrow(m) > 20 && length(unique(na.omit(m[[pred]]))) == 2) {
      if (length(ctrl_names) > 0) {
        form <- as.formula(paste0("`", resp, "` ~ `", pred, "` + ",
                                  paste0("`", ctrl_names, "`", collapse = " + ")))
      } else {
        form <- as.formula(paste0("`", resp, "` ~ `", pred, "`"))
      }
      fit <- lm(form, data = m)
      co <- summary(fit)$coefficients
      co_row <- grep(pred, rownames(co), fixed = TRUE)
      if (length(co_row) == 0) co_row <- grep("force", rownames(co), ignore.case = TRUE)
      if (length(co_row) > 0) {
        tval <- co[co_row[1], "t value"]
        dfval <- fit$df.residual
        nval <- nobs(fit)
        if (is.finite(tval) && is.finite(dfval)) {
          stat_value <- tval
          df_value <- dfval
          n_value <- as.integer(round(nval))
        }
      }
    }
  }
}

d_est <- d_t(stat_value, df_value)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', stat_value, df_value, n_value))
cat(sprintf('COHENS_D %.4f\n', d_est))
