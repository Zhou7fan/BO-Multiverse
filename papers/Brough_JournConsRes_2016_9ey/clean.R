data_file <- "Study 2 Data September 2015.csv"
if (!file.exists(data_file)) data_file <- "Study 2 Data September 2015 (original dataset).csv"
if (!file.exists(data_file)) data_file <- "Study 2 Data_transformed.csv"
ds <- read.csv(data_file, check.names = FALSE, stringsAsFactors = FALSE)

prefixes <- c("M_NG", "F_NG", "M_G", "F_G")
suffixes <- c("19", "20", "23", "24", "25", "26", "27", "28", "32", "33", "34")

group_mat <- sapply(prefixes, function(p) {
  cols <- paste0(p, "_", suffixes)
  rowSums(!is.na(ds[, cols, drop = FALSE])) > 0
})
group <- apply(group_mat, 1, function(x) {
  if (any(x)) prefixes[which(x)[1]] else NA_character_
})
ds <- ds[!is.na(group), ]
group <- group[!is.na(group)]

get_item <- function(suffix) {
  cols <- paste0(prefixes, "_", suffix)
  m <- as.matrix(ds[, cols, drop = FALSE])
  out <- rowSums(m, na.rm = TRUE)
  out[rowSums(!is.na(m)) == 0] <- NA_real_
  out
}

ds$feminine_index <- rowMeans(cbind(get_item("25"), get_item("26"), get_item("33")), na.rm = TRUE)
ds$cond_gender <- factor(ifelse(substr(group, 1, 1) == "M", "male", "female"))
ds$cond_behavior <- factor(ifelse(grepl("_G$", group), "green", "nongreen"))

fit <- aov(feminine_index ~ cond_gender * cond_behavior, data = ds)
tab <- summary(fit)[[1]]
Fval <- tab["cond_behavior", "F value"]
df2 <- tab["Residuals", "Df"]
n <- nobs(fit)

tval <- sqrt(Fval)
signv <- sign(mean(ds$feminine_index[ds$cond_behavior == "green"], na.rm = TRUE) -
                mean(ds$feminine_index[ds$cond_behavior == "nongreen"], na.rm = TRUE))
r <- sqrt(tval^2 / (tval^2 + df2))
dval <- signv * 2 * r / sqrt(1 - r^2)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 'F', Fval, df2, n))
cat(sprintf('COHENS_D %.4f\n', dval))
cat(sprintf('STAT_INFO F %.6f df=%.1f n=%d\n', Fval, df2, n))
