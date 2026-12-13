suppressPackageStartupMessages(library(readr))

data_path <- "Data_Exp1.csv"
if (!file.exists(data_path)) {
  data_path <- file.path("Data", "Data_Exp1.csv")
}

Data <- read_csv(data_path, show_col_types = FALSE)

ActiveData <- Data[Data$frame == 0, ]
ActiveData$mood <- as.numeric(ActiveData$mood)
ActiveData$decision <- as.numeric(ActiveData$decision)

positive_decisions <- ActiveData$decision[ActiveData$mood == 0]
negative_decisions <- ActiveData$decision[ActiveData$mood == 1]

t_res <- t.test(positive_decisions, negative_decisions, var.equal = TRUE)

t_val <- unname(t_res$statistic)
df_val <- unname(t_res$parameter)
n_val <- nrow(ActiveData)
d_est <- 2 * t_val / sqrt(df_val)

cat(sprintf('RESULT stat=%s value=%.6f df=%.1f n=%d\n', 't', t_val, df_val, n_val))

cat(sprintf('COHENS_D %.4f\n', d_est))
