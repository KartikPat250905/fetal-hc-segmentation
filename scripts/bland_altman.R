# Statistical validation of predicted HC vs sonographer ground-truth HC.
#
# This is the step that makes this a *clinical* validation, not just an ML
# eval: Dice/IoU tell you about pixel overlap, but a clinician wants to know
# whether the measurement itself agrees with the reference standard, and
# whether the error is consistent across the range of head sizes (Bland-Altman)
# rather than just "how correlated" (which correlation alone can hide bias).
#
# Uses only base R graphics (no ggplot2/tidyverse) so it runs with zero
# package installs on any R setup.
#
# Usage:
#   Rscript scripts/bland_altman.R
#
# Reads:  data/processed/predicted_vs_true_hc.csv  (written by src/evaluate.py)
# Writes: figures/bland_altman.png
#         figures/regression_scatter.png
#         reports/hc_validation_stats.txt

# Resolve the script's own location so paths work no matter what directory
# Rscript was invoked from.
get_script_path <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(file_arg) > 0) return(normalizePath(file_arg))
  # Fallback (e.g. running inside RStudio via source())
  if (!is.null(sys.frames()[[1]]$ofile)) return(normalizePath(sys.frames()[[1]]$ofile))
  stop("Could not determine script location — run with `Rscript scripts/bland_altman.R`.")
}

script_dir <- dirname(get_script_path())
project_root <- normalizePath(file.path(script_dir, ".."))

csv_path <- file.path(project_root, "data", "processed", "predicted_vs_true_hc.csv")
if (!file.exists(csv_path)) {
  stop(sprintf(
    "Couldn't find %s.\nRun `python src/evaluate.py` first to generate it.",
    csv_path
  ))
}

raw_df <- read.csv(csv_path)
df <- raw_df[!is.na(raw_df$predicted_hc_mm), ]

n_total <- nrow(raw_df)
n_valid <- nrow(df)
if (n_valid < n_total) {
  cat(sprintf(
    "Note: %d/%d images excluded (model predicted an empty mask, no HC to measure)\n",
    n_total - n_valid, n_total
  ))
}

if (n_valid < 3) {
  stop("Not enough valid predictions to run statistics (need >= 3). Train the model more.")
}

fig_dir <- file.path(project_root, "figures")
dir.create(fig_dir, showWarnings = FALSE)
reports_dir <- file.path(project_root, "reports")
dir.create(reports_dir, showWarnings = FALSE)

# ---- Bland-Altman ----
# mean of the two measurements (x-axis) vs their difference (y-axis).
# Limits of agreement = mean_diff +/- 1.96 * sd(diff), the standard clinical
# convention (assumes differences are approximately normally distributed).
df$mean_hc <- (df$predicted_hc_mm + df$true_hc_mm) / 2
df$diff_hc <- df$predicted_hc_mm - df$true_hc_mm

mean_diff <- mean(df$diff_hc)
sd_diff <- sd(df$diff_hc)
upper_loa <- mean_diff + 1.96 * sd_diff
lower_loa <- mean_diff - 1.96 * sd_diff

png(file.path(fig_dir, "bland_altman.png"), width = 900, height = 650, res = 130)
plot(
  df$mean_hc, df$diff_hc,
  pch = 19, col = rgb(0.23, 0.51, 0.96, 0.7),
  main = "Bland-Altman: Predicted vs Ground-Truth HC",
  xlab = "Mean of predicted and true HC (mm)",
  ylab = "Predicted - True HC (mm)"
)
abline(h = mean_diff, col = "black", lwd = 2)
abline(h = upper_loa, col = "red", lwd = 2, lty = 2)
abline(h = lower_loa, col = "red", lwd = 2, lty = 2)
legend(
  "bottomright",
  legend = c(
    sprintf("mean bias = %.2f mm", mean_diff),
    sprintf("+1.96 SD = %.2f mm", upper_loa),
    sprintf("-1.96 SD = %.2f mm", lower_loa)
  ),
  col = c("black", "red", "red"), lty = c(1, 2, 2), lwd = 2, bty = "n", cex = 0.8,
  bg = "white"
)
dev.off()

# ---- Regression / correlation scatter ----
fit <- lm(predicted_hc_mm ~ true_hc_mm, data = df)
r2 <- summary(fit)$r.squared
pearson_r <- cor(df$true_hc_mm, df$predicted_hc_mm)

png(file.path(fig_dir, "regression_scatter.png"), width = 900, height = 650, res = 130)
plot(
  df$true_hc_mm, df$predicted_hc_mm,
  pch = 19, col = rgb(0.23, 0.51, 0.96, 0.7),
  main = sprintf("Predicted vs True HC (R\u00b2 = %.3f, Pearson r = %.3f)", r2, pearson_r),
  xlab = "True HC (mm)", ylab = "Predicted HC (mm)"
)
abline(a = 0, b = 1, col = "gray40", lwd = 2, lty = 2)          # perfect agreement line
abline(fit, col = "#ef4444", lwd = 2)                            # fitted regression
legend(
  "topleft",
  legend = c("y = x (perfect agreement)", "fitted regression"),
  col = c("gray40", "#ef4444"), lty = c(2, 1), lwd = 2, bty = "n", cex = 0.8
)
dev.off()

# ---- Summary stats to a text file (for pulling into the written report) ----
mae <- mean(abs(df$diff_hc))
rmse <- sqrt(mean(df$diff_hc^2))
mape <- mean(abs(df$diff_hc) / df$true_hc_mm) * 100

stats_lines <- c(
  sprintf("HC validation statistics (n = %d valid predictions out of %d test images)", n_valid, n_total),
  "",
  sprintf("Mean absolute error (MAE):        %.2f mm", mae),
  sprintf("Root mean squared error (RMSE):   %.2f mm", rmse),
  sprintf("Mean absolute percentage error:   %.2f%%", mape),
  "",
  sprintf("Bland-Altman mean difference (bias): %.2f mm", mean_diff),
  sprintf("Bland-Altman SD of differences:      %.2f mm", sd_diff),
  sprintf("95%% limits of agreement:             [%.2f, %.2f] mm", lower_loa, upper_loa),
  "",
  sprintf("Pearson correlation (r):  %.4f", pearson_r),
  sprintf("R-squared:                %.4f", r2),
  sprintf("Regression: predicted_hc = %.4f * true_hc + %.4f", coef(fit)[2], coef(fit)[1])
)

writeLines(stats_lines, file.path(reports_dir, "hc_validation_stats.txt"))

cat(paste(stats_lines, collapse = "\n"), "\n")
cat(sprintf("\nSaved plots to %s\n", fig_dir))
cat(sprintf("Saved stats to %s\n", file.path(reports_dir, "hc_validation_stats.txt")))
