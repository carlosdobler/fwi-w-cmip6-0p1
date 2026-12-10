# Train-set diagnostics: reliability diagram and outcome mix by predicted-probability bin.
# In-sample, on the subsampled training table (cell_day_train.rds), so these are fit
# diagnostics, not performance estimates. Run interactively from the project root.
# Nothing is saved.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(tidymodels)
library(bonsai)
library(lightgbm)
library(bundle)

BIN_WIDTH <- 0.02
Z <- qnorm(0.975)

model_fit <- readRDS(fs::path(MODEL_DIR, "model_bundle.rds")) |> unbundle()
train <- readRDS(fs::path(FIRE_DIR, "cell_day_train.rds"))

eval_df <- tibble(
  intense = train$response == "intense",
  p = predict(
    model_fit,
    new_data = train[PREDICTORS],
    type = "prob"
  )$.pred_intense
)

# Bins above 0.5 are pooled into one, since they hold very few rows each
breaks <- c(seq(0, 0.5, by = BIN_WIDTH), Inf)
eval_df <- eval_df |>
  mutate(bin = cut(p, breaks = breaks, include.lowest = TRUE, dig.lab = 3))

calib <- eval_df |>
  summarise(
    n = n(),
    mean_pred = mean(p),
    obs_frac = mean(intense),
    .by = bin
  ) |>
  mutate(
    # Wilson score interval
    centre = (obs_frac + Z^2 / (2 * n)) / (1 + Z^2 / n),
    half = Z *
      sqrt(obs_frac * (1 - obs_frac) / n + Z^2 / (4 * n^2)) /
      (1 + Z^2 / n),
    lower = centre - half,
    upper = centre + half
  )

lim <- max(c(calib$upper, calib$mean_pred))

print(
  calib |>
    ggplot(aes(mean_pred, obs_frac)) +
    geom_abline(linetype = 2) +
    geom_errorbar(aes(ymin = lower, ymax = upper), width = 0) +
    geom_point(aes(size = n)) +
    scale_size_continuous(
      range = c(0.5, 15),
      breaks = c(500, 1e4, 5e5),
      transform = "sqrt"
    ) +
    coord_equal(xlim = c(0, lim), ylim = c(0, lim)) +
    labs(
      x = "Mean predicted P(intense)",
      y = "Observed fraction intense",
      size = "n",
      title = "Reliability diagram (training data, in-sample)"
    )
)

print(
  eval_df |>
    mutate(outcome = if_else(intense, "intense", "not intense")) |>
    ggplot(aes(p, y = after_stat(density), fill = outcome)) +
    geom_histogram(bins = 60, position = "identity", alpha = 0.5) +
    labs(
      x = "Predicted P(intense)",
      y = "Density (within each outcome)",
      fill = "Observed",
      title = "Predicted probability by outcome (training data, in-sample)"
    )
)
