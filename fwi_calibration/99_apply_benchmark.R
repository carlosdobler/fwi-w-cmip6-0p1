# Benchmark: per-day predict.stars() loop vs the class-lookup approach from 04_apply.R,
# on 2001-2020 and one zarr chunk (120 x 120 cells over the western US). Both return
# a stars object of P(intense) per cell and day. The zarr is opened once and the window is
# read in one call. Reading is not timed. Run from the project root.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(tidymodels)
library(bonsai)
library(lightgbm)
library(bundle)
library(stars)
library(tictoc)
reticulate::use_virtualenv(PYTHON_VENV, required = TRUE)

model_fit <- readRDS(fs::path(MODEL_DIR, "model_bundle.rds")) |> unbundle()
biome_lookup <- read_csv(
  fs::path(FUEL_DIR, "biome_lookup.csv"),
  show_col_types = FALSE
)
landcover_lookup <- read_csv(
  fs::path(FUEL_DIR, "landcover_lookup.csv"),
  show_col_types = FALSE
)

# Thresholds and interval representatives, as in 04_apply.R
engine <- extract_fit_engine(model_fit)
booster <- if (inherits(engine, "lgb.Booster")) engine else engine$fit
fwi_thr <- lgb.model.dt.tree(booster) |>
  filter(split_feature == "fwi") |>
  pull(threshold) |>
  as.numeric() |>
  unique() |>
  sort()
fwi_reps <- c(
  fwi_thr[1] - 1,
  (head(fwi_thr, -1) + tail(fwi_thr, -1)) / 2,
  fwi_thr[length(fwi_thr)] + 1
)
K <- length(fwi_reps)

# Open the zarr once; the time axis and chunk shape come from the same handle
ds <- reticulate::import("xarray")$open_zarr(FWI_ZARR, consolidated = FALSE)
fwi_var <- ds$fwi
time_dates <- as.Date(reticulate::py_to_r(
  ds$time$dt$strftime("%Y-%m-%d")$values
))
chunk_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$data$chunksize)))
n_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$shape)))

# Benchmark chunk (0-based spatial chunk indices): lat 42 to 30 N, lon 120 to 108 W
CHUNK_LAT <- 4L
CHUNK_LON <- 5L
TEST_YEARS <- 2001:2020

# Window = exactly one zarr spatial chunk, as 1-based grid indices
win_rows <- (CHUNK_LAT * chunk_shape[2] + 1L):((CHUNK_LAT + 1L) *
  chunk_shape[2])
win_cols <- (CHUNK_LON * chunk_shape[3] + 1L):((CHUNK_LON + 1L) *
  chunk_shape[3])
stopifnot(
  max(win_rows) <= n_shape[2],
  max(win_cols) <= n_shape[3]
)
n_x <- length(win_cols)
n_y <- length(win_rows)

# 0-based time indices of the test years, which are contiguous
t_test <- which(year(time_dates) %in% TEST_YEARS) - 1L
stopifnot(all(diff(t_test) == 1))
dates <- time_dates[t_test + 1L]
n_days <- length(dates)

# Single read of the window for the test years; returned as [lon, lat, day]
py_slice <- reticulate::import_builtins()$slice
tic()
fwi_block <- fwi_var$isel(
  time = py_slice(min(t_test), max(t_test) + 1L),
  latitude = py_slice(min(win_rows) - 1L, max(win_rows)),
  longitude = py_slice(min(win_cols) - 1L, max(win_cols))
)$values
toc()
fwi_arr <- aperm(fwi_block, c(3, 2, 1))
stopifnot(
  dim(fwi_arr)[1] == n_x,
  dim(fwi_arr)[2] == n_y,
  dim(fwi_arr)[3] == n_days
)

# Static layers over the window (NA where crop-masked or without fuel), from the Stage 1 tifs
static_win <- c("biome", "landcover", "fuel_fine", "fuel_coarse") |>
  set_names() |>
  map(\(name) {
    read_stars(fs::path(FUEL_DIR, paste0(name, ".tif")))[[1]][
      win_cols,
      win_rows
    ]
  })
valid_w <- !is.na(static_win$biome) &
  !is.na(static_win$landcover) &
  !is.na(static_win$fuel_fine) &
  !is.na(static_win$fuel_coarse)

out_dims <- st_dimensions(
  x = round(-180 + (win_cols - 1) * FWI_GRID_RES, 4),
  y = round(90 - (win_rows - 1) * FWI_GRID_RES, 4),
  time = dates
)

# Experiment A: one stars object per day, predicted with predict.stars()
# NA static cells are filled with a valid level and masked back to NA afterwards
fill_static <- list(
  biome = matrix(
    factor(
      replace(static_win$biome, is.na(static_win$biome), biome_lookup$biome[1]),
      levels = biome_lookup$biome
    ),
    n_x
  ),
  landcover = matrix(
    factor(
      replace(
        static_win$landcover,
        is.na(static_win$landcover),
        landcover_lookup$code[1]
      ),
      levels = landcover_lookup$code
    ),
    n_x
  ),
  fuel_fine = replace(static_win$fuel_fine, is.na(static_win$fuel_fine), 0),
  fuel_coarse = replace(
    static_win$fuel_coarse,
    is.na(static_win$fuel_coarse),
    0
  )
)

tic("A: predict.stars loop")
preds_a <- map(seq_len(n_days), \(d) {
  day_stars <- st_as_stars(c(fill_static, list(fwi = fwi_arr[,, d])))
  p_int <- predict(day_stars, model_fit, type = "prob")[[".pred_intense"]]
  p_int[!valid_w | is.na(fwi_arr[,, d])] <- NA_real_
  p_int
})
p_arr_a <- array(unlist(preds_a), dim = c(n_x, n_y, n_days))
p_stars_a <- st_as_stars(list(p_intense = p_arr_a), dimensions = out_dims)
toc_a <- toc()

# Experiment B: P(intense) at each fwi interval for every valid cell, then a lookup per day
tic("B: lookup table")
valid_lin <- which(valid_w)
n_cells <- length(valid_lin)
cells_w <- tibble(
  biome = factor(static_win$biome[valid_lin], levels = biome_lookup$biome),
  landcover = factor(
    static_win$landcover[valid_lin],
    levels = landcover_lookup$code
  ),
  fuel_fine = static_win$fuel_fine[valid_lin],
  fuel_coarse = static_win$fuel_coarse[valid_lin]
)
tab_w <- cells_w[rep(seq_len(n_cells), each = K), ] |>
  mutate(fwi = rep(fwi_reps, times = n_cells)) |>
  select(all_of(PREDICTORS)) |>
  predict(object = model_fit, new_data = _, type = "prob")
tab_w <- matrix(tab_w$.pred_intense, ncol = K, byrow = TRUE)

preds_b <- map(seq_len(n_days), \(d) {
  fwi_v <- fwi_arr[,, d][valid_lin]
  region <- findInterval(fwi_v, fwi_thr, left.open = TRUE) + 1L
  region[is.na(region)] <- 1L
  p_v <- tab_w[cbind(seq_len(n_cells), region)]
  p_v[is.na(fwi_v)] <- NA_real_
  out <- matrix(NA_real_, n_x, n_y)
  out[valid_lin] <- p_v
  out
})
p_arr_b <- array(unlist(preds_b), dim = c(n_x, n_y, n_days))
p_stars_b <- st_as_stars(list(p_intense = p_arr_b), dimensions = out_dims)
toc_b <- toc()

# Agreement between the two experiments
message(str_glue(
  "NA pattern identical: {identical(is.na(p_arr_a), is.na(p_arr_b))}; ",
  "max abs difference: {signif(max(abs(p_arr_a - p_arr_b), na.rm = TRUE), 3)}"
))

tibble(
  experiment = c("A: predict.stars loop", "B: lookup table"),
  seconds = c(toc_a$toc - toc_a$tic, toc_b$toc - toc_b$tic)
)
