# Stage 4: estimate P(intense) for every ERA5-Land cell-day in APPLY_YEARS with the Stage 3
# model, then reduce to the mean probability per cell per year and over all days. Run from
# the project root. Skips if both outputs exist.
#
# Efficiency: the static predictors (biome, landcover, fuel) do not change over time, and
# the model is piecewise constant in fwi between its split thresholds. So P(intense) is
# tabulated once per static cell and fwi interval (about 180 intervals). Each day then
# only needs the interval its fwi falls in. No per-day predictions are stored.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(tidymodels)
library(bonsai)
library(lightgbm)
library(bundle)
library(stars)
reticulate::use_virtualenv(PYTHON_VENV, required = TRUE)

APPLY_OUTPUTS <- fs::path(
  APPLY_DIR,
  c(
    "mean_probability_annual_2001_2020.nc",
    "mean_probability_2001_2020.nc"
  )
)

# if (all(fs::file_exists(APPLY_OUTPUTS))) {
#   message(
#     "Stage 4 outputs already exist in ",
#     APPLY_DIR,
#     "; skipping. Delete them to rebuild."
#   )
# } else {
t0 <- Sys.time()
fs::dir_create(APPLY_DIR)

model_fit <- readRDS(fs::path(MODEL_DIR, "model_bundle.rds")) |> unbundle()
biome_lookup <- read_csv(
  fs::path(FUEL_DIR, "biome_lookup.csv"),
  show_col_types = FALSE
)
landcover_lookup <- read_csv(
  fs::path(FUEL_DIR, "landcover_lookup.csv"),
  show_col_types = FALSE
)

# Distinct fwi split thresholds; the model is constant in fwi between consecutive ones
engine <- extract_fit_engine(model_fit)
booster <- if (inherits(engine, "lgb.Booster")) engine else engine$fit
fwi_thr <- lgb.model.dt.tree(booster) |>
  filter(split_feature == "fwi") |>
  pull(threshold) |>
  as.numeric() |>
  unique() |>
  sort()
# One representative fwi per interval (-Inf, t1], (t1, t2], ..., (tm, Inf). Midpoints
# keep each representative strictly inside its interval, so float rounding of the
# thresholds cannot move it across a split.
fwi_reps <- c(
  fwi_thr[1] - 1,
  (head(fwi_thr, -1) + tail(fwi_thr, -1)) / 2,
  fwi_thr[length(fwi_thr)] + 1
)
K <- length(fwi_reps)

# FWI zarr: time index, zarr chunk shape (time, lat, lon); north-up grid as in Stage 2
ds <- reticulate::import("xarray")$open_zarr(FWI_ZARR, consolidated = FALSE)
fwi_var <- ds$fwi
time_dates <- as.Date(reticulate::py_to_r(
  ds$time$dt$strftime("%Y-%m-%d")$values
))
stopifnot(all(diff(time_dates) == 1))
chunk_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$data$chunksize)))
n_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$shape)))
n_lat <- n_shape[2]
n_lon <- n_shape[3]
ny_b <- chunk_shape[2]
nx_b <- chunk_shape[3]
py_slice <- reticulate::import_builtins()$slice

# 0-based zarr time indices of the apply years, split by zarr time chunk so each chunk is read once
t_idx <- which(year(time_dates) %in% APPLY_YEARS) - 1L
stopifnot(setequal(unique(year(time_dates[t_idx + 1L])), APPLY_YEARS))
t_groups <- t_idx |>
  split(t_idx %/% chunk_shape[1]) |>
  unname()

# Static predictors on the FWI grid (north-up, column 1 = 180W), as in Stage 2
static <- c("biome", "landcover", "fuel_fine", "fuel_coarse") |>
  set_names() |>
  map(\(name) {
    x <- read_stars(fs::path(FUEL_DIR, paste0(name, ".tif")))
    stopifnot(
      dim(x)[["x"]] == n_lon,
      dim(x)[["y"]] == n_lat,
      stars::st_dimensions(x)$y$delta < 0
    )
    x[[1]]
  })

# Cells with all four static predictors present, i.e. the cells the model was trained on
valid <- !is.na(static$biome) &
  !is.na(static$landcover) &
  !is.na(static$fuel_fine) &
  !is.na(static$fuel_coarse)
valid_cells <- which(valid, arr.ind = TRUE) |>
  as_tibble() |>
  rename(ci = row, cj = col) |>
  mutate(
    vid = row_number(),
    biome = static$biome[cbind(ci, cj)],
    landcover = static$landcover[cbind(ci, cj)],
    fuel_fine = static$fuel_fine[cbind(ci, cj)],
    fuel_coarse = static$fuel_coarse[cbind(ci, cj)],
    biome = factor(biome, levels = biome_lookup$biome),
    landcover = factor(landcover, levels = landcover_lookup$code),
    # Zarr chunk-sized spatial blocks, indexed from 0
    block_y = (cj - 1L) %/% ny_b,
    block_x = (ci - 1L) %/% nx_b
  )
block_cells <- valid_cells |>
  group_split(block_y, block_x)
message(str_glue(
  "Valid cells: {nrow(valid_cells)}; fwi intervals: {K}; blocks: {length(block_cells)}"
))

# Probability table: P(intense) for each valid cell at each fwi representative, in batches
batches <- split(
  seq_len(nrow(valid_cells)),
  ceiling(seq_len(nrow(valid_cells)) / APPLY_CELLS_PER_BATCH)
)

tab <- batches |>
  map(\(idx) {
    cells_b <- valid_cells[idx, ]
    new_data <- cells_b[rep(seq_len(nrow(cells_b)), each = K), ] |>
      mutate(fwi = rep(fwi_reps, times = nrow(cells_b))) |>
      select(all_of(PREDICTORS))
    p_intense <- predict(
      model_fit,
      new_data = new_data,
      type = "prob"
    )$.pred_intense
    # Rows are cells, columns are fwi intervals
    matrix(p_intense, ncol = K, byrow = TRUE)
  }) |>
  do.call(what = rbind)

# FWI for the valid cells of one block over the zarr time indices tt (days x cells)
read_fwi <- function(cells, tt) {
  y0 <- cells$block_y[1] * ny_b
  x0 <- cells$block_x[1] * nx_b
  y1 <- min(y0 + ny_b, n_lat)
  x1 <- min(x0 + nx_b, n_lon)
  block <- fwi_var$isel(
    time = py_slice(min(tt), max(tt) + 1L),
    latitude = py_slice(y0, y1),
    longitude = py_slice(x0, x1)
  )$values
  # Column of each cell in the R array of the block (latitude varies fastest)
  col_in_block <- (cells$cj - y0) + (cells$ci - x0 - 1L) * (y1 - y0)
  matrix(block, nrow = length(tt))[, col_in_block, drop = FALSE]
}

# P(intense) (NA where fwi is missing) for each day and cell, from the probability table
lookup_prob <- function(fwi_mat, cells, tab) {
  region <- matrix(
    findInterval(fwi_mat, fwi_thr, left.open = TRUE) + 1L,
    nrow = nrow(fwi_mat)
  )
  region[is.na(region)] <- 1L
  row_idx <- cells$vid[col(region)]
  out <- matrix(
    tab[cbind(as.vector(row_idx), as.vector(region))],
    nrow = nrow(region)
  )
  out[is.na(fwi_mat)] <- NA_real_
  out
}

# Check: table lookup equals direct predict() on real FWI values (random sample, western US
# block, which has FWI data; the first block is Arctic and has none)
set.seed(SEED)
chk_cells <- block_cells |>
  keep(\(cells) cells$block_y[1] == 4L & cells$block_x[1] == 5L) |>
  pluck(1)
chk_fwi <- read_fwi(chk_cells, t_groups[[1]])
chk_pick <- cbind(
  sample.int(nrow(chk_fwi), 5000, replace = TRUE),
  sample.int(ncol(chk_fwi), 5000, replace = TRUE)
)
chk_vals <- chk_fwi[chk_pick]
chk_keep <- !is.na(chk_vals)
stopifnot(sum(chk_keep) > 0)
chk_new <- chk_cells[chk_pick[chk_keep, 2], ] |>
  mutate(fwi = chk_vals[chk_keep]) |>
  select(all_of(PREDICTORS))
chk_direct <- predict(
  model_fit,
  new_data = chk_new,
  type = "prob"
)$.pred_intense
chk_table <- lookup_prob(chk_fwi, chk_cells, tab)[chk_pick][chk_keep]
chk_diff <- max(abs(chk_direct - chk_table))
message(str_glue(
  "Check: table and direct predict() agree on {sum(chk_keep)} cell-days; ",
  "max abs difference {signif(chk_diff, 3)}"
))
stopifnot(chk_diff < 1e-8)

# Per block: sums of P(intense) and valid day counts per apply year, via a years x days indicator matrix
block_results <- block_cells |>
  map(\(cells) {
    sums <- t_groups |>
      map(\(tt) {
        prob <- lookup_prob(read_fwi(cells, tt), cells, tab)
        year_day <- outer(APPLY_YEARS, year(time_dates[tt + 1L]), "==") * 1
        list(
          prob_sum = year_day %*% replace(prob, is.na(prob), 0),
          valid = year_day %*% (!is.na(prob))
        )
      }) |>
      reduce(\(a, b) {
        list(prob_sum = a$prob_sum + b$prob_sum, valid = a$valid + b$valid)
      })
    annual <- sums$prob_sum / sums$valid
    annual[sums$valid == 0] <- NA_real_
    list(
      cell = cells$ci + (cells$cj - 1L) * n_lon,
      annual = t(annual),
      overall_sum = colSums(sums$prob_sum),
      overall_valid = colSums(sums$valid)
    )
  })

# Assemble on the full grid (NA over cells without a prediction)
cell_all <- map(block_results, "cell") |> list_c()
annual <- matrix(NA_real_, nrow = n_lon * n_lat, ncol = length(APPLY_YEARS))
annual[cell_all, ] <- do.call(rbind, map(block_results, "annual"))

# Overall mean over all valid days in the apply years (day-weighted)
overall_sum <- map(block_results, "overall_sum") |> list_c()
overall_valid <- map(block_results, "overall_valid") |> list_c()
overall_cells <- overall_sum / overall_valid
overall_cells[overall_valid == 0] <- NA_real_
overall <- rep(NA_real_, n_lon * n_lat)
overall[cell_all] <- overall_cells
print(summary(overall))

xs <- round(-180 + (seq_len(n_lon) - 1) * FWI_GRID_RES, 4)
ys <- round(90 - (seq_len(n_lat) - 1) * FWI_GRID_RES, 4)
dim(annual) <- c(n_lon, n_lat, length(APPLY_YEARS))
dim(overall) <- c(n_lon, n_lat)
annual_st <- st_as_stars(
  list(mean_probability = annual),
  dimensions = st_dimensions(
    x = xs,
    y = ys,
    time = ymd(str_glue("{APPLY_YEARS}-01-01"))
  )
)
overall_st <- st_as_stars(
  list(mean_probability = overall),
  dimensions = st_dimensions(x = xs, y = ys)
)

fs::file_delete(APPLY_OUTPUTS[fs::file_exists(APPLY_OUTPUTS)])
write_mdim(annual_st, APPLY_OUTPUTS[1])
write_mdim(overall_st, APPLY_OUTPUTS[2])
message(str_glue(
  "Stage 4 runtime: {round(as.numeric(difftime(Sys.time(), t0, units = 'mins')), 1)} min"
))
# }
