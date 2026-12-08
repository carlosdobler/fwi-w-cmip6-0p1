# Paths and parameters for the FWI calibration pipeline.
# Scripts assume the working directory is fwi_calibration/.

SEED <- 7319L

# Large and intermediate outputs go to scratch. Override with FWI_SCRATCH_DIR if needed.
SCRATCH_DIR <- "/mnt/pd-drought-monitor-3/fwi_calibration"
FUEL_DIR <- fs::path(SCRATCH_DIR, "fuel")

PYTHON_VENV <- fs::path(here::here(), ".venv")
FWI_ZARR <- "gs://clim_data_reg_useast1/era5_land/daily_aggregates/fwi_vars.zarr"

# Stage 1: fuel
FUEL_BASE_URL <- "https://store.pangaea.de/Publications/Pettinari_2015/"
FUEL_TABLE_FILE <- "Global_fuelbeds_parameters_v1.2.xlsx"
FUEL_SHEET <- "Fuelbeds_metric"
FUEL_TILE_IDS <- 1:8
FUEL_LOAD_COLS <- c(
  G = "G_Load (Mg/ha)",
  W1h = "W_1hLoad (Mg/ha)",
  W10h = "W_10h Load (Mg/ha)",
  W100h = "W_100h Load (Mg/ha)",
  W1000h = "W_1000h Load (Mg/ha)"
)
COLLAPSE_MOSAIC <- TRUE # controls the land cover merges (30-39 -> 30, 43, 113, 123, 133)
STRIP_PIXELS <- 2e8 # max pixels per read strip; peak memory is roughly 30 bytes per pixel
CROP_LC_RANGE <- c(10L, 29L) # LandCover codes excluded as crops

# Stage 2: fire
FIRE_DIR <- fs::path(SCRATCH_DIR, "fire")
FIRE_GS_DIR <- "gs://clim_data_reg_useast1/misc_data/mcd14_points"
FIRE_YEARS <- 2000:2020
FIRE_DAYNIGHT <- "D" # DAYNIGHT filter
FIRE_MIN_CONFIDENCE <- 80L # confidence filter (>=)
FIRE_TYPE <- 0L # type filter (presumed vegetation fire)
FWI_GRID_RES <- 0.1 # degrees; spacing of the FWI grid
INTENSE_QUANTILE <- 0.9 # intense = frp_max > this quantile of the full cell-day table
SUBSAMPLE_CAP <- 100000L # biome x landcover groups above this are cut to exactly this many rows
TAIL_QUANTILE <- 0.9 # tail = fwi >= the group's own quantile of fwi
TAIL_SHARE <- 0.5 # max share of the cap kept from the tail; 0 gives plain uniform sampling
MIN_LANDCOVER_ROWS <- 500L # landcover levels below this are flagged

# Stage 3: model
MODEL_DIR <- fs::path(SCRATCH_DIR, "model")
PREDICTORS <- c("fwi", "fuel_fine", "fuel_coarse", "biome", "landcover") # model input order
FINE_FUEL_MONOTONE <- FALSE # TRUE sets fuel_fine +1; FALSE leaves it unconstrained
# Intended effect on P(intense), in PREDICTORS order. The booster models P(not_intense),
# so 03_train.R negates this before passing it to LightGBM.
MONOTONE_SIGN <- c(
  fwi = 1,
  fuel_fine = if (FINE_FUEL_MONOTONE) 1 else 0,
  fuel_coarse = 0,
  biome = 0,
  landcover = 0
)
LGBM_LEARN_RATE <- 0.05
LGBM_TREES <- 500L # fixed; no early stopping
LGBM_MAX_DEPTH <- 4L # caps leaves at 2^4 = 16; approximates num_leaves = 15
LGBM_MIN_DATA_IN_LEAF <- 1000L
LGBM_CAT_SMOOTH <- 50
LGBM_MIN_DATA_PER_GROUP <- 500L
LGBM_MONOTONE_METHOD <- "advanced"
MONOTONE_CHECK_N <- 50L # random training combinations checked for monotonicity in fwi

# Stage 4: apply the model to ERA5-Land FWI
APPLY_DIR <- fs::path(SCRATCH_DIR, "apply")
APPLY_YEARS <- 2001:2020
APPLY_CELLS_PER_BATCH <- 20000L # valid cells per predict() call when tabulating the model
