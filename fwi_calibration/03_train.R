# Stage 3: train the LightGBM model of P(intense | fire). Run from the project root.
# Fits on cell_day_train.rds and saves the bundled workflow to MODEL_DIR. If the bundle
# exists, training is skipped, but the checks below still run on the loaded model.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(tidymodels)
library(bonsai)
library(lightgbm)
library(bundle)

fs::dir_create(MODEL_DIR)
BUNDLE_FILE <- fs::path(MODEL_DIR, "model_bundle.rds")

train <- readRDS(fs::path(FIRE_DIR, "cell_day_train.rds"))
biome_lookup <- read_csv(
  fs::path(FUEL_DIR, "biome_lookup.csv"),
  show_col_types = FALSE
)
landcover_lookup <- read_csv(
  fs::path(FUEL_DIR, "landcover_lookup.csv"),
  show_col_types = FALSE
)

# Biome and landcover become factors with every lookup code as a level, so the codes
# LightGBM sees are the same in training and prediction, including unseen levels.
stopifnot(
  !anyNA(train[PREDICTORS]),
  all(train$biome %in% biome_lookup$biome),
  all(train$landcover %in% landcover_lookup$code)
)
train <- train |>
  mutate(
    biome = factor(biome, levels = biome_lookup$biome),
    landcover = factor(landcover, levels = landcover_lookup$code)
  )

# The binary objective models the second factor level (not_intense), so the sign is
# flipped to give the intended effect on P(intense). Checked against the booster below.
monotone_booster <- as.integer(unname(-MONOTONE_SIGN[PREDICTORS]))

# No dummy coding or scaling: bonsai keeps factors and passes them to LightGBM as categorical
rec <- recipe(
  response ~ fwi + fuel_fine + fuel_coarse + biome + landcover,
  data = train
)

spec <- boost_tree(
  mode = "classification",
  trees = LGBM_TREES,
  learn_rate = LGBM_LEARN_RATE,
  min_n = LGBM_MIN_DATA_IN_LEAF,
  tree_depth = LGBM_MAX_DEPTH
) |>
  set_engine(
    "lightgbm",
    objective = "binary",
    cat_smooth = LGBM_CAT_SMOOTH,
    min_data_per_group = LGBM_MIN_DATA_PER_GROUP,
    monotone_constraints = monotone_booster,
    monotone_constraints_method = LGBM_MONOTONE_METHOD,
    seed = SEED
  )

wf <- workflow() |>
  add_recipe(rec) |>
  add_model(spec)

# if (fs::file_exists(BUNDLE_FILE)) {
#   message("Model bundle already exists in ", MODEL_DIR, "; skipping training.")
#   model_fit <- readRDS(BUNDLE_FILE) |> unbundle()
# } else {
set.seed(SEED)
t0 <- Sys.time()
model_fit <- fit(wf, data = train)
message(str_glue(
  "Training time: {round(as.numeric(difftime(Sys.time(), t0, units = 'mins')), 2)} min"
))
saveRDS(bundle(model_fit), BUNDLE_FILE)
# }

# Check: LightGBM feature order and monotone constraints as the booster sees them
engine <- extract_fit_engine(model_fit)
booster <- if (inherits(engine, "lgb.Booster")) engine else engine$fit
booster_dump <- jsonlite::fromJSON(lgb.dump(booster))
stopifnot(
  identical(booster_dump$feature_names, PREDICTORS),
  identical(as.integer(booster_dump$monotone_constraints), monotone_booster)
)

# Check: biome and landcover splits are categorical ("=="), and fwi splits are numeric ("<=")
tree_dt <- lgb.model.dt.tree(booster) |>
  filter(!is.na(split_feature))
tree_dt |>
  summarise(n_splits = n(), .by = c(split_feature, decision_type)) |>
  arrange(split_feature, decision_type)
stopifnot(
  all(
    tree_dt$decision_type[tree_dt$split_feature %in% c("biome", "landcover")] ==
      "=="
  ),
  all(
    tree_dt$decision_type[
      tree_dt$split_feature %in% c("fwi", "fuel_fine", "fuel_coarse")
    ] ==
      "<="
  ),
  any(tree_dt$split_feature == "biome"),
  any(tree_dt$split_feature == "landcover")
)

# Check (a): P(intense) is non-decreasing in fwi for random training combinations
set.seed(SEED)
fwi_grid <- seq(min(train$fwi), max(train$fwi), length.out = 200)
combos <- train |>
  distinct(biome, landcover, fuel_fine, fuel_coarse) |>
  slice_sample(n = MONOTONE_CHECK_N) |>
  mutate(combo = row_number())
mono_grid <- combos |>
  cross_join(tibble(fwi = fwi_grid)) |>
  arrange(combo, fwi)
mono_grid$p_intense <- predict(
  model_fit,
  mono_grid,
  type = "prob"
)$.pred_intense
mono_check <- mono_grid |>
  summarise(min_step = min(diff(p_intense)), .by = combo)
stopifnot(
  nrow(mono_check) == MONOTONE_CHECK_N,
  all(mono_check$min_step >= -1e-12)
)

# Check (b): biome and landcover are categorical in the booster (see tree check above)
stopifnot(
  is.factor(train$biome),
  is.factor(train$landcover),
  identical(levels(train$biome), as.character(biome_lookup$biome)),
  identical(levels(train$landcover), as.character(landcover_lookup$code))
)

mono_check |>
  summarise(
    combos = n(),
    worst_step = min(min_step)
  )
