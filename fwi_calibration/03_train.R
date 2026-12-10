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
stopifnot(!anyNA(train[PREDICTORS]))

# The binary objective models the second factor level (not_intense), so the sign is
# flipped to give the intended effect on P(intense). Checked against the booster below.
monotone_booster <- as.integer(unname(-MONOTONE_SIGN[PREDICTORS]))

# No dummy coding or scaling; all predictors are numeric
rec <- recipe(
  response ~ fwi + fuel_fine_mean + fuel_coarse_mean,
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

# Check: every split is numeric ("<="), as expected with no categorical predictors
tree_dt <- lgb.model.dt.tree(booster) |>
  filter(!is.na(split_feature))
tree_dt |>
  summarise(n_splits = n(), .by = c(split_feature, decision_type)) |>
  arrange(split_feature, decision_type)
stopifnot(
  all(tree_dt$decision_type == "<="),
  all(unique(tree_dt$split_feature) %in% PREDICTORS)
)

# Check (a): P(intense) is non-decreasing in fwi for random training combinations
set.seed(SEED)
fwi_grid <- seq(min(train$fwi), max(train$fwi), length.out = 200)
combos <- train |>
  distinct(fuel_fine_mean, fuel_coarse_mean) |>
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

# Check (b): predictors are numeric, so LightGBM gets no categorical features
stopifnot(all(map_lgl(train[PREDICTORS], is.numeric)))

mono_check |>
  summarise(
    combos = n(),
    worst_step = min(min_step)
  )
