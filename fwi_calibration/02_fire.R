# Stage 2: fire table. Run from fwi_calibration/. Reads the MODIS MCD14ML points one
# year at a time, aggregates them to 0.1 deg cell-days, drops cells without fuel data,
# attaches FWI, then sets the intense threshold and the per-biome training sample.
# Skips if all outputs exist.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(stars)
reticulate::use_virtualenv(PYTHON_VENV, required = TRUE)

FIRE_OUTPUTS <- fs::path(
  FIRE_DIR,
  c("cell_day_full.rds", "cell_day_train.rds", "fire_summary.rds")
)

if (all(fs::file_exists(FIRE_OUTPUTS))) {
  message(
    "Stage 2 outputs already exist in ",
    FIRE_DIR,
    "; skipping. Delete them to rebuild."
  )
} else {
  fs::dir_create(fs::path(FIRE_DIR, c("raw", "by_year")))

  # Per year: download the zip, unzip the country CSVs, filter, and aggregate to cell-days.
  # Each year is cached, so a rerun only redoes missing years.
  by_year <- map(FIRE_YEARS, \(year) {
    cache <- fs::path(FIRE_DIR, "by_year", str_glue("year_{year}.rds"))
    if (fs::file_exists(cache)) {
      return(readRDS(cache))
    }

    zip <- fs::path(FIRE_DIR, "raw", str_glue("modis_{year}_all_countries.zip"))
    if (!fs::file_exists(zip)) {
      status <- system2(
        "gcloud",
        c(
          "-q",
          "storage",
          "cp",
          str_glue("{FIRE_GS_DIR}/{fs::path_file(zip)}"),
          zip
        )
      )
      stopifnot(status == 0, fs::file_exists(zip))
    }
    # The zip holds one CSV per country under modis/<year>/
    csv_dir <- fs::path(FIRE_DIR, "modis", as.character(year))
    if (!fs::dir_exists(csv_dir)) {
      unzip(zip, exdir = FIRE_DIR)
    }

    # Only the columns needed; the source files use lower-case names
    detections <- fs::dir_ls(csv_dir, glob = "*.csv") |>
      map(\(f) {
        read_csv(
          f,
          col_types = cols(
            latitude = col_double(),
            longitude = col_double(),
            acq_date = col_date(),
            acq_time = col_character(),
            confidence = col_integer(),
            frp = col_double(),
            daynight = col_character(),
            type = col_integer(),
            .default = col_skip()
          ),
          show_col_types = FALSE
        )
      }) |>
      list_rbind()
    stopifnot(
      between(min(detections$longitude), -180, 180),
      between(max(detections$longitude), -180, 180),
      between(min(detections$latitude), -90, 90),
      between(max(detections$latitude), -90, 90)
    )

    det_day <- filter(detections, daynight == FIRE_DAYNIGHT)
    det_conf <- filter(det_day, confidence >= FIRE_MIN_CONFIDENCE)
    det_type <- filter(det_conf, type == FIRE_TYPE)
    det_frp <- filter(det_type, !is.na(frp), frp > 0)
    log <- tibble(
      year = year,
      step = c("read", "daynight", "confidence", "type", "frp"),
      rows = c(
        nrow(detections),
        nrow(det_day),
        nrow(det_conf),
        nrow(det_type),
        nrow(det_frp)
      )
    )

    # Nearest FWI cell centre (1-based indices) and local solar date.
    # Local date = date of (UTC hour + longitude / 15 h), i.e. floor of that over 24 h.
    cells <- det_frp |>
      mutate(
        ci = as.integer(round((longitude + 180) / FWI_GRID_RES) + 1),
        cj = as.integer(round((90 - latitude) / FWI_GRID_RES) + 1),
        utc_hour = as.integer(str_sub(acq_time, 1, 2)) +
          as.integer(str_sub(acq_time, 3, 4)) / 60,
        date = acq_date + floor((utc_hour + longitude / 15) / 24)
      ) |>
      summarise(
        frp_max = max(frp),
        n_detections = n(),
        .by = c(ci, cj, date)
      )

    message(str_glue(
      "{year}: {nrow(det_frp)} detections, {nrow(cells)} cell-days"
    ))
    result <- list(cell_day = cells, log = log)
    saveRDS(result, cache)
    result
  })

  fire_log <- map(by_year, "log") |>
    list_rbind() |>
    summarise(rows = sum(rows), .by = step)

  # A local date can fall in the next year's file, so merge the years by cell-day
  cell_day <- map(by_year, "cell_day") |>
    list_rbind() |>
    summarise(
      frp_max = max(frp_max),
      n_detections = sum(n_detections),
      .by = c(ci, cj, date)
    )

  fire_log <- add_row(
    fire_log,
    step = "cell-days after merging years",
    rows = nrow(cell_day)
  )

  # Fuel layers on the FWI grid from Stage 1 (north-up, column 1 = 180W, as in the zarr)
  fuel_layers <-
    c(
      "biome",
      "landcover",
      "fuel_fine",
      "fuel_coarse",
      "fuel_fine_mean",
      "fuel_coarse_mean"
    ) |>
    set_names() |>
    map(\(name) {
      x <- read_stars(fs::path(FUEL_DIR, paste0(name, ".tif")))
      stopifnot(
        dim(x)[["x"]] == 3601,
        dim(x)[["y"]] == 1801,
        stars::st_dimensions(x)$y$delta < 0
      )
      x[[1]]
    })

  cell_day <- cell_day |>
    mutate(
      biome = fuel_layers$biome[cbind(ci, cj)],
      landcover = fuel_layers$landcover[cbind(ci, cj)],
      fuel_fine = fuel_layers$fuel_fine[cbind(ci, cj)],
      fuel_coarse = fuel_layers$fuel_coarse[cbind(ci, cj)],
      fuel_fine_mean = fuel_layers$fuel_fine_mean[cbind(ci, cj)],
      fuel_coarse_mean = fuel_layers$fuel_coarse_mean[cbind(ci, cj)]
    ) |>
    # Drop crop-masked cells and cells with no fuel data
    filter(
      !is.na(biome),
      !is.na(landcover),
      !is.na(fuel_fine),
      !is.na(fuel_coarse)
    )

  fire_log <- add_row(
    fire_log,
    step = "after dropping cells with NA biome/landcover/fuel",
    rows = nrow(cell_day)
  )

  # FWI time index (0-based) of each cell-day; the zarr time axis is contiguous daily
  ds <- reticulate::import("xarray")$open_zarr(FWI_ZARR, consolidated = FALSE)
  fwi_var <- ds$fwi
  time_dates <- as.Date(reticulate::py_to_r(
    ds$time$dt$strftime("%Y-%m-%d")$values
  ))
  stopifnot(all(diff(time_dates) == 1))
  cell_day <- cell_day |>
    # identify the idx of time_dates that matches each date
    mutate(ti = as.integer(match(date, time_dates) - 1L)) |>
    filter(!is.na(ti))
  fire_log <- add_row(
    fire_log,
    step = "after dropping local dates outside the FWI record",
    rows = nrow(cell_day)
  )

  # Read FWI one zarr chunk at a time (time x lat x lon), so each chunk is read once
  # per group of cell-days instead of once per month.
  chunk_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$data$chunksize)))
  n_shape <- as.integer(unlist(reticulate::py_to_r(fwi_var$shape)))
  py_slice <- reticulate::import_builtins()$slice
  cell_day <- cell_day |>
    mutate(
      t_block = ti %/% chunk_shape[1],
      y_block = (cj - 1L) %/% chunk_shape[2],
      x_block = (ci - 1L) %/% chunk_shape[3]
    ) |>
    group_split(t_block, y_block, x_block) |>
    map(\(g) {
      t0 <- as.integer(g$t_block[1] * chunk_shape[1])
      y0 <- as.integer(g$y_block[1] * chunk_shape[2])
      x0 <- as.integer(g$x_block[1] * chunk_shape[3])
      t1 <- min(t0 + chunk_shape[1], n_shape[1])
      y1 <- min(y0 + chunk_shape[2], n_shape[2])
      x1 <- min(x0 + chunk_shape[3], n_shape[3])
      block <- fwi_var$isel(
        time = py_slice(t0, t1),
        latitude = py_slice(y0, y1),
        longitude = py_slice(x0, x1)
      )$values
      # Local 1-based indices within the block
      g |>
        mutate(fwi = block[cbind(ti - t0 + 1L, cj - y0, ci - x0)])
    }) |>
    list_rbind() |>
    select(-t_block, -y_block, -x_block) |>
    filter(!is.na(fwi))

  fire_log <- add_row(
    fire_log,
    step = "after dropping NaN FWI",
    rows = nrow(cell_day)
  )

  biome_lookup <- read_csv(
    fs::path(FUEL_DIR, "biome_lookup.csv"),
    show_col_types = FALSE
  )
  landcover_lookup <- read_csv(
    fs::path(FUEL_DIR, "landcover_lookup.csv"),
    show_col_types = FALSE
  )

  # Cell-day table with cell-centre coordinates, ordered so the sample is reproducible
  full <- cell_day |>
    transmute(
      lon = round(-180 + (ci - 1) * FWI_GRID_RES, 4),
      lat = round(90 - (cj - 1) * FWI_GRID_RES, 4),
      date,
      frp_max,
      n_detections,
      biome,
      landcover,
      fuel_fine,
      fuel_coarse,
      fuel_fine_mean,
      fuel_coarse_mean,
      fwi
    ) |>
    arrange(date, lat, lon)

  # Intense = frp_max above the 90th percentile of the full table (before subsampling)
  q90 <- quantile(full$frp_max, INTENSE_QUANTILE, names = FALSE)
  full <- full |>
    mutate(
      response = factor(
        if_else(frp_max > q90, "intense", "not_intense"),
        levels = c("intense", "not_intense")
      )
    )
  message(str_glue("q90 of frp_max (MW): {signif(q90, 6)}"))

  # Groups above SUBSAMPLE_CAP are cut to exactly SUBSAMPLE_CAP rows. Up to TAIL_SHARE of
  # the cap comes from the group's FWI tail; the rest is filled uniformly from non-tail rows.
  # Sampling uses only biome, landcover and FWI, never FRP.
  set.seed(SEED)
  train <- full |>
    mutate(
      group_n = n(),
      is_tail = fwi >= quantile(fwi, TAIL_QUANTILE, names = FALSE),
      .by = c(biome, landcover)
    ) |>
    mutate(
      tail_budget = pmin(sum(is_tail), floor(SUBSAMPLE_CAP * TAIL_SHARE)),
      .by = c(biome, landcover)
    ) |>
    mutate(
      budget = if_else(is_tail, tail_budget, SUBSAMPLE_CAP - tail_budget),
      .rank = rank(runif(n()), ties.method = "first"),
      .by = c(biome, landcover, is_tail)
    ) |>
    filter(group_n <= SUBSAMPLE_CAP | .rank <= budget) |>
    select(-group_n, -is_tail, -tail_budget, -budget, -.rank)
  # Every group above the cap must end up with exactly the cap
  full |>
    count(biome, landcover, name = "n_full") |>
    left_join(
      count(train, biome, landcover, name = "n_train"),
      by = c("biome", "landcover")
    ) |>
    filter(n_full > SUBSAMPLE_CAP) |>
    summarise(all_at_cap = all(n_train == SUBSAMPLE_CAP)) |>
    pull(all_at_cap) |>
    stopifnot()
  fire_log <- add_row(
    fire_log,
    step = "training sample (cap per group)",
    rows = nrow(train)
  )

  biome_summary <- full |>
    summarise(
      rows_full = n(),
      prevalence_full = mean(response == "intense"),
      .by = biome
    ) |>
    left_join(
      train |>
        summarise(
          rows_train = n(),
          prevalence_train = mean(response == "intense"),
          .by = biome
        ),
      by = "biome"
    ) |>
    left_join(select(biome_lookup, biome, label), by = "biome")

  landcover_summary <- full |>
    summarise(rows_full = n(), .by = landcover) |>
    left_join(
      train |>
        summarise(
          rows_train = n(),
          prevalence_train = mean(response == "intense"),
          .by = landcover
        ),
      by = "landcover"
    ) |>
    left_join(
      select(landcover_lookup, code, label),
      by = join_by(landcover == code)
    )

  print(fire_log)
  print(biome_summary)
  print(landcover_summary)
  message(str_glue(
    "Landcover levels with fewer than {MIN_LANDCOVER_ROWS} training rows:"
  ))
  print(filter(landcover_summary, rows_train < MIN_LANDCOVER_ROWS))

  saveRDS(full, fs::path(FIRE_DIR, "cell_day_full.rds"))
  saveRDS(train, fs::path(FIRE_DIR, "cell_day_train.rds"))
  saveRDS(
    list(
      q90 = q90,
      intense_quantile = INTENSE_QUANTILE,
      subsample_cap = SUBSAMPLE_CAP,
      tail_quantile = TAIL_QUANTILE,
      tail_share = TAIL_SHARE,
      seed = SEED,
      filter_log = fire_log,
      biome_summary = biome_summary,
      landcover_summary = landcover_summary,
      prevalence_full = mean(full$response == "intense"),
      prevalence_train = mean(train$response == "intense")
    ),
    fs::path(FIRE_DIR, "fire_summary.rds")
  )
}
