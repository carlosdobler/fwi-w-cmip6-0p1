# Stage 1: fuel predictors on the FWI 0.1 degree grid.
# Run from fwi_calibration/. Steps: download inputs, reclassify each tile into
# per-pixel layers, mosaic each layer with a VRT, then aggregate to the FWI grid
# with GDAL through stars::st_warp(). Skips if all outputs exist.

source(fs::path(here::here(), "fwi_calibration", "config.R"))
library(tidyverse)
library(stars)


NODATA <- -9999
# Per-pixel layers written per tile, named by the fuelbed column they hold
PIXEL_COLUMNS <- c("biome_use", "lc_use", "fuel_fine_use", "fuel_coarse_use")
# Final FWI-grid layers: output name, source per-pixel layer, st_warp method
OUTPUTS <- tribble(
  ~name              , ~column           , ~method   ,
  "biome"            , "biome_use"       , "mode"    ,
  "landcover"        , "lc_use"          , "mode"    ,
  "fuel_fine"        , "fuel_fine_use"   , "sum"     ,
  "fuel_coarse"      , "fuel_coarse_use" , "sum"     ,
  "fuel_fine_mean"   , "fuel_fine_use"   , "average" ,
  "fuel_coarse_mean" , "fuel_coarse_use" , "average"
)

# Download the fuelbed table and map tiles into FUEL_DIR, skipping files already present.
fs::dir_create(FUEL_DIR)
table_path <- fs::path(FUEL_DIR, FUEL_TABLE_FILE)
if (!fs::file_exists(table_path)) {
  download.file(
    paste0(FUEL_BASE_URL, FUEL_TABLE_FILE),
    table_path,
    mode = "wb"
  )
}

tile_dir <- fs::path(FUEL_DIR, "tiles")
fs::dir_create(tile_dir)
walk(FUEL_TILE_IDS, \(k) {
  tif <- fs::path(tile_dir, str_glue("Global_fuelbeds_map_Tile{k}.tif"))
  if (fs::file_exists(tif)) {
    return(invisible())
  }
  zip <- fs::path(FUEL_DIR, str_glue("Global_fuelbeds_map_Tile{k}.zip"))
  if (!fs::file_exists(zip)) {
    download.file(paste0(FUEL_BASE_URL, fs::path_file(zip)), zip, mode = "wb")
  }
  unzip(zip, exdir = tile_dir)
})

inputs <-
  list(
    table = table_path,
    tiles = fs::path(
      tile_dir,
      str_glue("Global_fuelbeds_map_Tile{FUEL_TILE_IDS}.tif")
    )
  )


# Fuelbed table: parse codes and labels, derive fuel variables, and set crop fuelbeds to NA.
parse_code <- function(v) as.integer(sub("^\\s*(\\d+).*$", "\\1", v))
strip_label <- function(v) trimws(sub("^\\s*\\d+\\s*-\\s*", "", v))

fb <-
  readxl::read_excel(inputs$table, sheet = FUEL_SHEET) |>
  rename(!!!FUEL_LOAD_COLS) |>
  transmute(
    join_value = as.integer(JOIN_VALUE),
    fuelbed = as.character(FUELBED),
    biome = parse_code(Biome),
    biome_label = strip_label(Biome),
    lc_raw = parse_code(LandCover),
    lc_label = strip_label(LandCover),
    # Loads of -3 (not present) and -1 (blank) become 0
    across(
      all_of(names(FUEL_LOAD_COLS)),
      \(x) replace(as.numeric(x), as.numeric(x) %in% c(-3, -1), 0)
    )
  ) |>
  mutate(
    fuel_fine = G + W1h + W10h,
    fuel_coarse = W100h + W1000h,
    crop = between(lc_raw, CROP_LC_RANGE[1], CROP_LC_RANGE[2]),
    lc = if (COLLAPSE_MOSAIC) {
      case_when(
        lc_raw %in% 30:39 ~ 30L,
        lc_raw == 43L ~ 40L,
        lc_raw == 113L ~ 110L,
        lc_raw == 123L ~ 120L,
        lc_raw == 133L ~ 130L,
        .default = lc_raw
      )
    } else {
      lc_raw
    },
    across(
      c(biome, lc, fuel_fine, fuel_coarse),
      ~ if_else(crop, NA, .x),
      .names = "{.col}_use"
    )
  )

fuel <- list(
  fuelbeds = fb,
  biome_lookup = fb |>
    group_by(biome) |>
    summarise(
      label = first(biome_label),
      n_fuelbeds = n(),
      n_fuelbeds_used = sum(!crop),
      .groups = "drop"
    ),
  landcover_lookup = fb |>
    filter(!crop) |>
    group_by(code = lc) |>
    summarise(
      source_codes = paste(sort(unique(lc_raw)), collapse = ","),
      label = paste(sort(unique(lc_label)), collapse = " | "),
      n_fuelbeds = n(),
      .groups = "drop"
    ) |>
    mutate(
      label = if_else(
        COLLAPSE_MOSAIC & code == 30L,
        "Mosaic vegetation/crops (codes 30-39 merged)",
        label
      )
    )
)

# Empty FWI grid (0.1 deg cell centres from the zarr coordinates): the st_warp target.
reticulate::use_virtualenv(PYTHON_VENV, required = TRUE)
ds <- reticulate::import("xarray")$open_zarr(FWI_ZARR, consolidated = FALSE)
lon <- as.numeric(ds$longitude$values)
lat <- as.numeric(ds$latitude$values)
stopifnot(
  length(lon) == 3601,
  length(lat) == 1801,
  lon[1] == -180,
  lat[1] == 90
)

bbox <- sf::st_bbox(
  c(xmin = -180.05, xmax = 180.05, ymin = -90.05, ymax = 90.05),
  crs = sf::st_crs(4326)
)
template <- st_as_stars(
  bbox,
  nx = length(lon),
  ny = length(lat),
  values = 0
)

out_paths <- fs::path(FUEL_DIR, paste0(OUTPUTS$name, ".tif"))
lookup_paths <- fs::path(
  FUEL_DIR,
  c("biome_lookup.csv", "landcover_lookup.csv", "fuelbed_params.csv")
)

if (all(fs::file_exists(c(out_paths, lookup_paths)))) {
  message(
    "Stage 1 outputs already exist in ",
    FUEL_DIR,
    "; skipping. Delete them to rebuild."
  )
} else {
  # Reclassify each tile into the per-pixel layers, keeping each tile's grid
  layer_dir <- fs::path(FUEL_DIR, "pixel_layers")
  fs::dir_create(layer_dir)
  # Each tile is split into horizontal strips of at most STRIP_PIXELS pixels, since
  # a whole tile (up to 8e8 pixels) does not fit in memory. Strips partition the tile
  # exactly (no overlap), so the mosaic below is unchanged. Each strip is read once
  # and all four layers are written from the same lookup.
  pixel_layers <-
    seq_along(inputs$tiles) |>
    map(\(tile) {
      tile_dim <- dim(read_stars(inputs$tiles[tile], proxy = TRUE))
      rows_per_strip <- floor(STRIP_PIXELS / tile_dim[["x"]])
      strip_starts <- seq(1, tile_dim[["y"]], by = rows_per_strip)

      map(seq_along(strip_starts), \(strip) {
        message(str_glue(
          "tile {tile} / {length(inputs$tiles)}, strip {strip} / {length(strip_starts)}"
        ))
        paths <- fs::path(
          layer_dir,
          str_glue(
            "{PIXEL_COLUMNS}_tile{str_pad(tile, 2, pad = '0')}_strip{str_pad(strip, 3, pad = '0')}.tif"
          )
        )
        if (!all(fs::file_exists(paths))) {
          # RasterIO keeps the strip's true position (dimension offsets are preserved)
          x <- read_stars(
            inputs$tiles[tile],
            proxy = FALSE,
            RasterIO = list(
              nXOff = 1,
              nYOff = strip_starts[strip],
              nXSize = tile_dim[["x"]],
              nYSize = min(
                rows_per_strip,
                tile_dim[["y"]] - strip_starts[strip] + 1
              )
            )
          )

          # Row of each pixel's fuelbed in the table (NA for NoData or unknown codes)
          # This assigns the row number of the fuelbed table (fuel$fuelbeds) to each
          # grid cell of x (in vector format) based on their join value
          fuelbed_row <- match(x[[1]], fuel$fuelbeds$join_value)

          walk2(PIXEL_COLUMNS, paths, \(column, path) {
            values <- fuel$fuelbeds[[column]][fuelbed_row]

            st_as_stars(
              setNames(list(array(values, dim(x[[1]]))), column),
              dimensions = st_dimensions(x)
            ) |>
              write_stars(
                path,
                NA_value = NODATA,
                type = if (column %in% c("biome_use", "lc_use")) {
                  "Int16"
                } else {
                  "Float32"
                },
                options = "COMPRESS=DEFLATE"
              )
          })
        }
        tibble(column = PIXEL_COLUMNS, tile = tile, strip = strip, path = paths)
      }) |>
        list_rbind()
    }) |>
    list_rbind()

  # Mosaic the tiles of each layer into a VRT; NoData is not written, so a valid
  # pixel from one tile is kept where the neighbouring tile is NoData
  vrts <-
    pixel_layers |>
    split(pixel_layers$column) |>
    imap(\(d, column) {
      vrt <- fs::path(layer_dir, paste0(column, ".vrt"))
      sf::gdal_utils(
        "buildvrt",
        source = as.character(d$path),
        destination = as.character(vrt),
        options = c(
          "-srcnodata",
          as.character(NODATA),
          "-vrtnodata",
          as.character(NODATA)
        )
      )
      vrt
    })

  # Aggregate each mosaicked layer to the FWI grid with GDAL and write it out
  pmap_chr(OUTPUTS, \(name, column, method) {
    message(name)
    out <- fs::path(FUEL_DIR, paste0(name, ".tif"))
    st_warp(
      read_stars(vrts[[column]], proxy = TRUE),
      template,
      method = method,
      use_gdal = TRUE
    ) |>
      write_stars(out, NA_value = NODATA, options = "COMPRESS=DEFLATE")
    out
  })

  write.csv(fuel$biome_lookup, lookup_paths[1], row.names = F)
  write.csv(fuel$landcover_lookup, lookup_paths[2], row.names = F)
  write.csv(fuel$fuelbeds, lookup_paths[3], row.names = F)
}
