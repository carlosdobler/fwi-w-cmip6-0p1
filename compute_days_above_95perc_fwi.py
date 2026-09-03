"""Compute annual "wildfire danger days" -- the number of days per year on
which the Canadian Fire Weather Index (FWI) exceeds the 95th percentile of a
user-specified baseline period -- from the FWI Zarr store produced by
`compute_fwi.py`, and write the result to a new Zarr store.

Input (two Zarr stores):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily/fwi_vars/fwi-vars_{MODEL}_ww-isimip_{scenario}_day.zarr
        -- only the `fwi` variable is used.
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily/tas/tas_{MODEL}_ww-isimip_{scenario}_day.zarr
        -- only its first time step is used, purely to build a static land
           mask (`tas` is never NaN on land; `fwi` is NaN both over water and
           during the off-season, so `tas` is what distinguishes the two).

Output (single Zarr store, 4 data variables -- see "Two variants" below):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/annual_aggregates/days-above-95perc-fwi/days-above-95perc-fwi_{MODEL}_ww-isimip_{scenario}_day.zarr
    chunked spatially the same as the input store (e.g. 120 x 120), and 10
    years per chunk along `year`.

--------------------------------------------------------------------------------
Why a land mask is needed at all
--------------------------------------------------------------------------------
Under `season_method="WF93"` (see `compute_fwi.py`), `fwi` is NaN for two
completely different reasons that are otherwise indistinguishable from the
`fwi` values alone:
  1. The pixel is water/permanently masked -- NaN for the pixel's *entire*
     139-year record.
  2. The pixel is land, but a given day falls outside that year's tracked
     fire season (including years, at cool/short-season pixels, where a
     season fails to open at all -- NaN for the pixel's *whole year*, but
     not its whole record).
Only case 1 should propagate as NaN in this script's output; case 2 should
resolve to a defined value (0 or a real count, depending on the variant --
see below). A land mask, built from `tas`'s first time step (`tas` has no
seasonal masking, only the land/water split), is what makes that
distinction possible.

--------------------------------------------------------------------------------
Two variants: how to treat off-season days
--------------------------------------------------------------------------------
There isn't a single obviously-correct way to handle the FWI off-season in
either the baseline percentile or the annual exceedance count, so both
variants below are computed:

  - `..._inc_offseason` ("include off-season"): every off-season day is
    treated as FWI = 0 (no fire risk) before computing anything -- so the
    baseline percentile pools *all* calendar days of the baseline window
    (real in-season values and 0s alike), and the annual count is a count
    out of 365(-ish) calendar days per year. A land pixel with no season at
    all in a given year has 365 zeros that year, which (compared against a
    positive threshold) naturally sums to 0 -- no special-casing needed.
  - `..._excl_offseason` ("exclude off-season"): only in-season (non-NaN)
    days are pooled for the baseline percentile, and only in-season days
    are compared against the threshold for the annual count. A land pixel
    with *no* in-season days at all in a given year has nothing to sum, so
    that year's count is explicitly set to 0 (not left as NaN) via
    `min_count=0` on the annual sum -- per-instructions, "no season this
    year" is a real answer (0 danger days), not missing data.

    Edge case: if a land pixel has *zero* in-season days across the *entire
    baseline window* (not just one year), its `excl_offseason` threshold is
    undefined (`NaN`) -- there's nothing to take a 95th percentile of. That
    pixel's `days_above_p95_fwi_excl_offseason` is left as `NaN` for
    every year (not silently forced to 0), since "0 days exceeded an
    undefined threshold" isn't a meaningful statement. This is separate
    from the land mask and is expected to be rare.

In both variants, permanently-masked (water) pixels remain NaN throughout,
using the land mask described above.

Calendar handling: the input stores use `cftime`-aware decoding; baseline
and annual year selection is done via `.dt.year` (works identically for
`noleap`, `360_day`, standard, etc.).

Usage:
    python compute_days_above_95perc_fwi.py --model mpi-esm1-2-hr --scenario ssp585 --baseline_start 1971 --baseline_end 2000
    python compute_days_above_95perc_fwi.py -m mpi-esm1-2-hr -ssp ssp585 -b0 1971 -b1 2000 --subset 45.0 -110.0 20
    python compute_days_above_95perc_fwi.py -m mpi-esm1-2-hr -ssp ssp585 -b0 1971 -b1 2000 --n-workers 8
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
import warnings

warnings.filterwarnings(
    "ignore", message="Import.*unavailable to set up matplotlib support"
)
warnings.filterwarnings(
    "ignore", message="Consolidated metadata is currently not part"
)

import fsspec
import numpy as np
import xarray as xr
import zarr

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

DAILY_BASE_PATH = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily"
FWI_BASE_PATH = f"{DAILY_BASE_PATH}/fwi_vars"
OUTPUT_BASE_PATH = (
    "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/annual_aggregates/"
    "days-above-95perc-fwi"
)

QUANTILE = 0.95
YEAR_CHUNK_SIZE = 10
VARIANTS = ("inc_offseason", "excl_offseason")

logger = logging.getLogger("compute_days_above_95perc_fwi")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M",
        )
    )
    logger.addHandler(_handler)
    logger.propagate = False


# --------------------------------------------------------------------------------------
# Path construction
# --------------------------------------------------------------------------------------


def fwi_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{FWI_BASE_PATH}/fwi-vars_{model_upper}_ww-isimip_{scenario}_day.zarr"


def tas_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{DAILY_BASE_PATH}/tas/tas_{model_upper}_ww-isimip_{scenario}_day.zarr"


def output_zarr_path(model_upper: str, scenario: str) -> str:
    return (
        f"{OUTPUT_BASE_PATH}/days-above-95perc-fwi_{model_upper}_ww-isimip_"
        f"{scenario}_day.zarr"
    )


# --------------------------------------------------------------------------------------
# Loading inputs
# --------------------------------------------------------------------------------------


def apply_subset(
    da: xr.DataArray, subset: tuple[float, float, float]
) -> xr.DataArray:
    """Restrict `da` to a (2*n_cells+1) x (2*n_cells+1) grid-cell window
    centered on the grid cell nearest (lat0, lon0). Shared between `fwi` and
    `tas` so both are windowed to the exact same lat/lon indices."""
    lat0, lon0, n_cells = subset
    n_cells = int(n_cells)
    lat_idx = da.indexes["latitude"].get_indexer([lat0], method="nearest")[0]
    lon_idx = da.indexes["longitude"].get_indexer([lon0], method="nearest")[0]
    lat_slice = slice(max(lat_idx - n_cells, 0), lat_idx + n_cells + 1)
    lon_slice = slice(max(lon_idx - n_cells, 0), lon_idx + n_cells + 1)
    return da.isel(latitude=lat_slice, longitude=lon_slice)


def load_fwi(
    model: str,
    scenario: str,
    subset: tuple[float, float, float] | None = None,
) -> tuple[xr.DataArray, dict[str, int]]:
    """Open the `fwi` variable lazily (Dask-backed, chunked exactly as stored
    on disk), and return it alongside the store's on-disk spatial chunk
    sizes (read dynamically from `fwi`'s encoding, so the output can be
    chunked identically without hardcoding a chunk size)."""
    model_upper = model.upper()
    path = fwi_zarr_path(model_upper, scenario)
    logger.info("Opening %s", path)
    ds = xr.open_zarr(
        path,
        consolidated=True,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        chunks={},
    )
    fwi = ds["fwi"]
    spatial_chunks = {
        "latitude": fwi.encoding["chunks"][fwi.dims.index("latitude")],
        "longitude": fwi.encoding["chunks"][fwi.dims.index("longitude")],
    }
    logger.info("Detected input storage spatial chunks: %s", spatial_chunks)

    if subset is not None:
        fwi = apply_subset(fwi, subset)
        logger.info(
            "Subset active: window of %d x %d grid cells centered near (%.3f, %.3f)",
            fwi.sizes["latitude"],
            fwi.sizes["longitude"],
            subset[0],
            subset[1],
        )

    logger.info(
        "fwi: dims=%s, calendar=%s, dtype=%s, time range=[%s, %s]",
        dict(fwi.sizes),
        type(fwi.indexes["time"]).__name__,
        fwi.dtype,
        str(fwi["time"].values[0]),
        str(fwi["time"].values[-1]),
    )
    return fwi, spatial_chunks


def load_land_mask(
    model: str,
    scenario: str,
    fwi: xr.DataArray,
    subset: tuple[float, float, float] | None = None,
) -> xr.DataArray:
    """Build a static (latitude, longitude) land mask from the first time
    step of the `tas` store: `tas` carries no seasonal masking (unlike
    `fwi`, which is NaN both over water and off-season), so wherever `tas`
    is non-NaN is land -- the pixels that should never be NaN in this
    script's output.

    Asserts the `tas` and `fwi` grids share the same lat/lon coordinate
    values (they're expected to, both being on the same downscaled model
    grid), then snaps the mask's coordinates to `fwi`'s exactly, so
    subsequent `.where(land_mask)` calls can't silently fail from
    floating-point coordinate mismatches.
    """
    model_upper = model.upper()
    path = tas_zarr_path(model_upper, scenario)
    logger.info("Opening %s (first time step only, for land mask)", path)
    tas = xr.open_zarr(path, consolidated=True, chunks={})["tas"]
    if "height" in tas.coords:
        tas = tas.drop_vars("height")
    tas0 = tas.isel(time=0)
    if subset is not None:
        tas0 = apply_subset(tas0, subset)

    if not (
        np.allclose(tas0["latitude"].values, fwi["latitude"].values)
        and np.allclose(tas0["longitude"].values, fwi["longitude"].values)
    ):
        raise RuntimeError(
            "tas and fwi grids do not align (different latitude/longitude "
            "coordinate values) -- cannot safely build a land mask from tas "
            "for this fwi store."
        )
    land_mask = tas0.notnull().compute()
    land_mask = land_mask.assign_coords(latitude=fwi["latitude"], longitude=fwi["longitude"])
    land_mask.name = "land_mask"

    n_land = int(land_mask.sum())
    logger.info("Land mask: %d / %d grid cells are land", n_land, land_mask.size)
    return land_mask


# --------------------------------------------------------------------------------------
# Computation
# --------------------------------------------------------------------------------------


def compute_baseline_quantile(
    da: xr.DataArray, baseline_start: int, baseline_end: int
) -> tuple[xr.DataArray, int]:
    """Compute the per-pixel `QUANTILE` (e.g. 95th percentile) of `da`
    pooled across every calendar day in [baseline_start, baseline_end]
    (inclusive). NaN days within that window (if any -- e.g. off-season days
    in the `excl_offseason` variant) are skipped via `skipna=True`, so the
    same code serves both variants: the caller decides whether `da` still
    has off-season NaNs (`excl_offseason`) or has already had them filled
    with 0 (`inc_offseason`).

    Rechunks `time` to a single piece for this (shorter) baseline slice only
    -- required by `.quantile(dim="time")` -- bounding memory to one spatial
    chunk x baseline-period length, not the full record.

    Returns the threshold plus the number of *calendar* days in the baseline
    window (not the number of non-NaN samples actually pooled per pixel,
    which varies by pixel for `excl_offseason`).
    """
    years = da["time"].dt.year
    mask = ((years >= baseline_start) & (years <= baseline_end)).values
    n_days = int(mask.sum())
    if n_days == 0:
        raise ValueError(
            f"No days found in baseline period [{baseline_start}, {baseline_end}] "
            "-- check --baseline_start/--baseline_end against the input data's "
            "time range."
        )
    baseline = da.isel(time=mask).chunk({"time": -1})
    with warnings.catch_warnings():
        # A land pixel with zero in-season days across the *entire* baseline
        # window (excl_offseason only) pools an all-NaN sample -- numpy's
        # nanquantile emits a benign "All-NaN slice encountered" warning and
        # correctly returns NaN, which is the desired result for that edge
        # case (see module docstring).
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        threshold = baseline.quantile(QUANTILE, dim="time", skipna=True, method="linear")
    threshold = threshold.drop_vars("quantile", errors="ignore")
    return threshold, n_days


def compute_variant(
    da: xr.DataArray,
    land_mask: xr.DataArray,
    baseline_start: int,
    baseline_end: int,
    label: str,
) -> tuple[xr.DataArray, xr.DataArray, int]:
    """Compute the baseline threshold and annual exceedance counts for one
    variant ("inc_offseason" or "excl_offseason"). `da` is either the raw
    `fwi` (excl_offseason: off-season stays NaN, skipped everywhere) or
    `fwi` with off-season filled to 0 (inc_offseason) -- see `run()`.

    A day counts as an "exceedance" only where `da` is non-NaN; the annual
    sum uses `min_count=0` so a year with *no* valid days sums to 0 rather
    than NaN (a land pixel with no season that year: 0 danger days, a real
    answer -- see module docstring). NaN is then explicitly restored in two
    cases: water/non-land pixels (`land_mask`), and pixels whose baseline
    threshold itself is undefined (`threshold.notnull()`) -- an undefined
    threshold means "0 days exceeded it" isn't a meaningful statement
    either.
    """
    threshold, n_days = compute_baseline_quantile(da, baseline_start, baseline_end)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered", category=RuntimeWarning
        )
        exceed = (da > threshold).where(da.notnull())
        annual = exceed.groupby("time.year").sum(dim="time", skipna=True, min_count=0)
        annual = annual.where(land_mask).where(threshold.notnull())

    threshold = threshold.where(land_mask)
    threshold.name = f"p95_fwi_{label}"
    threshold.attrs = {
        "long_name": (
            f"{QUANTILE * 100:.0f}th percentile of daily FWI, {baseline_start}-"
            f"{baseline_end} baseline ({label})"
        ),
        "units": "1",
    }

    annual.name = f"days_above_p95_fwi_{label}"
    annual.attrs = {
        "long_name": (
            "Number of days per year with FWI above the baseline 95th "
            f"percentile ({label})"
        ),
        "units": "days",
    }
    return threshold, annual, n_days


# --------------------------------------------------------------------------------------
# Output store setup
# --------------------------------------------------------------------------------------


def build_output_dataset(
    results: dict[str, tuple[xr.DataArray, xr.DataArray, int]],
    spatial_chunks: dict[str, int],
    model: str,
    scenario: str,
    baseline_start: int,
    baseline_end: int,
) -> xr.Dataset:
    data_vars = {}
    attrs = {
        "title": "Wildfire danger days (FWI above baseline 95th percentile)",
        "source_model": model.upper(),
        "scenario": scenario,
        "baseline_start": baseline_start,
        "baseline_end": baseline_end,
        "quantile": QUANTILE,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    for label, (threshold, annual, n_days) in results.items():
        data_vars[threshold.name] = threshold
        data_vars[annual.name] = annual
        attrs[f"baseline_window_n_days_{label}"] = n_days

    ds_out = xr.Dataset(data_vars)
    ds_out.attrs.update(attrs)

    storage_chunks = {
        "year": min(YEAR_CHUNK_SIZE, ds_out.sizes["year"]),
        "latitude": min(spatial_chunks["latitude"], ds_out.sizes["latitude"]),
        "longitude": min(spatial_chunks["longitude"], ds_out.sizes["longitude"]),
    }
    ds_out = ds_out.chunk(storage_chunks)
    logger.info("Output storage chunks: %s", storage_chunks)

    for label in VARIANTS:
        ds_out[f"days_above_p95_fwi_{label}"].encoding = {
            "chunks": (
                storage_chunks["year"],
                storage_chunks["latitude"],
                storage_chunks["longitude"],
            ),
            "_FillValue": np.nan,
        }
        ds_out[f"p95_fwi_{label}"].encoding = {
            "chunks": (storage_chunks["latitude"], storage_chunks["longitude"]),
            "_FillValue": np.nan,
        }
    return ds_out


def existing_store_sizes(output_path: str) -> dict[str, int] | None:
    for consolidated in (True, False):
        try:
            existing = xr.open_zarr(output_path, consolidated=consolidated)
            return dict(existing.sizes)
        except Exception:
            continue
    return None


def consolidate_metadata(output_path: str) -> None:
    mapper = fsspec.get_mapper(output_path)
    zarr.consolidate_metadata(mapper)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    t0 = time.time()

    if args.n_workers is not None:
        import dask

        dask.config.set(scheduler="processes", num_workers=args.n_workers)
        logger.info(
            "Using Dask multiprocessing scheduler with %d worker processes",
            args.n_workers,
        )

    fwi, spatial_chunks = load_fwi(args.model, args.scenario, subset=args.subset)
    land_mask = load_land_mask(args.model, args.scenario, fwi, subset=args.subset)

    fwi_inc = xr.where(fwi.isnull(), 0.0, fwi).where(land_mask)

    results = {}
    for label, da in (("inc_offseason", fwi_inc), ("excl_offseason", fwi)):
        logger.info("Computing variant: %s", label)
        threshold, annual, n_days = compute_variant(
            da, land_mask, args.baseline_start, args.baseline_end, label
        )
        results[label] = (threshold, annual, n_days)
        logger.info(
            "  baseline window: %d calendar days in [%d, %d]",
            n_days,
            args.baseline_start,
            args.baseline_end,
        )

    ds_out = build_output_dataset(
        results, spatial_chunks, args.model, args.scenario,
        args.baseline_start, args.baseline_end,
    )

    out_path = output_zarr_path(args.model.upper(), args.scenario)
    out_sizes = dict(ds_out.sizes)
    logger.info(
        "Output dataset: dims=%s, data_vars=%s", out_sizes, list(ds_out.data_vars)
    )

    if not args.replace:
        existing_sizes = existing_store_sizes(out_path)
        if existing_sizes is not None and existing_sizes != out_sizes:
            raise RuntimeError(
                f"Output store already exists at {out_path} with dimensions "
                f"{existing_sizes}, which do not match this run's dimensions "
                f"{out_sizes}. Refusing to overwrite a differently-shaped store "
                "(pass --replace to overwrite it anyway)."
            )
        if existing_sizes is not None:
            logger.info(
                "Output store already exists with matching dimensions %s -- "
                "overwriting in place (pass --replace to force this without this "
                "check next time).",
                existing_sizes,
            )

    logger.info("Computing and writing to %s (this triggers the full Dask graph)", out_path)
    ds_out.to_zarr(out_path, mode="w", consolidated=False, compute=True)

    logger.info("Consolidating output Zarr metadata")
    consolidate_metadata(out_path)

    logger.info("Finished in %.1f min total", (time.time() - t0) / 60)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute annual counts of days where FWI exceeds the 95th percentile "
            "of a specified baseline period, from a per-day FWI Zarr store. "
            "Computes two variants of both the threshold and the annual counts: "
            "one treating off-season days as FWI=0 (*_inc_offseason), one pooling "
            "only in-season days (*_excl_offseason)."
        )
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="Model name, lowercase (e.g. mpi-esm1-2-hr). Upper-cased to match the on-disk path convention.",
    )
    parser.add_argument(
        "--scenario",
        "-ssp",
        required=True,
        help="Scenario name, lowercase (e.g. ssp585).",
    )
    parser.add_argument(
        "--baseline_start",
        "-b0",
        type=int,
        required=True,
        help="First year (inclusive) of the baseline period used to compute the 95th percentile threshold.",
    )
    parser.add_argument(
        "--baseline_end",
        "-b1",
        type=int,
        required=True,
        help="Last year (inclusive) of the baseline period used to compute the 95th percentile threshold.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help=(
            "If given, use a Dask multiprocessing scheduler with this many worker "
            "processes instead of the default threaded scheduler."
        ),
    )
    parser.add_argument(
        "--subset",
        nargs=3,
        type=float,
        metavar=("LAT", "LON", "N_CELLS"),
        default=None,
        help=(
            "Restrict the run to a (2*N_CELLS+1) x (2*N_CELLS+1) grid-cell window "
            "centered on the grid cell nearest (LAT, LON), for a fast smoke test. "
            "Full time range is still used. Example: --subset 45.0 -110.0 20"
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help=(
            "Skip the dimension-match safety check and unconditionally "
            "(re)create the output store."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
    # `gcsfs`/`aiohttp` register async session-cleanup finalizers that can
    # race with the interpreter's normal shutdown sequence (the event loop
    # they depend on is sometimes already torn down by the time they run),
    # surfacing as a harmless but alarming-looking `RuntimeError`/"Task was
    # destroyed but it is pending!" traceback *after* all real work (and the
    # "Finished in ... min total" log line) has already completed
    # successfully. Exiting the process directly skips that teardown race
    # instead of trying to make it deterministic.
    import os

    os._exit(0)
