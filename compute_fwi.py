"""Compute the Canadian Fire Weather Index System (CFFWIS) indices globally from
CMIP6-downscaled daily Zarr climate stores, and write the result to a new Zarr store.

Inputs (one Zarr store per variable):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily/{variable}/{variable}_{MODEL}_ww-isimip_{scenario}_day.zarr
    variables: tas, pr, hurs, sfcwind

Output (single Zarr store, 6 data variables: dc, dmc, ffmc, isi, bui, fwi):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily/fwi_vars/fwi-vars_{MODEL}_ww-isimip_{scenario}_day.zarr

Usage:
    python compute_fwi.py --model mpi-esm1-2-hr --scenario ssp585
    python compute_fwi.py -m mpi-esm1-2-hr -ssp ssp585 --chunk_size 40 --subset 45.0 -110.0 20
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import time
import warnings

import dask
import psutil
import xarray as xr
import xclim
from dask.diagnostics import ProgressBar
from xclim.core.units import convert_units_to
from xclim.indicators.atmos import cffwis_indices

# --------------------------------------------------------------------------------------
# Constants (tune here; nothing below this block should need editing for normal use)
# --------------------------------------------------------------------------------------

BASE_PATH = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily"
VARIABLES = ("tas", "pr", "hurs", "sfcwind")

# Source Zarr stores carry no `units` attributes; these were confirmed by inspecting
# sampled values (tas ~270-300 => Kelvin; pr max ~1e-4 => kg/m2/s; hurs 0-100 => %;
# sfcwind O(1-10) => m/s).
VAR_UNITS = {
    "tas": "K",
    "pr": "kg m-2 s-1",
    "hurs": "%",
    "sfcWind": "m s-1",
}

# Number of leading years treated as a soil-moisture-code spin-up period. Not trimmed
# from the output; recorded as a global attribute for downstream users.
SPIN_UP_YEARS = 10

# Fraction of *available* system memory we allow ourselves to use across all
# concurrently-running compute tasks.
SAFETY_FRACTION = 0.8

# Conservative multiplier applied to a single input variable's raw chunk footprint to
# account for: the 4 input arrays, xclim's internal promotion to float64 inside the
# numba-accelerated iterative loop, and the 6 output arrays (dc, dmc, ffmc, isi, bui,
# fwi) all being live at once for a given spatial tile. Tune this after observing
# actual memory usage (e.g. via a --subset smoke test).
OVERHEAD_FACTOR = 7.0

DEFAULT_CHUNK_SIZE = 40

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("compute_fwi")


# --------------------------------------------------------------------------------------
# Path construction
# --------------------------------------------------------------------------------------


def input_zarr_path(variable: str, model_upper: str, scenario: str) -> str:
    return (
        f"{BASE_PATH}/{variable}/{variable}_{model_upper}_ww-isimip_{scenario}_day.zarr"
    )


def output_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{BASE_PATH}/fwi_vars/fwi-vars_{model_upper}_ww-isimip_{scenario}_day.zarr"


# --------------------------------------------------------------------------------------
# Loading & preparing inputs
# --------------------------------------------------------------------------------------


def load_inputs(
    model: str, scenario: str, subset: tuple[float, float, float] | None = None
) -> tuple[xr.Dataset, dict[str, int]]:
    """Open, align, and unit-annotate the 4 input variables.

    Returns the merged dataset plus a dict of the *storage* chunk sizes used by the
    input stores (read dynamically from one store's encoding), keyed by dimension name.
    """
    model_upper = model.upper()

    per_var_ds = {}
    for var in VARIABLES:
        path = input_zarr_path(var, model_upper, scenario)
        logger.info("Opening %s: %s", var, path)
        ds = xr.open_zarr(
            path,
            consolidated=True,
            decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        )
        if "height" in ds.coords:
            ds = ds.drop_vars("height")
        per_var_ds[var] = ds

    # Storage chunking of the output should match the inputs; read it off `tas` (any
    # variable would do, they share the same chunking scheme).
    tas_da = per_var_ds["tas"]["tas"]
    input_chunks = dict(zip(tas_da.dims, tas_da.encoding["chunks"]))
    logger.info("Detected input storage chunks: %s", input_chunks)

    ds = xr.merge(per_var_ds.values(), join="exact")
    ds = ds.rename({"sfcwind": "sfcWind"})

    for var, units in VAR_UNITS.items():
        ds[var].attrs["units"] = units

    # `cffwis_indices` internally does `convert_units_to(pr, "mm/day")` *without* the
    # "hydro" context, so a mass flux (kg m-2 s-1) must already be pre-converted to a
    # depth rate here -- otherwise that internal call raises a pint DimensionalityError.
    ds["pr"] = convert_units_to(ds["pr"], "mm/day", context="hydro")

    if "units" not in ds["latitude"].attrs:
        ds["latitude"].attrs["units"] = "degrees_north"
    if "units" not in ds["longitude"].attrs:
        ds["longitude"].attrs["units"] = "degrees_east"

    if subset is not None:
        lat0, lon0, n_cells = subset
        n_cells = int(n_cells)
        lat_idx = ds.indexes["latitude"].get_indexer([lat0], method="nearest")[0]
        lon_idx = ds.indexes["longitude"].get_indexer([lon0], method="nearest")[0]
        lat_slice = slice(max(lat_idx - n_cells, 0), lat_idx + n_cells + 1)
        lon_slice = slice(max(lon_idx - n_cells, 0), lon_idx + n_cells + 1)
        ds = ds.isel(latitude=lat_slice, longitude=lon_slice)
        logger.info(
            "Subset active: window of %d x %d grid cells centered near (%.3f, %.3f) "
            "-> actual center (%.3f, %.3f)",
            ds.sizes["latitude"],
            ds.sizes["longitude"],
            lat0,
            lon0,
            float(ds["latitude"].values[len(ds["latitude"]) // 2]),
            float(ds["longitude"].values[len(ds["longitude"]) // 2]),
        )

    logger.info(
        "Merged dataset: dims=%s, calendar=%s, dtype=%s",
        dict(ds.sizes),
        type(ds.indexes["time"]).__name__,
        ds["tas"].dtype,
    )
    return ds, input_chunks


# --------------------------------------------------------------------------------------
# Resource-aware chunking / parallelism
# --------------------------------------------------------------------------------------


def estimate_max_workers(
    chunk_size: int,
    n_time: int,
    dtype_size: int = 4,
    overhead_factor: float = OVERHEAD_FACTOR,
    safety_fraction: float = SAFETY_FRACTION,
) -> int:
    """Given a fixed spatial compute chunk size, estimate the maximum number of
    concurrent worker threads that can run without exceeding the available memory.

    Chunk size and worker count are coupled (smaller chunks allow more concurrent
    workers for a fixed memory budget), so this function deliberately treats
    `chunk_size` as given/fixed and only solves for the worker count.
    """
    available_bytes = psutil.virtual_memory().available
    memory_limit_bytes = safety_fraction * available_bytes
    bytes_per_task = chunk_size**2 * n_time * dtype_size * overhead_factor
    max_by_memory = int(memory_limit_bytes // bytes_per_task)
    cpu_count = os.cpu_count() or 1
    n_workers = max(1, min(cpu_count, max_by_memory))

    logger.info(
        "estimate_max_workers: chunk_size=%d, n_time=%d -> ~%.2f GB/task; "
        "memory budget %.2f GB (%.0f%% of %.2f GB available); cpu_count=%d -> n_workers=%d",
        chunk_size,
        n_time,
        bytes_per_task / 1e9,
        memory_limit_bytes / 1e9,
        safety_fraction * 100,
        available_bytes / 1e9,
        cpu_count,
        n_workers,
    )
    if max_by_memory < 1:
        logger.warning(
            "Estimated memory per task (%.2f GB) exceeds the memory budget (%.2f GB) "
            "even for a single task. Consider passing a smaller --chunk_size.",
            bytes_per_task / 1e9,
            memory_limit_bytes / 1e9,
        )
    return n_workers


# --------------------------------------------------------------------------------------
# FWI computation
# --------------------------------------------------------------------------------------


def compute_fwi(
    ds: xr.Dataset, chunk_size: int, model: str, scenario: str
) -> xr.Dataset:
    ds = ds.chunk({"time": -1, "latitude": chunk_size, "longitude": chunk_size})
    logger.info(
        "Rechunked inputs for computation (time=-1, latitude=%d, longitude=%d)",
        chunk_size,
        chunk_size,
    )

    # Note: this builds a lazy Dask graph -- the actual numba computation (and the
    # benign NaN RuntimeWarnings it can emit) only happens later, when the graph is
    # executed in `write_output`. See the `catch_warnings` block there.
    dc, dmc, ffmc, isi, bui, fwi = cffwis_indices(
        tas=ds["tas"],
        pr=ds["pr"],
        sfcWind=ds["sfcWind"],
        hurs=ds["hurs"],
        lat=ds["latitude"],
        season_method="WF93",
        overwintering=True,
        dry_start="CFS",
        ffmc0=None,
        dmc0=None,
        dc0=None,
    )

    out = xr.Dataset(
        {"dc": dc, "dmc": dmc, "ffmc": ffmc, "isi": isi, "bui": bui, "fwi": fwi}
    )
    # xclim's iterative ufunc moves `time` to the last axis internally; restore the
    # conventional (time, latitude, longitude) order to match the input stores.
    out = out.transpose("time", "latitude", "longitude")
    out.attrs.update(
        {
            "title": "Canadian Fire Weather Index System (CFFWIS) indices",
            "source_model": model.upper(),
            "scenario": scenario,
            "season_method": "WF93",
            "overwintering": "True",
            "dry_start": "CFS",
            "spin_up_note": (
                f"The first {SPIN_UP_YEARS} years of this time series are a spin-up period "
                "during which the moisture codes (FFMC, DMC, DC) stabilize from their default "
                "initial values. Results in this window may be biased and should generally be "
                "discarded before analysis."
            ),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(),
            "xclim_version": xclim.__version__,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# Writing output
# --------------------------------------------------------------------------------------


def write_output(
    ds_out: xr.Dataset,
    output_path: str,
    input_chunks: dict[str, int],
    subset_active: bool,
) -> None:
    storage_chunks = dict(input_chunks)
    if subset_active:
        storage_chunks = {
            dim: min(size, ds_out.sizes[dim]) for dim, size in storage_chunks.items()
        }

    ds_out = ds_out.chunk(storage_chunks)
    encoding = {
        var: {"chunks": tuple(storage_chunks[d] for d in ds_out[var].dims)}
        for var in ds_out.data_vars
    }

    logger.info("Writing output to %s", output_path)
    logger.info("Storage chunks: %s", storage_chunks)
    # NaN inputs (masked cells, pre-fire-season days under WF93) make numba's vectorized
    # ufuncs emit benign "invalid value encountered" RuntimeWarnings during actual
    # execution (triggered here by `compute=True`) -- expected, doesn't affect
    # correctness. The warnings module's filter state is process-global, so this also
    # covers the threaded-scheduler worker threads that do the actual numba work.
    with warnings.catch_warnings(), ProgressBar():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered", category=RuntimeWarning
        )
        ds_out.to_zarr(
            output_path, mode="w", consolidated=True, encoding=encoding, compute=True
        )
    logger.info("Finished writing %s", output_path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute the Canadian Fire Weather Index System (CFFWIS) indices from "
            "CMIP6-downscaled daily Zarr climate stores."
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
        "--chunk_size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=(
            "Spatial chunk size (applied to both latitude and longitude) used only for "
            f"the FWI computation itself. Default: {DEFAULT_CHUNK_SIZE}."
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    t0 = time.time()
    ds, input_chunks = load_inputs(args.model, args.scenario, subset=args.subset)
    t1 = time.time()
    logger.info("Loaded and prepared inputs in %.1fs", t1 - t0)

    n_workers = estimate_max_workers(args.chunk_size, ds.sizes["time"])
    logger.info(
        "Using n_workers=%d for the threaded Dask scheduler (chunk_size=%d)",
        n_workers,
        args.chunk_size,
    )
    dask.config.set(scheduler="threads", num_workers=n_workers)

    ds_out = compute_fwi(ds, args.chunk_size, args.model, args.scenario)
    t2 = time.time()
    logger.info("Built computation graph in %.1fs", t2 - t1)

    out_path = output_zarr_path(args.model.upper(), args.scenario)
    write_output(ds_out, out_path, input_chunks, subset_active=args.subset is not None)
    t3 = time.time()

    logger.info(
        "Timing summary: load=%.1fs graph_build=%.1fs write=%.1fs total=%.1fs",
        t1 - t0,
        t2 - t1,
        t3 - t2,
        t3 - t0,
    )


if __name__ == "__main__":
    main()
