"""Compute the Canadian Fire Weather Index System (CFFWIS) indices globally from
ERA5-Land daily aggregate Zarr stores, and write the result to a single new Zarr store.

Inputs (one Zarr store per variable, global 0.1 degree grid, daily):
    gs://clim_data_reg_useast1/era5_land/daily_aggregates/{store}.zarr
    temperature_2m.zarr            -> tas    (K, daily mean)
    total_precipitation_sum.zarr   -> pr     (m/day, daily accumulated total)
    relative_humidity.zarr         -> hurs   (%, daily mean)
    wind_speed_10m.zarr            -> sfcWind (m/s, 10 m wind speed)

Output (single Zarr store, 6 data variables: dc, dmc, ffmc, isi, bui, fwi):
    gs://clim_data_reg_useast1/era5_land/fwi_vars/fwi-vars_era5-land_{START_YEAR}-{END_YEAR}_day.zarr
    chunked identically to the input stores (lat/lon chunks of 120, time chunks of 500,
    re-chunked to a single time chunk only for the computation).

--------------------------------------------------------------------------------
Design rationale
--------------------------------------------------------------------------------
`cffwis_indices` with `season_method="WF93"` and `overwintering=True` tracks state
*only through time, per pixel* -- there is no spatial coupling between neighboring
cells. The computation is therefore embarrassingly parallel across space: every
on-disk Zarr chunk can be computed completely independently of every other chunk,
using its own full time series.

This script exploits that directly with an explicit, bounded pool of worker
*processes* (one process per on-disk Zarr chunk of the input stores at a time):

  - **Processes, not threads.** xclim's FWI kernels (`@njit` / `@vectorize
    (nopython=True)` in `xclim.indices.fire._cffwis`, without `nogil=True`) do
    not release the GIL, so Python threads would only overlap I/O waits, never
    the numba compute itself -- only separate OS processes get real multi-core
    parallelism here.
  - **One task per on-disk chunk, sub-tiled internally, processed sequentially.**
    Loading a *whole* chunk's full time series (all 4 variables) at once needs
    far more RAM than a single small sub-tile. So each worker processes one
    chunk's sub-tiles one at a time (load -> compute -> write -> free, repeat),
    keeping peak memory bounded by *one sub-tile's* footprint. A single worker
    owns an entire chunk for its full lifetime, so all writes into that chunk's
    underlying Zarr chunk file are serialized -- no two worker processes ever
    write to the same chunk file concurrently.
  - **Boundary chunks/sub-tiles of irregular size are handled automatically.**
    The source grid is 1801 x 3601, so the last latitude and longitude chunks
    are only 1 cell wide. Chunk boundaries are read from the store's actual
    (dask-reported) chunk sizes, not a hardcoded nominal size.
  - **All-NaN (e.g. all-ocean) chunks/sub-tiles are skipped.** Before loading a
    chunk's full time series, one cheap single-timestep read across the whole
    chunk footprint is used to detect fully-masked regions. The output store's
    fill value is set to NaN, so unwritten (skipped) regions read back as NaN.
  - **Worker count is calibrated from a real measurement, not a guess.** Before
    launching the full pool, one sub-tile is processed alone in an isolated
    subprocess to measure real peak memory (`--calibrate`, on by default).

Time coverage: the ERA5-Land daily aggregate stores begin on 1970-01-01 and end
on 2025-12-31. `load_inputs` refuses to run if the requested `START_YEAR` is
not covered, rather than silently producing a shorter record.

Units: all inputs are converted to what `cffwis_indices` expects:
  - tas: K (as stored).
  - pr: m/day -> mm/day (x1000). Tiny negative round-off in the ERA5-Land
    accumulations is clipped to zero first.
  - hurs: % (as stored).
  - sfcWind: m/s (as stored).

Calendar handling: inputs are opened with `cftime`-aware decoding so `xclim`
handles calendar lookups correctly. ERA5 is proleptic Gregorian.

xclim indicator & parameters:
  - `xclim.indicators.atmos.cffwis_indices`.
  - `season_method="WF93"` (temperature-only season tracking, since there's no
    snow data).
  - `overwintering=True` (carries Drought Code memory year to year).
  - `dry_start="CFS"` (spring Duff Moisture Code adjustment from pre-season dry
    days).
  - `ffmc0=None`, `dc0=None` (defaults); `dmc0=DMC_START_DEFAULT` (an explicit
    finite seed -- see `DMC_START_DEFAULT`'s comment).

Usage:
    python compute_fwi_era5_land.py
    python compute_fwi_era5_land.py --subset 45.0 -110.0 20
    python compute_fwi_era5_land.py --n-workers 4 --no-calibrate
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import logging
import multiprocessing
import os
import resource
import time
import warnings

# Silence known-benign, high-frequency warnings *before* importing xclim/xarray
# below -- some of these (the matplotlib one) are raised at import time itself.
# Each of these is otherwise emitted anew in every worker process, since the
# "spawn" start method re-runs this module's imports from scratch:
#   - cf_xarray/xclim's own "matplotlib support" import-time warning.
#   - xclim's per-call CF metadata checks (missing cell_methods/standard_name
#     attrs on the input variables) -- known and accepted.
#   - zarr's "consolidated metadata isn't part of the v3 spec yet" notice,
#     expected here since the store is deliberately left unconsolidated
#     during region writes and consolidated once at the end.
warnings.filterwarnings(
    "ignore", message="Import.*unavailable to set up matplotlib support"
)
warnings.filterwarnings("ignore", module="xclim.core.cfchecks")
warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")

import fsspec
import numpy as np
import psutil
import xarray as xr
import xclim
import zarr
from xclim.core.units import convert_units_to
from xclim.indicators.atmos import cffwis_indices

# --------------------------------------------------------------------------------------
# Constants (tune here; nothing below this block should need editing for normal use)
# --------------------------------------------------------------------------------------

BASE_PATH = "gs://clim_data_reg_useast1/era5_land/daily_aggregates"
OUTPUT_ZARR_PATH = "gs://clim_data_reg_useast1/era5_land/daily_aggregates/fwi_vars.zarr"

# Output time range (inclusive, whole years).
START_YEAR = 1970
END_YEAR = 2020

# xclim input name -> (store name under BASE_PATH, data variable inside the store,
# units of the stored values, as confirmed by inspecting sampled values).
ERA5_INPUTS = {
    "tas": ("temperature_2m", "temperature_2m", "K"),
    "pr": ("total_precipitation_sum", "total_precipitation_sum", "m/day"),
    "hurs": ("relative_humidity", "relative_humidity", "%"),
    "sfcWind": ("wind_speed_10m", "wind_speed", "m/s"),
}

# ERA5-Land's native dimension names -> the names xclim/cf-style code expects.
DIM_RENAME = {"y": "latitude", "x": "longitude"}

# Explicit starting seed for the Duff Moisture Code, matching xclim's own internal
# `dmc_start` default. Passed explicitly (instead of leaving `dmc0=None`, i.e. NaN)
# to work around a real bug in xclim's `dry_start="CFS"` pre-season DMC accumulator:
# a NaN seed never resolves if the record's first pre-season days are all dry, and
# DMC's recursion then propagates NaN through the rest of the record.
DMC_START_DEFAULT = 6.0

# Fraction of *available* system memory we allow ourselves to use across all
# concurrently-running worker processes. Kept below 0.8 to leave headroom for
# transient allocations (GCS/zarr read buffers, OS page cache pressure) that the
# single-sub-tile calibration measurement does not capture.
SAFETY_FRACTION = 0.7

# Conservative multiplier applied to a single input variable's raw sub-tile
# footprint. Only a *fallback* used when a measured per-sub-tile footprint isn't
# available (see `measure_subtile_memory` / `--calibrate`) -- an unverified guess.
OVERHEAD_FACTOR = 7.0

# Sub-tile edge length used for the actual load -> compute -> write unit of work.
# Independent of the input/output stores' on-disk chunk size (120) -- see module docstring.
DEFAULT_SUBTILE_SIZE = 40

# The main process opens GCS-backed Zarr stores (via gcsfs/google-auth, which
# pull in gRPC) before any worker pool is created. Plain fork()-ing a new
# process after that inherits gRPC's internal thread/state in a way it
# explicitly doesn't support. Using the "spawn" start method gives each worker a
# clean process instead.
MP_CONTEXT = multiprocessing.get_context("spawn")

logger = logging.getLogger("compute_fwi_era5_land")
logger.setLevel(logging.INFO)
if not logger.handlers:
    # Configured on this named logger with `propagate = False`, rather than via
    # `logging.basicConfig()`: grpc/absl-py can attach a root handler as a side
    # effect of being imported, which silently swallows `basicConfig()`.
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
# Loading & preparing inputs
# --------------------------------------------------------------------------------------


def input_zarr_path(store_name: str) -> str:
    return f"{BASE_PATH}/{store_name}.zarr"


def open_zarr_dataset(path: str, **kwargs) -> xr.Dataset:
    """Open a Zarr store, trying consolidated metadata first (fast) and
    falling back to unconsolidated metadata if not found."""
    for consolidated in (True, False):
        try:
            return xr.open_zarr(path, consolidated=consolidated, **kwargs)
        except Exception:
            if not consolidated:
                raise


def load_inputs(
    subset: tuple[float, float, float] | None = None,
    quiet: bool = False,
) -> tuple[xr.Dataset, dict[str, int]]:
    """Open, align, time-slice, and unit-convert the 4 ERA5-Land input variables.

    Returns the merged dataset plus a dict of the *storage* chunk sizes used by the
    input stores, keyed by dimension name (`latitude`, `longitude`, `time`).

    Only Zarr metadata is opened lazily (dask-backed); no data is read from GCS
    until something downstream calls `.load()`/`.compute()`.

    Pass `quiet=True` to log per-call details at DEBUG rather than INFO -- used by
    every worker process and the calibration subprocess.
    """
    log = logger.debug if quiet else logger.info

    per_var_ds = {}
    input_chunks: dict[str, int] | None = None
    for xname, (store_name, data_var, units) in ERA5_INPUTS.items():
        path = input_zarr_path(store_name)
        log("Opening %s (%s) from %s", xname, data_var, path)
        ds = open_zarr_dataset(
            path,
            decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        )
        ds = ds[[data_var]].rename({data_var: xname, **DIM_RENAME})

        # Storage chunking of the output should match the inputs; read it off the
        # first variable (all stores share the same chunking scheme).
        if input_chunks is None:
            raw = ds[xname]
            input_chunks = {
                DIM_RENAME.get(d, d): c
                for d, c in zip(raw.dims, raw.encoding["chunks"])
            }
            log("Detected input storage chunks: %s", input_chunks)

        time_index = ds.indexes["time"]
        if time_index[0].year > START_YEAR or time_index[-1].year < END_YEAR:
            raise RuntimeError(
                f"{store_name}.zarr covers {time_index[0].date()} to "
                f"{time_index[-1].date()}, which does not span the requested "
                f"{START_YEAR}-{END_YEAR} period. ERA5-Land daily aggregates start "
                f"in {time_index[0].year}; the {START_YEAR}-{time_index[0].year - 1} "
                "period is not in the input stores. Change START_YEAR or source the "
                "missing years elsewhere."
            )
        ds = ds.sel(time=slice(f"{START_YEAR}-01-01", f"{END_YEAR}-12-31"))

        ds[xname].attrs["units"] = units
        per_var_ds[xname] = ds

    ds = xr.merge(per_var_ds.values(), join="exact")

    # ERA5-Land precipitation is a daily accumulation in metres; tiny negative
    # round-off values (down to about -3e-8 m) occur in the source and are clipped.
    # Units are converted to mm/day, which `cffwis_indices` expects. This is a pure
    # length/time rescaling, so no "hydro" context is needed.
    ds["pr"] = convert_units_to(ds["pr"].clip(min=0), "mm/day")

    ds["latitude"].attrs["units"] = "degrees_north"
    ds["longitude"].attrs["units"] = "degrees_east"

    if subset is not None:
        lat0, lon0, n_cells = subset
        n_cells = int(n_cells)
        lat_idx = ds.indexes["latitude"].get_indexer([lat0], method="nearest")[0]
        lon_idx = ds.indexes["longitude"].get_indexer([lon0], method="nearest")[0]
        lat_slice = slice(max(lat_idx - n_cells, 0), lat_idx + n_cells + 1)
        lon_slice = slice(max(lon_idx - n_cells, 0), lon_idx + n_cells + 1)
        ds = ds.isel(latitude=lat_slice, longitude=lon_slice)
        log(
            "Subset active: window of %d x %d grid cells centered near (%.3f, %.3f) "
            "-> actual center (%.3f, %.3f)",
            ds.sizes["latitude"],
            ds.sizes["longitude"],
            lat0,
            lon0,
            float(ds["latitude"].values[len(ds["latitude"]) // 2]),
            float(ds["longitude"].values[len(ds["longitude"]) // 2]),
        )

    log(
        "Merged dataset: dims=%s, calendar=%s, dtype=%s",
        dict(ds.sizes),
        type(ds.indexes["time"]).__name__,
        ds["tas"].dtype,
    )
    return ds, input_chunks


# --------------------------------------------------------------------------------------
# Resource-aware parallelism
# --------------------------------------------------------------------------------------


def estimate_max_workers(
    subtile_size: int,
    n_time: int,
    dtype_size: int = 4,
    overhead_factor: float = OVERHEAD_FACTOR,
    safety_fraction: float = SAFETY_FRACTION,
    measured_bytes_per_subtile: int | None = None,
) -> int:
    """Estimate the maximum number of concurrent worker processes that can run
    without exceeding available memory, for a fixed sub-tile size.

    Pass `measured_bytes_per_subtile` (from `measure_subtile_memory`) to size
    workers from a real, empirical per-sub-tile memory footprint instead of the
    analytic `overhead_factor` guess.
    """
    available_bytes = psutil.virtual_memory().available
    memory_limit_bytes = safety_fraction * available_bytes
    if measured_bytes_per_subtile is not None:
        bytes_per_task = measured_bytes_per_subtile
        source = "measured"
    else:
        bytes_per_task = subtile_size**2 * n_time * dtype_size * overhead_factor
        source = "analytic (unverified overhead_factor guess)"
    max_by_memory = int(memory_limit_bytes // bytes_per_task)
    cpu_count = os.cpu_count() or 1
    n_workers = max(1, min(cpu_count, max_by_memory))

    logger.info(
        "estimate_max_workers [%s]: subtile_size=%d, n_time=%d -> ~%.2f GB/sub-tile; "
        "memory budget %.2f GB (%.0f%% of %.2f GB available); cpu_count=%d -> n_workers=%d",
        source,
        subtile_size,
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
            "Estimated memory per sub-tile (%.2f GB) exceeds the memory budget (%.2f GB) "
            "even for a single worker. Consider passing a smaller --subtile_size.",
            bytes_per_task / 1e9,
            memory_limit_bytes / 1e9,
        )
    return n_workers


# --------------------------------------------------------------------------------------
# FWI computation
# --------------------------------------------------------------------------------------


def _run_cffwis(ds: xr.Dataset) -> xr.Dataset:
    """Run `cffwis_indices` on `ds` and assemble the standard 6-variable output
    Dataset with attrs.

    Works identically whether `ds`'s variables are Dask-backed (lazy graph --
    used only to build the output store's metadata-only template) or plain
    numpy arrays (eager -- used per-sub-tile by the real worker processes).
    """
    # The source latitude coordinate has tiny floating-point drift at its extremes,
    # so it can fall just outside +/-90. xclim's day-length lookup tables use strict
    # range checks and raise "Invalid lat specified." for anything outside them.
    # Clipping to just inside +/-90 sidesteps the bug without changing real data.
    lat_safe = ds["latitude"].clip(min=-90 + 1e-6, max=90 - 1e-6)

    # See `DMC_START_DEFAULT`'s comment for why this is passed explicitly.
    dmc0 = xr.full_like(ds["tas"].isel(time=0), DMC_START_DEFAULT)
    dmc0.attrs = {"units": ""}

    # When `ds` is dask-backed, this builds a lazy graph that is never computed
    # (see `build_output_template`). When `ds` is numpy-backed, this runs eagerly.
    dc, dmc, ffmc, isi, bui, fwi = cffwis_indices(
        tas=ds["tas"],
        pr=ds["pr"],
        sfcWind=ds["sfcWind"],
        hurs=ds["hurs"],
        lat=lat_safe,
        season_method="WF93",
        overwintering=True,
        dry_start="CFS",
        ffmc0=None,
        dmc0=dmc0,
        dc0=None,
    )

    out = xr.Dataset(
        {"dc": dc, "dmc": dmc, "ffmc": ffmc, "isi": isi, "bui": bui, "fwi": fwi}
    )
    # xclim's iterative ufunc moves `time` to the last axis internally; restore the
    # conventional (time, latitude, longitude) order.
    out = out.transpose("time", "latitude", "longitude")
    out.attrs.update(
        {
            "title": "Canadian Fire Weather Index System (CFFWIS) indices",
            "source_dataset": "ERA5-Land daily aggregates (ECMWF/ERA5_LAND/DAILY_AGGR)",
            "period": f"{START_YEAR}-{END_YEAR}",
            "season_method": "WF93",
            "overwintering": "True",
            "dry_start": "CFS",
            "dmc0_start": DMC_START_DEFAULT,
            "spin_up_note": (
                f"The first ~1-2 years of this time series are a spin-up period "
                "during which the moisture codes (FFMC, DMC, DC) stabilize from their default "
                "initial values. Results in this window may be biased and at least the first year "
                "should be discarded before analysis."
            ),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(),
            "xclim_version": xclim.__version__,
        }
    )
    return out


def build_output_template(ds: xr.Dataset) -> xr.Dataset:
    """Build the lazy, Dask-backed FWI output Dataset used *only* to create the
    output store's metadata (shape/dtype/dims/attrs) -- this graph is never computed.

    Only the `time` dimension is rechunked to a single piece here (required by
    `cffwis_indices`'s `apply_ufunc`). Spatial chunking is irrelevant since nothing
    here is ever computed.
    """
    ds = ds.chunk({"time": -1})
    return _run_cffwis(ds)


# --------------------------------------------------------------------------------------
# Output store setup
# --------------------------------------------------------------------------------------


def existing_store_sizes(output_path: str) -> dict[str, int] | None:
    """Return `{dim: size}` for the output store at `output_path` if it
    already exists, else `None`. Tries consolidated metadata first, falling back
    to unconsolidated (e.g. a store left mid-write by a failed run)."""
    try:
        existing = open_zarr_dataset(output_path)
        return dict(existing.sizes)
    except Exception:
        return None


def create_output_store(
    ds_out_template: xr.Dataset,
    output_path: str,
    input_chunks: dict[str, int],
    subset_active: bool,
) -> dict[str, int]:
    """Write only the output Zarr store's metadata and coordinate arrays
    (`compute=False`): data variables stay lazy and unwritten, ready to be filled
    in via region writes.

    Explicitly sets the fill value to NaN: chunks/sub-tiles skipped for being
    all-NaN are never written, and rely on the store's fill value to read back as NaN.
    """
    storage_chunks = dict(input_chunks)
    if subset_active:
        storage_chunks = {
            dim: min(size, ds_out_template.sizes[dim])
            for dim, size in storage_chunks.items()
        }

    ds_out_template = ds_out_template.chunk(storage_chunks)
    encoding = {
        var: {
            "chunks": tuple(storage_chunks[d] for d in ds_out_template[var].dims),
            "_FillValue": np.nan,
        }
        for var in ds_out_template.data_vars
    }

    logger.info("Creating output store (metadata only) at %s", output_path)

    ds_out_template.to_zarr(
        output_path, mode="w", compute=False, encoding=encoding, consolidated=False
    )
    return storage_chunks


def consolidate_metadata(output_path: str) -> None:
    """Consolidate Zarr metadata after all region writes complete. Region writes
    don't update `.zmetadata` incrementally, so this is a required final step."""
    mapper = fsspec.get_mapper(output_path)
    zarr.consolidate_metadata(mapper)


# --------------------------------------------------------------------------------------
# Chunk / sub-tile enumeration
# --------------------------------------------------------------------------------------


def _offsets_to_slices(sizes: tuple[int, ...]) -> list[slice]:
    """Convert a tuple of consecutive sizes (e.g. Dask's `chunksizes`, which already
    reports the store's real on-disk chunk boundaries, including a smaller final
    chunk at the edge of the grid) into absolute (start, stop) slices."""
    offset = 0
    slices = []
    for size in sizes:
        slices.append(slice(offset, offset + size))
        offset += size
    return slices


def enumerate_chunks(
    ds: xr.Dataset,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Enumerate every on-disk Zarr chunk of the input stores -- one entry per
    chunk, as plain (start, stop) integer-index tuples for latitude/longitude.
    One chunk is one unit of work for the worker pool (the unit of write-safety)."""
    lat_slices = _offsets_to_slices(ds["tas"].chunksizes["latitude"])
    lon_slices = _offsets_to_slices(ds["tas"].chunksizes["longitude"])
    chunks = [
        ((la.start, la.stop), (lo.start, lo.stop))
        for la in lat_slices
        for lo in lon_slices
    ]
    logger.info(
        "Enumerated %d on-disk chunks (%d lat x %d lon; native chunk sizes "
        "latitude=%s.. longitude=%s..)",
        len(chunks),
        len(lat_slices),
        len(lon_slices),
        ds["tas"].chunksizes["latitude"][:3],
        ds["tas"].chunksizes["longitude"][:3],
    )
    return chunks


def sub_tile_ranges(start: int, stop: int, size: int) -> list[tuple[int, int]]:
    """Split [start, stop) into consecutive pieces of at most `size`. The final
    piece is whatever remains."""
    ranges = []
    pos = start
    while pos < stop:
        ranges.append((pos, min(pos + size, stop)))
        pos += size
    return ranges


# --------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------


# Populated once per worker process by `_worker_init`; used by `_process_chunk`.
_WORKER_DS: xr.Dataset | None = None


def _worker_init(subset: tuple[float, float, float] | None) -> None:
    """`ProcessPoolExecutor` initializer: runs once per worker process, opening the
    merged input dataset's metadata a single time and stashing it in a module-global."""
    global _WORKER_DS
    ds, _ = load_inputs(subset=subset, quiet=True)
    _WORKER_DS = ds


def _write_subtile(lat_slice: slice, lon_slice: slice, output_path: str) -> None:
    block = _WORKER_DS.isel(latitude=lat_slice, longitude=lon_slice).load()
    out_block = _run_cffwis(block)
    # Coordinate values were already written in full when the output store was
    # created. xarray's region-write validation requires every remaining variable
    # to share a dim with the region's dims, so the 1-D `time` coordinate must
    # also be dropped.
    out_block = out_block.drop_vars(["latitude", "longitude", "time"], errors="ignore")
    # NaN inputs (masked cells, pre-fire-season days under WF93) make numba's
    # vectorized ufuncs emit benign "invalid value encountered" RuntimeWarnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered", category=RuntimeWarning
        )
        out_block.to_zarr(
            output_path,
            region={"latitude": lat_slice, "longitude": lon_slice},
            consolidated=False,
        )


def _process_chunk(task: tuple[tuple[int, int], tuple[int, int], int, str]) -> dict:
    """Runs in a worker process (via `_WORKER_DS` set up by `_worker_init`): owns one
    on-disk Zarr chunk for its full lifetime, processing it as a sequence of small
    sub-tiles -- load, compute, write via region write, free, next.

    All-NaN sub-tiles (e.g. entirely ocean) are skipped: a single cheap read across
    the whole chunk's footprint is taken up front and reused to decide, for both the
    whole chunk and each sub-tile, whether there's anything to compute.
    """
    lat_bounds, lon_bounds, subtile_size, output_path = task
    lat_slice = slice(*lat_bounds)
    lon_slice = slice(*lon_bounds)
    t0 = time.time()

    sample = (
        _WORKER_DS["tas"]
        .isel(time=0, latitude=lat_slice, longitude=lon_slice)
        .load()
        .values
    )

    if np.isnan(sample).all():
        return {
            "lat_bounds": lat_bounds,
            "lon_bounds": lon_bounds,
            "elapsed_s": time.time() - t0,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "n_subtiles_total": 0,
            "n_subtiles_processed": 0,
            "n_subtiles_skipped": 0,
            "chunk_skipped": True,
        }

    lat_sub_ranges = sub_tile_ranges(lat_bounds[0], lat_bounds[1], subtile_size)
    lon_sub_ranges = sub_tile_ranges(lon_bounds[0], lon_bounds[1], subtile_size)

    n_processed = 0
    n_skipped = 0
    for sub_lat_start, sub_lat_stop in lat_sub_ranges:
        rel_lat = slice(sub_lat_start - lat_bounds[0], sub_lat_stop - lat_bounds[0])
        for sub_lon_start, sub_lon_stop in lon_sub_ranges:
            rel_lon = slice(sub_lon_start - lon_bounds[0], sub_lon_stop - lon_bounds[0])
            if np.isnan(sample[rel_lat, rel_lon]).all():
                n_skipped += 1
                continue
            _write_subtile(
                slice(sub_lat_start, sub_lat_stop),
                slice(sub_lon_start, sub_lon_stop),
                output_path,
            )
            n_processed += 1

    return {
        "lat_bounds": lat_bounds,
        "lon_bounds": lon_bounds,
        "elapsed_s": time.time() - t0,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "n_subtiles_total": len(lat_sub_ranges) * len(lon_sub_ranges),
        "n_subtiles_processed": n_processed,
        "n_subtiles_skipped": n_skipped,
        "chunk_skipped": False,
    }


def _measure_subtile_worker(
    subset: tuple[float, float, float] | None,
    lat_bounds: tuple[int, int],
    lon_bounds: tuple[int, int],
) -> float:
    """Runs in an isolated, one-shot process: loads inputs, processes a single
    sub-tile end-to-end (load + compute, no write, no NaN-skip check), and returns
    this process's peak RSS in MB -- a real, measured per-sub-tile footprint."""
    ds, _ = load_inputs(subset=subset, quiet=True)
    block = ds.isel(latitude=slice(*lat_bounds), longitude=slice(*lon_bounds)).load()
    _run_cffwis(block)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def measure_subtile_memory(
    lat_bounds: tuple[int, int],
    lon_bounds: tuple[int, int],
    subset: tuple[float, float, float] | None,
) -> int:
    """Calibrate `estimate_max_workers` from a real measurement instead of the
    analytic `OVERHEAD_FACTOR` guess: run exactly one sub-tile, alone, in a fresh
    subprocess, and report its peak memory."""
    logger.info(
        "Calibrating: measuring real memory for one sub-tile (lat=%s, lon=%s)...",
        lat_bounds,
        lon_bounds,
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=MP_CONTEXT
    ) as executor:
        peak_rss_mb = executor.submit(
            _measure_subtile_worker, subset, lat_bounds, lon_bounds
        ).result()
    logger.info(
        "Calibration result: one sub-tile peak RSS = %.2f GB", peak_rss_mb / 1024
    )
    return int(peak_rss_mb * 1024 * 1024)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    ds, input_chunks = load_inputs(subset=args.subset)
    subset_active = args.subset is not None

    template = build_output_template(ds)
    out_path = OUTPUT_ZARR_PATH
    template_sizes = dict(template.sizes)

    if args.replace:
        # --replace unconditionally (re)creates the store, discarding anything
        # already there. This is the only path that can destroy existing data.
        logger.info(
            "--replace given: (re)creating the output store, discarding anything "
            "already there."
        )
        create_output_store(template, out_path, input_chunks, subset_active)
    else:
        existing_sizes = existing_store_sizes(out_path)
        if existing_sizes is None:
            create_output_store(template, out_path, input_chunks, subset_active)
        elif existing_sizes == template_sizes:
            # Same dimensions already present and --replace not given: reprocessing
            # would overwrite finished regions for no benefit, so skip the run.
            logger.info(
                "Output store already exists with matching dimensions %s -- "
                "nothing to do (pass --replace to force a full overwrite).",
                existing_sizes,
            )
            return
        else:
            raise RuntimeError(
                f"Output store already exists at {out_path} with dimensions "
                f"{existing_sizes}, which do not match this run's dimensions "
                f"{template_sizes}. Refusing to overwrite a differently-shaped "
                "store, since that would destructively resize/truncate it. Pass "
                "--replace to overwrite it anyway."
            )

    chunks = enumerate_chunks(ds)
    if not chunks:
        raise RuntimeError("No on-disk chunks were enumerated -- check inputs/subset.")

    if args.n_workers is not None:
        n_workers = args.n_workers
        logger.info("Using explicit --n-workers=%d", n_workers)
    else:
        measured_bytes = None
        if args.calibrate:
            first_chunk_lat, first_chunk_lon = chunks[0]
            first_lat_sub = sub_tile_ranges(*first_chunk_lat, args.subtile_size)[0]
            first_lon_sub = sub_tile_ranges(*first_chunk_lon, args.subtile_size)[0]
            measured_bytes = measure_subtile_memory(
                first_lat_sub, first_lon_sub, args.subset
            )
        n_workers = estimate_max_workers(
            args.subtile_size,
            ds.sizes["time"],
            measured_bytes_per_subtile=measured_bytes,
        )

    logger.info(
        "Processing %d chunks (subtile_size=%d) with n_workers=%d worker processes",
        len(chunks),
        args.subtile_size,
        n_workers,
    )

    n_done = 0
    n_failed = 0
    n_chunks_all_nan = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_worker_init,
        initargs=(args.subset,),
        mp_context=MP_CONTEXT,
    ) as executor:
        futures = {
            executor.submit(
                _process_chunk, (lat_bounds, lon_bounds, args.subtile_size, out_path)
            ): (lat_bounds, lon_bounds)
            for lat_bounds, lon_bounds in chunks
        }
        for future in concurrent.futures.as_completed(futures):
            lat_bounds, lon_bounds = futures[future]
            try:
                result = future.result()
            except Exception:
                n_failed += 1
                logger.exception("Chunk lat=%s lon=%s FAILED", lat_bounds, lon_bounds)
                continue
            n_done += 1
            if result["chunk_skipped"]:
                n_chunks_all_nan += 1
                logger.info(
                    "[%d/%d] chunk lat=%s lon=%s SKIPPED (all-NaN) in %.1f min",
                    n_done,
                    len(chunks),
                    result["lat_bounds"],
                    result["lon_bounds"],
                    result["elapsed_s"] / 60,
                )
            else:
                logger.info(
                    "[%d/%d] chunk lat=%s lon=%s done in %.1f min "
                    "(%d/%d sub-tiles computed, %d skipped as all-NaN; worker peak RSS=%.2f GB)",
                    n_done,
                    len(chunks),
                    result["lat_bounds"],
                    result["lon_bounds"],
                    result["elapsed_s"] / 60,
                    result["n_subtiles_processed"],
                    result["n_subtiles_total"],
                    result["n_subtiles_skipped"],
                    result["peak_rss_mb"] / 1024,
                )

    if n_failed:
        raise RuntimeError(
            f"{n_failed} of {len(chunks)} chunks failed; see log above for details. "
            "Output store is incomplete -- do not treat it as final."
        )

    logger.info("Consolidating output Zarr metadata")
    consolidate_metadata(out_path)
    logger.info(
        "Finished writing (%d/%d chunks; %d fully skipped as all-NaN) in %.1f min total",
        n_done,
        len(chunks),
        n_chunks_all_nan,
        (time.time() - t0) / 60,
    )


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute the Canadian Fire Weather Index System (CFFWIS) indices from "
            "ERA5-Land daily aggregate Zarr stores, one on-disk chunk at a time, in a "
            "bounded pool of worker processes."
        )
    )
    parser.add_argument(
        "--subtile_size",
        type=int,
        default=DEFAULT_SUBTILE_SIZE,
        help=(
            "Sub-tile edge length (applied to both latitude and longitude) used as "
            "the actual load -> compute -> write unit of work within each on-disk "
            f"chunk. Default: {DEFAULT_SUBTILE_SIZE}."
        ),
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="Explicit worker process count, overriding the automatic estimate.",
    )
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Before processing, measure real peak memory for one sub-tile in an "
            "isolated subprocess, and size --n-workers from that measurement. "
            "Ignored if --n-workers is given. Recommended; default: on."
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
            "Force-(re)create the output store and process all chunks, discarding "
            "anything already written at the output path. Without this flag: if a "
            "store exists with matching dimensions the run is skipped; if one exists "
            "with different dimensions (e.g. a --subset test against a full store) "
            "the run refuses to proceed."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
