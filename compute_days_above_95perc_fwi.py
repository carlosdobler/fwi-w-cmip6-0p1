"""Compute annual "wildfire danger days" -- the number of days per year on
which the Canadian Fire Weather Index (FWI) exceeds the 95th percentile of a
user-specified baseline period -- from the FWI Zarr store produced by
`compute_fwi.py`, and write the result to a new Zarr store.

Input (single Zarr store, only the `fwi` variable is used):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily/fwi_vars/fwi-vars_{MODEL}_ww-isimip_{scenario}_day.zarr

Output (single Zarr store):
    gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/annual_aggregates/days-above-95perc-fwi/days-above-95perc-fwi-bl-{baseline_start}-{baseline_end}_{MODEL}_ww-isimip_{scenario}_yr.zarr
    data variables:
      - p95_fwi (latitude, longitude): the baseline 95th-percentile
        threshold itself, kept alongside the counts for provenance.
      - days_above_p95_fwi (year, latitude, longitude): count of days in
        that year where fwi > p95_fwi.
    chunked spatially the same as the input store (e.g. 120 x 120), and 10
    years per chunk along `year`.

--------------------------------------------------------------------------------
Why this uses an explicit worker pool instead of one big lazy Dask graph
--------------------------------------------------------------------------------
An earlier version of this script expressed the whole computation as one
large lazy `xarray`/Dask graph and computed it in a single
`ds_out.to_zarr(..., compute=True)` call under a `dask.distributed`
`LocalCluster`. In practice that architecture didn't work well at global
scale: the source `fwi` store has ~25,000 on-disk chunks (16 lat x 31 lon x
51 time), and the required `.chunk({"time": -1})` rechunk for the exact
percentile calculation doesn't compose cleanly with the very differently
chunked `groupby("time.year")` reduction -- the resulting graph had far too
many tasks (likely 50,000-100,000+) for Dask's general-purpose scheduler to
plan and execute efficiently, and real runs either hung for hours with no
visible progress (graph construction/optimization overhead) or thrashed
under memory pressure (frequent pause/resume cycling).

This version instead mirrors `compute_fwi.py`'s proven design: per-pixel FWI
extremes and annual sums have *no* spatial coupling between neighboring
cells (a percentile and a sum over one pixel's own time series don't depend
on any other pixel), so the whole computation is embarrassingly parallel
across space. It's driven by an explicit, bounded pool of worker
*processes* -- one process per on-disk Zarr chunk of the input store at a
time -- rather than by Dask's automatic graph scheduling:

  - **One task per on-disk chunk, sub-tiled internally, processed
    sequentially.** Computing an *exact* percentile still requires a
    pixel's entire baseline-window time series in memory at once (there's
    no way around that for an exact, non-associative reduction like a
    quantile). Loading a *whole* on-disk chunk's full time series (e.g. 120
    x 120 cells x 139 years) at once would need hundreds of MB to a few GB
    -- so each worker instead processes one chunk's sub-tiles one at a time
    (e.g. 40 x 40 cells: load full record -> compute threshold and annual
    counts -> write -> free, repeat), keeping peak memory bounded by *one
    sub-tile's* footprint, not the whole chunk's. A single worker owns an
    entire chunk for its full lifetime, so all writes into that chunk's
    underlying Zarr chunk file are serialized -- no two worker processes
    ever write to the same chunk file concurrently.
  - **Both the threshold and the annual counts are computed eagerly, with
    plain numpy, once a sub-tile's full record is loaded** -- not through
    further Dask laziness. `np.nanquantile` over the baseline slice gives
    the threshold; comparing the full loaded record against it and summing
    per calendar year (via a small Python loop over years, each a single
    vectorized `np.nansum`) gives the annual counts. This avoids Dask
    scheduling overhead entirely for the actual compute.
  - **All-NaN (e.g. all-ocean) chunks/sub-tiles are skipped, using a land
    mask built from `tas`'s first time step.** `fwi` itself can't be used
    for this the way `compute_fwi.py` uses its own (always-defined) output
    variables: `fwi` is also NaN for any off-season day under
    `season_method="WF93"`, so even a single day of `fwi` could easily land
    off-season everywhere in a chunk even though the chunk is real, valid
    land. `tas` has no such seasonal masking -- only land/water -- so its
    first time step alone (a single, cheap 2-D read, no time dimension at
    all) reliably tells permanently-masked pixels apart from valid land,
    reused for both the whole-chunk and per-sub-tile skip check.
  - **Worker count is calibrated from a real measurement, not a guess.**
    Before launching the full pool, one sub-tile is processed alone in an
    isolated subprocess to measure real peak memory (`--calibrate`, on by
    default), and `n_workers` is sized from that so the true memory ceiling
    (`n_workers x measured bytes-per-sub-tile`) fits available RAM.

--------------------------------------------------------------------------------
NaN handling in the annual counts
--------------------------------------------------------------------------------
A day only counts as an "exceedance" where `fwi` is non-NaN, so off-season
days are excluded from the annual sum, not counted as non-exceedances. Two
distinct situations are told apart:

  - A pixel with a *defined* threshold (i.e. it had at least one in-season
    day somewhere in the baseline window) but a particular *future* year
    with zero in-season days at all (e.g. an unusually cool year under
    `season_method="WF93"`'s season tracker never opening a season): that
    year's count is `0`, a real answer -- "no fire season that year, so
    zero danger days" -- not missing data. `np.nansum` of an all-NaN year
    naturally returns `0` with no special-casing needed.
  - A pixel where the baseline percentile itself is undefined -- either a
    permanently-masked pixel (e.g. water, NaN for its entire 139-year
    record) or, in principle, a land pixel with *zero* in-season days
    across the *entire* baseline window -- has no meaningful threshold to
    compare against at all. `days_above_p95_fwi` is left as `NaN` for
    *every* year at such a pixel (not silently forced to 0): "0 days
    exceeded an undefined threshold" isn't a meaningful statement.

Calendar handling: the input store uses `cftime`-aware decoding, and the
baseline/annual year selection is done via `.dt.year` (works identically for
`noleap`, `360_day`, standard, etc.).

Usage:
    python compute_days_above_95perc_fwi.py --model mpi-esm1-2-hr --scenario ssp585 --baseline_start 1977 --baseline_end 2007
    python compute_days_above_95perc_fwi.py -m mpi-esm1-2-hr -ssp ssp585 -b0 1977 -b1 2007 --subset 45.0 -110.0 20
    python compute_days_above_95perc_fwi.py -m mpi-esm1-2-hr -ssp ssp585 -b0 1977 -b1 2007 --subtile_size 40 --n-workers 4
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

warnings.filterwarnings(
    "ignore", message="Import.*unavailable to set up matplotlib support"
)
warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")

# glibc's malloc frequently doesn't return freed memory to the OS, which
# shows up as apparent "memory leaks" across a long-lived worker process
# handling many sub-tiles in sequence (see
# https://distributed.dask.org/en/latest/worker-memory.html#reducing-rss).
# Set before any process (including this one) allocates significantly, and
# before worker processes are spawned -- spawn copies the parent's
# environment at process-creation time.
os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "0")

import dask.array as da
import fsspec
import numpy as np
import psutil
import xarray as xr
import zarr

# --------------------------------------------------------------------------------------
# Constants (tune here; nothing below this block should need editing for normal use)
# --------------------------------------------------------------------------------------

DAILY_BASE_PATH = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily"
FWI_BASE_PATH = f"{DAILY_BASE_PATH}/fwi_vars"
OUTPUT_BASE_PATH = (
    "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/annual_aggregates/"
    "days-above-95perc-fwi"
)

QUANTILE = 0.95
YEAR_CHUNK_SIZE = 10

# Fraction of *available* system memory allowed across all concurrently
# running worker processes. See `compute_fwi.py`'s identical constant for
# the same rationale (kept a bit below 0.8 since real runs land close to the
# ceiling even with a measured, not guessed, per-sub-tile footprint).
SAFETY_FRACTION = 0.7

# Conservative multiplier applied to a sub-tile's raw (float32) footprint,
# accounting for: the baseline-slice copy (~20-25% of the full record for a
# typical 20-30 year baseline), the same-shape `exceed` array, and the
# annual-sum working arrays all being live at once. Only a *fallback*, used
# when a real, measured per-sub-tile memory footprint isn't available (see
# `measure_subtile_memory` / `--calibrate`, on by default) -- treat it as an
# unverified guess, not a reliable bound on its own.
OVERHEAD_FACTOR = 3.0

# Sub-tile edge length used for the actual load -> compute -> write unit of
# work. Independent of the input/output stores' on-disk chunk size (which is
# typically much larger, e.g. 120) -- see module docstring.
DEFAULT_SUBTILE_SIZE = 40

# See `compute_fwi.py`'s identical constant: GCS auth (gcsfs/google-auth,
# which pulls in gRPC) is initialized in the main process before any worker
# pool exists; plain fork()-ing afterward isn't supported by gRPC. "spawn"
# gives each worker a clean process instead.
MP_CONTEXT = multiprocessing.get_context("spawn")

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


def input_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{FWI_BASE_PATH}/fwi-vars_{model_upper}_ww-isimip_{scenario}_day.zarr"


def tas_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{DAILY_BASE_PATH}/tas/tas_{model_upper}_ww-isimip_{scenario}_day.zarr"


def output_zarr_path(
    model_upper: str, scenario: str, baseline_start: int, baseline_end: int
) -> str:
    return (
        f"{OUTPUT_BASE_PATH}/days-above-95perc-fwi-bl-{baseline_start}-{baseline_end}_"
        f"{model_upper}_ww-isimip_{scenario}_yr.zarr"
    )


# --------------------------------------------------------------------------------------
# Loading input
# --------------------------------------------------------------------------------------


def open_zarr_dataset(path: str, **kwargs) -> xr.Dataset:
    """Open a Zarr store, trying consolidated metadata first (fast) and
    falling back to unconsolidated metadata if not found."""
    for consolidated in (True, False):
        try:
            return xr.open_zarr(path, consolidated=consolidated, **kwargs)
        except Exception:
            if not consolidated:
                raise


def apply_subset(da: xr.DataArray, subset: tuple[float, float, float]) -> xr.DataArray:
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
    quiet: bool = False,
) -> tuple[xr.DataArray, dict[str, int]]:
    """Open the `fwi` variable lazily (Dask-backed metadata only -- no data
    is read from GCS until something downstream calls `.load()`), and
    return it alongside the store's on-disk spatial chunk sizes (read
    dynamically from `fwi`'s encoding, so the output can be chunked
    identically without hardcoding a chunk size).

    Cheap to call once per worker process (see `_worker_init`) as well as
    once in the main process for planning. Pass `quiet=True` to log at
    DEBUG rather than INFO -- used by every worker process, which would
    otherwise each repeat the same handful of lines the main process
    already logged once.
    """
    log = logger.debug if quiet else logger.info
    model_upper = model.upper()
    path = input_zarr_path(model_upper, scenario)
    log("Opening %s", path)
    ds = open_zarr_dataset(
        path,
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        chunks={},
    )
    fwi = ds["fwi"]
    spatial_chunks = {
        "latitude": fwi.encoding["chunks"][fwi.dims.index("latitude")],
        "longitude": fwi.encoding["chunks"][fwi.dims.index("longitude")],
    }
    log("Detected input storage spatial chunks: %s", spatial_chunks)

    if subset is not None:
        fwi = apply_subset(fwi, subset)
        log(
            "Subset active: window of %d x %d grid cells centered near (%.3f, %.3f)",
            fwi.sizes["latitude"],
            fwi.sizes["longitude"],
            subset[0],
            subset[1],
        )

    log(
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
    quiet: bool = False,
) -> xr.DataArray:
    """Build a static (latitude, longitude) land mask from the first time
    step of the `tas` store: `tas` carries no seasonal masking (unlike
    `fwi`, which is also NaN off-season), so wherever `tas` is non-NaN is
    land -- reliably identifying the pixels that should never be skipped in
    this script's output, from a single cheap 2-D read.

    Asserts the `tas` and `fwi` grids share the same lat/lon coordinate
    values (expected, since both are on the same downscaled model grid),
    then snaps the mask's coordinates to `fwi`'s exactly, so later
    `.isel()`/comparisons can't silently misalign from floating-point
    coordinate drift.
    """
    log = logger.debug if quiet else logger.info
    model_upper = model.upper()
    path = tas_zarr_path(model_upper, scenario)
    log("Opening %s (first time step only, for land mask)", path)
    tas = open_zarr_dataset(path, chunks={})["tas"]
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
    land_mask = land_mask.assign_coords(
        latitude=fwi["latitude"], longitude=fwi["longitude"]
    )
    land_mask.name = "land_mask"

    n_land = int(land_mask.sum())
    log("Land mask: %d / %d grid cells are land", n_land, land_mask.size)
    return land_mask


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
    """Estimate the maximum number of concurrent worker processes that can
    run without exceeding available memory, for a fixed sub-tile size.

    Pass `measured_bytes_per_subtile` (from `measure_subtile_memory`) to
    size workers from a real, empirical per-sub-tile memory footprint
    instead of the analytic `overhead_factor` guess -- strongly
    recommended, since that guess has not been independently verified
    against actual memory usage.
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
# Output store setup
# --------------------------------------------------------------------------------------


def build_output_template(
    fwi: xr.DataArray,
    year_min: int,
    year_max: int,
    model: str,
    scenario: str,
    baseline_start: int,
    baseline_end: int,
) -> xr.Dataset:
    """Build a Dask-backed, metadata-only placeholder Dataset -- shape,
    dtype, dims, and coords only. Values are never computed; this exists
    purely so `create_output_store` can initialize the real output Zarr
    store's structure via `to_zarr(compute=False)`."""
    n_lat = fwi.sizes["latitude"]
    n_lon = fwi.sizes["longitude"]
    years = np.arange(year_min, year_max + 1)
    n_years = len(years)

    threshold = xr.DataArray(
        da.empty((n_lat, n_lon), dtype=np.float32, chunks=(n_lat, n_lon)),
        dims=["latitude", "longitude"],
        coords={"latitude": fwi["latitude"], "longitude": fwi["longitude"]},
        name="p95_fwi",
    )
    annual = xr.DataArray(
        da.empty(
            (n_years, n_lat, n_lon), dtype=np.float32, chunks=(n_years, n_lat, n_lon)
        ),
        dims=["year", "latitude", "longitude"],
        coords={
            "year": years,
            "latitude": fwi["latitude"],
            "longitude": fwi["longitude"],
        },
        name="days_above_p95_fwi",
    )
    ds_out = xr.Dataset({"p95_fwi": threshold, "days_above_p95_fwi": annual})
    ds_out["p95_fwi"].attrs = {
        "long_name": f"{QUANTILE * 100:.0f}th percentile of daily FWI over the baseline period",
        "units": "1",
    }
    ds_out["days_above_p95_fwi"].attrs = {
        "long_name": "Number of days per year with FWI above the baseline 95th percentile",
        "units": "days",
    }
    ds_out.attrs = {
        "title": "Wildfire danger days (FWI above baseline 95th percentile)",
        "source_model": model.upper(),
        "scenario": scenario,
        "baseline_start": baseline_start,
        "baseline_end": baseline_end,
        "quantile": QUANTILE,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return ds_out


def create_output_store(
    template: xr.Dataset, output_path: str, spatial_chunks: dict[str, int]
) -> dict[str, int]:
    """Write only the output Zarr store's metadata and coordinate arrays
    (`compute=False`): data variables stay unwritten, ready to be filled in
    chunk-by-chunk (and, within a chunk, sub-tile-by-sub-tile) via region
    writes.

    Explicitly sets the fill value to NaN: sub-tiles skipped entirely for
    being all-NaN (e.g. all-ocean; see `_process_chunk`) are simply never
    written, and rely on the store's fill value -- returned by Zarr for any
    region whose underlying chunk file doesn't exist -- to read back as NaN.
    """
    storage_chunks = {
        "year": min(YEAR_CHUNK_SIZE, template.sizes["year"]),
        "latitude": min(spatial_chunks["latitude"], template.sizes["latitude"]),
        "longitude": min(spatial_chunks["longitude"], template.sizes["longitude"]),
    }
    template = template.chunk(storage_chunks)
    encoding = {
        "p95_fwi": {
            "chunks": (storage_chunks["latitude"], storage_chunks["longitude"]),
            "_FillValue": np.nan,
        },
        "days_above_p95_fwi": {
            "chunks": (
                storage_chunks["year"],
                storage_chunks["latitude"],
                storage_chunks["longitude"],
            ),
            "_FillValue": np.nan,
        },
    }
    logger.info("Creating output store (metadata only) at %s", output_path)
    template.to_zarr(
        output_path, mode="w", compute=False, encoding=encoding, consolidated=False
    )
    return storage_chunks


def existing_store_sizes(output_path: str) -> dict[str, int] | None:
    """Return `{dim: size}` for the output store at `output_path` if it
    already exists, else `None`. Tries consolidated metadata first, falling
    back to unconsolidated (a store left mid-write by a previous failed run
    is never consolidated, but still exists)."""
    try:
        existing = open_zarr_dataset(output_path)
        return dict(existing.sizes)
    except Exception:
        return None


def consolidate_metadata(output_path: str) -> None:
    mapper = fsspec.get_mapper(output_path)
    zarr.consolidate_metadata(mapper)


# --------------------------------------------------------------------------------------
# Chunk / sub-tile enumeration
# --------------------------------------------------------------------------------------


def _offsets_to_slices(sizes: tuple[int, ...]) -> list[slice]:
    """Convert a tuple of consecutive sizes (e.g. Dask's `chunksizes`, which
    already reports the store's real on-disk chunk boundaries -- including a
    smaller final chunk at the edge of the grid) into absolute (start, stop)
    slices."""
    offset = 0
    slices = []
    for size in sizes:
        slices.append(slice(offset, offset + size))
        offset += size
    return slices


def enumerate_chunks(
    fwi: xr.DataArray,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Enumerate every on-disk Zarr chunk of the input store -- one entry
    per chunk, as plain (start, stop) integer-index tuples for
    latitude/longitude. One chunk is exactly one unit of work for the
    worker pool (see module docstring)."""
    lat_slices = _offsets_to_slices(fwi.chunksizes["latitude"])
    lon_slices = _offsets_to_slices(fwi.chunksizes["longitude"])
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
        fwi.chunksizes["latitude"][:3],
        fwi.chunksizes["longitude"][:3],
    )
    return chunks


def sub_tile_ranges(start: int, stop: int, size: int) -> list[tuple[int, int]]:
    """Split [start, stop) into consecutive pieces of at most `size`. The
    final piece is whatever remains (naturally handling chunks smaller than
    `size`, e.g. a trailing chunk at the edge of the grid)."""
    ranges = []
    pos = start
    while pos < stop:
        ranges.append((pos, min(pos + size, stop)))
        pos += size
    return ranges


# --------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------


# Populated once per worker process by `_worker_init`; used by `_process_chunk`
# and `_compute_subtile`.
_WORKER_FWI: xr.DataArray | None = None
_WORKER_LAND_MASK: xr.DataArray | None = None
_WORKER_BASELINE_MASK: np.ndarray | None = None
_WORKER_YEAR_INDEX: np.ndarray | None = None
_WORKER_YEARS_OUT: np.ndarray | None = None


def _worker_init(
    model: str,
    scenario: str,
    subset: tuple[float, float, float] | None,
    baseline_start: int,
    baseline_end: int,
) -> None:
    """`ProcessPoolExecutor` initializer: runs once per worker process,
    opening `fwi`'s metadata a single time, building the (small, fully
    in-memory) `tas`-derived land mask once, and precomputing the small,
    time-axis-only arrays every chunk this worker handles will reuse (which
    calendar day falls in the baseline window, and which output-year index
    each day maps to)."""
    global _WORKER_FWI, _WORKER_LAND_MASK, _WORKER_BASELINE_MASK
    global _WORKER_YEAR_INDEX, _WORKER_YEARS_OUT

    fwi, _ = load_fwi(model, scenario, subset=subset, quiet=True)
    _WORKER_FWI = fwi
    _WORKER_LAND_MASK = load_land_mask(model, scenario, fwi, subset=subset, quiet=True)

    years = fwi["time"].dt.year.values
    _WORKER_BASELINE_MASK = (years >= baseline_start) & (years <= baseline_end)

    year_min, year_max = int(years.min()), int(years.max())
    _WORKER_YEARS_OUT = np.arange(year_min, year_max + 1)
    _WORKER_YEAR_INDEX = years - year_min


def _compute_subtile(
    lat_slice: slice, lon_slice: slice
) -> tuple[np.ndarray, np.ndarray]:
    """Load one sub-tile's *entire* time series eagerly, then compute (with
    plain numpy, no further Dask involvement) the baseline percentile and
    the annual exceedance counts.

    NaN handling: `np.nanquantile` on an all-NaN baseline slice (a
    permanently-masked pixel, or a land pixel with no in-season baseline
    days) correctly returns NaN (a benign "All-NaN slice encountered"
    warning is silenced). `exceed` is set to NaN wherever the raw value is
    NaN (off-season or masked), so `np.nansum` per year naturally returns
    `0` for a year with no in-season days at all (not NaN -- see module
    docstring), and the final `annual[:, isnan(threshold)] = nan` line
    forces NaN for *every* year at a pixel whose threshold itself is
    undefined.
    """
    values = _WORKER_FWI.isel(latitude=lat_slice, longitude=lon_slice).load().values

    baseline_vals = values[_WORKER_BASELINE_MASK]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        threshold = np.nanquantile(baseline_vals, QUANTILE, axis=0, method="linear")
    threshold = threshold.astype(np.float32)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="invalid value encountered", category=RuntimeWarning
        )
        exceed = np.where(
            np.isnan(values),
            np.nan,
            (values > threshold[np.newaxis, :, :]).astype(np.float32),
        )

    n_years = len(_WORKER_YEARS_OUT)
    h, w = threshold.shape
    annual = np.empty((n_years, h, w), dtype=np.float32)
    for yi in range(n_years):
        sel = _WORKER_YEAR_INDEX == yi
        annual[yi] = np.nansum(exceed[sel], axis=0) if sel.any() else np.nan
    annual[:, np.isnan(threshold)] = np.nan

    return threshold, annual


def _write_subtile(
    lat_slice: slice,
    lon_slice: slice,
    threshold_arr: np.ndarray,
    annual_arr: np.ndarray,
    output_path: str,
) -> None:
    lat_coord = _WORKER_FWI["latitude"].isel(latitude=lat_slice).values
    lon_coord = _WORKER_FWI["longitude"].isel(longitude=lon_slice).values
    out = xr.Dataset(
        {
            "p95_fwi": (("latitude", "longitude"), threshold_arr),
            "days_above_p95_fwi": (("year", "latitude", "longitude"), annual_arr),
        },
        coords={
            "latitude": lat_coord,
            "longitude": lon_coord,
            "year": _WORKER_YEARS_OUT,
        },
    )
    # All coordinate values (year, latitude, longitude) were already written
    # in full when the output store was created; xarray's region-write
    # validation additionally requires every remaining variable share at
    # least one dim with the region's dims, so these 1-D coordinates must be
    # dropped, not just excluded from `region`.
    out = out.drop_vars(["latitude", "longitude", "year"], errors="ignore")
    out.to_zarr(
        output_path,
        region={"latitude": lat_slice, "longitude": lon_slice},
        # The store is intentionally left unconsolidated until all chunks
        # are written (see `consolidate_metadata`).
        consolidated=False,
    )


def _process_chunk(task: tuple[tuple[int, int], tuple[int, int], int, str]) -> dict:
    """Runs in a worker process (via `_WORKER_FWI` set up by `_worker_init`):
    owns one on-disk Zarr chunk for its full lifetime, processing it as a
    sequence of small sub-tiles -- load one sub-tile's full time series
    eagerly, compute the threshold and annual counts on it, write both via a
    Zarr region write, free it, then move to the next sub-tile in this same
    chunk.

    Because a single worker handles every sub-tile of a given chunk itself,
    all writes into that chunk's underlying Zarr chunk files are serialized
    -- no two worker processes ever touch the same chunk file concurrently.
    Peak memory is bounded by one sub-tile's footprint, not the whole
    chunk's.

    All-NaN sub-tiles (e.g. entirely ocean) are skipped entirely, using the
    `tas`-derived land mask (`_WORKER_LAND_MASK`, already fully in memory --
    no I/O here at all) to decide, for both the whole chunk and each
    individual sub-tile, whether there's anything to compute.
    """
    lat_bounds, lon_bounds, subtile_size, output_path = task
    lat_slice = slice(*lat_bounds)
    lon_slice = slice(*lon_bounds)
    t0 = time.time()

    land_sample = _WORKER_LAND_MASK.isel(latitude=lat_slice, longitude=lon_slice).values

    if not land_sample.any():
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
            if not land_sample[rel_lat, rel_lon].any():
                n_skipped += 1
                continue
            threshold_arr, annual_arr = _compute_subtile(
                slice(sub_lat_start, sub_lat_stop), slice(sub_lon_start, sub_lon_stop)
            )
            _write_subtile(
                slice(sub_lat_start, sub_lat_stop),
                slice(sub_lon_start, sub_lon_stop),
                threshold_arr,
                annual_arr,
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
    model: str,
    scenario: str,
    subset: tuple[float, float, float] | None,
    baseline_start: int,
    baseline_end: int,
    lat_bounds: tuple[int, int],
    lon_bounds: tuple[int, int],
) -> float:
    """Runs in an isolated, one-shot process: sets up worker state, processes
    a single sub-tile end-to-end (load + compute, no write, no NaN-skip
    check), and returns this process's peak RSS in MB."""
    _worker_init(model, scenario, subset, baseline_start, baseline_end)
    _compute_subtile(slice(*lat_bounds), slice(*lon_bounds))
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def measure_subtile_memory(
    lat_bounds: tuple[int, int],
    lon_bounds: tuple[int, int],
    model: str,
    scenario: str,
    subset: tuple[float, float, float] | None,
    baseline_start: int,
    baseline_end: int,
) -> int:
    """Calibrate `estimate_max_workers` from a real measurement instead of
    the analytic `OVERHEAD_FACTOR` guess: run exactly one sub-tile, alone,
    in a fresh subprocess, and report its peak memory."""
    logger.info(
        "Calibrating: measuring real memory for one sub-tile (lat=%s, lon=%s)...",
        lat_bounds,
        lon_bounds,
    )
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, mp_context=MP_CONTEXT
    ) as executor:
        peak_rss_mb = executor.submit(
            _measure_subtile_worker,
            model,
            scenario,
            subset,
            baseline_start,
            baseline_end,
            lat_bounds,
            lon_bounds,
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
    fwi, spatial_chunks = load_fwi(args.model, args.scenario, subset=args.subset)

    years_all = fwi["time"].dt.year.values
    year_min, year_max = int(years_all.min()), int(years_all.max())
    logger.info("Full record spans years [%d, %d]", year_min, year_max)

    template = build_output_template(
        fwi,
        year_min,
        year_max,
        args.model,
        args.scenario,
        args.baseline_start,
        args.baseline_end,
    )
    out_path = output_zarr_path(
        args.model.upper(), args.scenario, args.baseline_start, args.baseline_end
    )
    template_sizes = dict(template.sizes)

    if args.replace:
        logger.info(
            "--replace given: (re)creating the output store, discarding anything "
            "already there."
        )
        create_output_store(template, out_path, spatial_chunks)
    else:
        existing_sizes = existing_store_sizes(out_path)
        if existing_sizes is None:
            create_output_store(template, out_path, spatial_chunks)
        elif existing_sizes == template_sizes:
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

    chunks = enumerate_chunks(fwi)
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
                first_lat_sub,
                first_lon_sub,
                args.model,
                args.scenario,
                args.subset,
                args.baseline_start,
                args.baseline_end,
            )
        n_workers = estimate_max_workers(
            args.subtile_size,
            fwi.sizes["time"],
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
        initargs=(
            args.model,
            args.scenario,
            args.subset,
            args.baseline_start,
            args.baseline_end,
        ),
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
            "Compute annual counts of days where FWI exceeds the 95th percentile "
            "of a specified baseline period, from a per-day FWI Zarr store, one "
            "on-disk chunk at a time, in a bounded pool of worker processes."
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
        "--subtile_size",
        type=int,
        default=DEFAULT_SUBTILE_SIZE,
        help=(
            "Sub-tile edge length (applied to both latitude and longitude) used as "
            "the actual load -> compute -> write unit of work within each on-disk "
            f"chunk. Independent of the input/output stores' chunk size. Default: "
            f"{DEFAULT_SUBTILE_SIZE}."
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
            "isolated subprocess, and size --n-workers from that measurement rather "
            "than the unverified analytic OVERHEAD_FACTOR guess. Ignored if "
            "--n-workers is given. Recommended; default: on."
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
            "Force-(re)create the output store and process all chunks, even if a "
            "store already exists at the output path -- discarding anything "
            "already written there. Without this flag: if a store already exists "
            "with dimensions matching this run, the run is skipped entirely; if one "
            "exists with *different* dimensions, the run refuses to proceed rather "
            "than silently resizing/truncating it."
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
    # "Finished writing ... min total" log line) has already completed
    # successfully. Exiting the process directly skips that teardown race
    # instead of trying to make it deterministic.
    os._exit(0)
