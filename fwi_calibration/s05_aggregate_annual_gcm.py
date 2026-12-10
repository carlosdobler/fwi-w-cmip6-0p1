"""Annual metrics from daily P(intense fire) for a GCM.

Reads the daily probability store written by s04_apply_gcm_daily.py and writes two
annual stores, one value per calendar year per cell:

  intense-fire-days                  number of valid days with probability > 0.1
  mean-probability-of-intense-fire   mean of the valid daily probabilities (day-weighted)

Days with NaN probability (no FWI, off-season, or no model inputs) are not valid and do
not count. The metrics are computed first. Then the land mask (first time step of tas,
non-NaN = land) is applied: ocean cells are NaN, and land cells with no valid days are 0.

Calendar: the input must be proleptic_gregorian. The script raises otherwise, so other
models need this section edited before they can run.

Parallelism: one task per on-disk spatial chunk (120 x 120) in a process pool. Each task
reads the daily store one time chunk at a time, accumulates per-year sums in memory, and
writes one spatial region of both output stores. Chunks with no land are skipped and
stay NaN.

Each output store is checked separately: if one already exists, only the missing store is
written. If both exist, the script does nothing.

Usage:
  python s05_aggregate_annual_gcm.py --model mpi-esm1-2-hr --scenario ssp585
  python s05_aggregate_annual_gcm.py -m mpi-esm1-2-hr -ssp ssp585 --subset 42.0 -120.0 20 --out-dir /tmp/test_annual
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import multiprocessing
import os
import time
from pathlib import Path

import dask.array as da
import fsspec
import numpy as np
import pandas as pd
import psutil
import xarray as xr
import zarr

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

DAILY_BASE = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily"
ANNUAL_BASE = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/annual_aggregates"
PROB_VAR = "probability_of_intense_fire"
THRESHOLD = 0.1
YEAR_CHUNK_SIZE = 10
SAFETY_FRACTION = 0.7
# Rough peak per task: one time chunk (1000 x 120 x 120) in float32 plus float64 and int64 accumulators
BYTES_PER_WORKER = 1.0e9

# metric name (folder and file stem) -> variable name in the store
METRICS = {
    "intense-fire-days": "intense_fire_days",
    "mean-probability-of-intense-fire": "mean_probability_of_intense_fire",
}
METRIC_ATTRS = {
    "intense-fire-days": {
        "long_name": f"Number of valid days per year with probability of intense fire above {THRESHOLD}",
        "units": "days",
    },
    "mean-probability-of-intense-fire": {
        "long_name": "Mean of the valid daily probabilities of intense fire within the year",
        "units": "1",
    },
}

logger = logging.getLogger("s05_aggregate_annual_gcm")


# --------------------------------------------------------------------------------------
# Paths and store helpers
# --------------------------------------------------------------------------------------


def prob_zarr_path(model_upper: str, scenario: str) -> str:
    return (
        f"{DAILY_BASE}/probability-of-intense-fire/"
        f"probability-of-intense-fire_{model_upper}_ww-isimip_{scenario}_day.zarr"
    )


def tas_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{DAILY_BASE}/tas/tas_{model_upper}_ww-isimip_{scenario}_day.zarr"


def output_zarr_path(out_dir: str, metric: str, model_upper: str, scenario: str) -> str:
    return f"{out_dir}/{metric}/{metric}_{model_upper}_ww-isimip_{scenario}_day.zarr"


def open_zarr(path: str, **kwargs) -> xr.Dataset:
    """Open a Zarr store, trying consolidated metadata first and falling back."""
    for consolidated in (True, False):
        try:
            return xr.open_zarr(path, consolidated=consolidated, **kwargs)
        except Exception:
            if not consolidated:
                raise


def store_exists(path: str) -> bool:
    try:
        open_zarr(path)
        return True
    except Exception:
        return False


def subset_slices(lat: np.ndarray, lon: np.ndarray, subset: tuple[float, float, float]):
    """Latitude and longitude slices for a (2*n+1) x (2*n+1) window around the grid
    cell nearest (lat0, lon0)."""
    lat0, lon0, n = subset
    n = int(n)
    i = int(np.abs(lat - lat0).argmin())
    j = int(np.abs(lon - lon0).argmin())
    return slice(max(i - n, 0), i + n + 1), slice(max(j - n, 0), j + n + 1)


# --------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------

_W: dict = {}


def _worker_init(
    prob_path: str,
    lat_slice: slice,
    lon_slice: slice,
    paths: dict[str, str],
    land: np.ndarray,
    year_idx: np.ndarray,
    n_years: int,
    time_chunk: int,
) -> None:
    _W["prob"] = open_zarr(prob_path, chunks={})[PROB_VAR].isel(
        latitude=lat_slice, longitude=lon_slice
    )
    _W["paths"] = paths
    _W["land"] = land
    _W["year_idx"] = year_idx
    _W["n_years"] = n_years
    _W["time_chunk"] = time_chunk


def _process_chunk(bounds: tuple[tuple[int, int], tuple[int, int]]) -> dict:
    (la0, la1), (lo0, lo1) = bounds
    ny, nx = la1 - la0, lo1 - lo0
    t0 = time.time()

    land_c = _W["land"][la0:la1, lo0:lo1]
    if not land_c.any():
        return {"bounds": bounds, "skipped": True, "elapsed_s": time.time() - t0}

    prob = _W["prob"].isel(latitude=slice(la0, la1), longitude=slice(lo0, lo1))
    n_time = prob.sizes["time"]
    tc = _W["time_chunk"]
    n_years = _W["n_years"]
    year_idx = _W["year_idx"]

    days = np.zeros((n_years, ny, nx), dtype=np.int64)
    psum = np.zeros((n_years, ny, nx), dtype=np.float64)
    pcnt = np.zeros((n_years, ny, nx), dtype=np.int64)

    for ts in range(0, n_time, tc):
        te = min(ts + tc, n_time)
        v = prob.isel(time=slice(ts, te)).values
        valid = ~np.isnan(v)
        exceed = v > THRESHOLD  # NaN compares False, so invalid days never count
        vz = np.where(valid, v, 0.0)
        yi = year_idx[ts:te]
        for y in np.unique(yi):
            sel = yi == y
            days[y] += exceed[sel].sum(axis=0)
            psum[y] += vz[sel].sum(axis=0, dtype=np.float64)
            pcnt[y] += valid[sel].sum(axis=0)

    # Calculations first. Land mask applied afterwards: ocean is NaN, and land with no
    # valid days is 0 (days is already 0 there; the mean is set to 0 explicitly).
    mean_raw = np.where(pcnt > 0, psum / np.maximum(pcnt, 1), 0.0)
    land3 = land_c[np.newaxis]
    results = {
        "intense-fire-days": np.where(land3, days, np.nan).astype(np.float32),
        "mean-probability-of-intense-fire": np.where(land3, mean_raw, np.nan).astype(
            np.float32
        ),
    }

    for metric in _W["paths"]:
        arr = results[metric]
        ds = xr.Dataset({METRICS[metric]: (("time", "latitude", "longitude"), arr)})
        ds.to_zarr(
            _W["paths"][metric],
            region={
                "time": slice(0, n_years),
                "latitude": slice(la0, la1),
                "longitude": slice(lo0, lo1),
            },
            consolidated=False,
        )

    return {"bounds": bounds, "skipped": False, "elapsed_s": time.time() - t0}


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def default_n_workers() -> int:
    budget = SAFETY_FRACTION * psutil.virtual_memory().available
    by_memory = int(budget // BYTES_PER_WORKER)
    n = max(1, min(os.cpu_count() or 1, by_memory))
    logger.info(
        "Worker count %d (cpu_count=%d, memory budget %.1f GB at ~%.1f GB per worker)",
        n,
        os.cpu_count() or 1,
        budget / 1e9,
        BYTES_PER_WORKER / 1e9,
    )
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Annual intense-fire days and mean probability per cell from daily probabilities."
    )
    parser.add_argument(
        "--model", "-m", required=True, help="Lowercase model name, e.g. mpi-esm1-2-hr."
    )
    parser.add_argument(
        "--scenario", "-ssp", required=True, help="Lowercase scenario, e.g. ssp585."
    )
    parser.add_argument(
        "--out-dir",
        default=ANNUAL_BASE,
        help="Base folder for the two metric folders. Defaults to the project's annual_aggregates location.",
    )
    parser.add_argument(
        "--subset",
        nargs=3,
        type=float,
        metavar=("LAT", "LON", "N_CELLS"),
        default=None,
        help="Restrict to a (2*N_CELLS+1)^2 window around the nearest cell to (LAT, LON), for tests.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help="Worker processes. Defaults to a memory-based estimate.",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_upper = args.model.upper()
    prob_path = prob_zarr_path(model_upper, args.scenario)
    paths = {
        m: output_zarr_path(args.out_dir, m, model_upper, args.scenario)
        for m in METRICS
    }

    todo = {m: p for m, p in paths.items() if not store_exists(p)}
    for m, p in paths.items():
        if m not in todo:
            logger.info("Exists, not rewritten: %s", p)
    if not todo:
        logger.info(
            "Both output stores already exist; nothing to do. Delete them to rebuild."
        )
        return
    for p in todo.values():
        if not p.startswith("gs://"):
            Path(p).parent.mkdir(parents=True, exist_ok=True)

    # Input: daily probabilities
    prob_full = open_zarr(prob_path, chunks={})[PROB_VAR]
    calendar = prob_full["time"].encoding.get("calendar")
    if calendar != "proleptic_gregorian":
        raise RuntimeError(
            f"Input calendar is {calendar!r}; this script assumes proleptic_gregorian (see header)."
        )
    time_vals = prob_full["time"].values
    years = pd.DatetimeIndex(time_vals).year.values
    years_out = np.unique(years)
    year_idx = np.searchsorted(years_out, years)
    n_years = len(years_out)

    lat = prob_full["latitude"].values
    lon = prob_full["longitude"].values
    if args.subset is not None:
        lat_s, lon_s = subset_slices(lat, lon, args.subset)
    else:
        lat_s, lon_s = slice(None), slice(None)
    prob = prob_full.isel(latitude=lat_s, longitude=lon_s)
    sub_lat = prob["latitude"].values
    sub_lon = prob["longitude"].values
    tc = prob.chunksizes["time"][0]
    ny_b = prob.chunksizes["latitude"][0]
    nx_b = prob.chunksizes["longitude"][0]
    logger.info(
        "Input %s: %d days (%d years), grid %d x %d, storage chunks (time %d, %d, %d)",
        prob_path,
        len(time_vals),
        n_years,
        len(sub_lat),
        len(sub_lon),
        tc,
        ny_b,
        nx_b,
    )

    # Land mask: first time step of tas, non-NaN = land
    tas = open_zarr(tas_zarr_path(model_upper, args.scenario), chunks={})["tas"].isel(
        time=0
    )
    tas = tas.isel(latitude=lat_s, longitude=lon_s)
    if not (
        np.allclose(tas["latitude"].values, sub_lat)
        and np.allclose(tas["longitude"].values, sub_lon)
    ):
        raise RuntimeError("tas and probability grids do not align.")
    land = tas.notnull().compute().values
    logger.info("Land cells in window: %d of %d", int(land.sum()), land.size)

    # Output stores: metadata and coordinates only; data written chunk by chunk
    years_time = pd.to_datetime([f"{y}-01-01" for y in years_out]).values
    coords = {"time": years_time, "latitude": sub_lat, "longitude": sub_lon}
    for metric, path in todo.items():
        var = METRICS[metric]
        yc = min(YEAR_CHUNK_SIZE, n_years)
        template = xr.Dataset(
            {
                var: (
                    ("time", "latitude", "longitude"),
                    da.full(
                        (n_years, len(sub_lat), len(sub_lon)),
                        np.nan,
                        dtype=np.float32,
                        chunks=(yc, ny_b, nx_b),
                    ),
                )
            },
            coords=coords,
        )
        template[var].attrs = METRIC_ATTRS[metric]
        template.attrs = {
            "source_model": model_upper,
            "scenario": args.scenario,
            "source": prob_path,
            "land_mask": "first time step of tas; ocean NaN, land without valid days 0",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        encoding = {
            var: {"chunks": (yc, ny_b, nx_b), "_FillValue": np.nan, "dtype": "float32"},
            "time": {
                "units": f"days since {years_out[0]}-01-01 00:00:00",
                "calendar": "proleptic_gregorian",
                "dtype": "int64",
            },
        }
        logger.info("Creating output store (metadata only) at %s", path)
        template.to_zarr(
            path, mode="w", compute=False, encoding=encoding, consolidated=False
        )

    # Spatial chunks of the (possibly subset) input
    lat_edges = np.cumsum((0,) + prob.chunksizes["latitude"])
    lon_edges = np.cumsum((0,) + prob.chunksizes["longitude"])
    chunk_bounds = [
        (
            (int(lat_edges[i]), int(lat_edges[i + 1])),
            (int(lon_edges[j]), int(lon_edges[j + 1])),
        )
        for i in range(len(lat_edges) - 1)
        for j in range(len(lon_edges) - 1)
    ]

    n_workers = args.n_workers or default_n_workers()
    logger.info("Processing %d chunks with %d workers", len(chunk_bounds), n_workers)
    n_done = n_skipped = n_failed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(prob_path, lat_s, lon_s, todo, land, year_idx, n_years, tc),
    ) as executor:
        futures = {executor.submit(_process_chunk, b): b for b in chunk_bounds}
        for future in concurrent.futures.as_completed(futures):
            bounds = futures[future]
            try:
                result = future.result()
            except Exception:
                n_failed += 1
                logger.exception("Chunk %s FAILED", bounds)
                continue
            n_done += 1
            if result["skipped"]:
                n_skipped += 1
            logger.info(
                "[%d/%d] chunk %s: %s, %.1f min",
                n_done,
                len(chunk_bounds),
                bounds,
                "skipped (no land)" if result["skipped"] else "done",
                result["elapsed_s"] / 60,
            )

    if n_failed:
        raise RuntimeError(
            f"{n_failed} of {len(chunk_bounds)} chunks failed; outputs are incomplete."
        )

    for path in todo.values():
        zarr.consolidate_metadata(fsspec.get_mapper(path))
    logger.info(
        "Finished: %d chunks (%d skipped, no land) in %.1f min",
        n_done,
        n_skipped,
        (time.time() - t0) / 60,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M",
    )
    run(parse_args(argv))


if __name__ == "__main__":
    main()
