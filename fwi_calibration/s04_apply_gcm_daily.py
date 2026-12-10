"""Stage 4 for a downscaled GCM: daily probability of intense fire per grid cell.

Python port of the Stage 4 logic in fwi_calibration/04_apply_gcm.R, daily output.

For each day with a valid FWI value in a cell that has static model inputs, P(intense)
is predicted with the Stage 3 LightGBM model, through a lookup table over the model's
fwi intervals (verified against direct predict() on each run). Every other cell-day
(no FWI, off-season, ocean, or cells without static inputs) is NaN.

CALENDAR: the MPI zarr is proleptic_gregorian. The script raises on any other
calendar, so other models need this section edited before they can run.

Inputs in the scratch directory:
  - model/lgbm_booster.txt: lgb.save() of the Stage 3 booster (written once from R)
  - fuel/fuel_fine_mean.tif and fuel/fuel_coarse_mean.tif: the model's two static
    predictors, read with rasterio. A cell has model inputs when both are non-NA.

Parallelism: one task per on-disk spatial chunk (120 x 120) in a process pool. Each task
loops over the store's time chunks, predicts, and writes one region per time chunk, so
every output store chunk is written by exactly one task. Chunks with no usable cells
are skipped and stay NaN.

Usage:
  python s04_apply_gcm_daily.py --model mpi-esm1-2-hr --scenario ssp585
  python s04_apply_gcm_daily.py -m mpi-esm1-2-hr -ssp ssp585 --subset 36.0 -114.0 20 --out /tmp/test.zarr
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import multiprocessing
import os
import time
import warnings
from pathlib import Path

import dask.array as da
import fsspec
import lightgbm as lgb
import numpy as np
import psutil
import rasterio
import xarray as xr
import zarr

warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

SCRATCH_DIR = Path("/mnt/pd-drought-monitor-3/fwi_calibration")
BOOSTER_FILE = SCRATCH_DIR / "model" / "lgbm_booster.txt"
FUEL_DIR = SCRATCH_DIR / "fuel"
FUEL_LAYERS = ["fuel_fine_mean", "fuel_coarse_mean"]
TABLE_FILE = SCRATCH_DIR / "apply" / "prob_table.npy"

DAILY_BASE = "gs://clim_data_reg_useast1/cmip6_downscaled_woodwell/daily"
OUT_VAR = "probability_of_intense_fire"
PREDICTORS = ["fwi", "fuel_fine_mean", "fuel_coarse_mean"]
APPLY_CELLS_PER_BATCH = 20000
SEED = 7319
# Fraction of available memory allowed across worker processes
SAFETY_FRACTION = 0.7
# Rough peak per task: one time chunk (1000 x 120 x 120) in float32 plus float64 and int64 copies
BYTES_PER_WORKER = 1.0e9

logger = logging.getLogger("s04_apply_gcm_daily")


# --------------------------------------------------------------------------------------
# Paths and store helpers
# --------------------------------------------------------------------------------------


def input_zarr_path(model_upper: str, scenario: str) -> str:
    return f"{DAILY_BASE}/fwi_vars/fwi-vars_{model_upper}_ww-isimip_{scenario}_day.zarr"


def output_zarr_path(model_upper: str, scenario: str) -> str:
    return (
        f"{DAILY_BASE}/probability-of-intense-fire/"
        f"probability-of-intense-fire_{model_upper}_ww-isimip_{scenario}_day.zarr"
    )


def open_zarr(path: str, **kwargs) -> xr.Dataset:
    """Open a Zarr store, trying consolidated metadata first and falling back."""
    for consolidated in (True, False):
        try:
            return xr.open_zarr(path, consolidated=consolidated, **kwargs)
        except Exception:
            if not consolidated:
                raise


def output_exists(path: str) -> bool:
    try:
        open_zarr(path)
        return True
    except Exception:
        return False


def subset_slices(lat: np.ndarray, lon: np.ndarray, subset: tuple[float, float, float]):
    """Latitude and longitude slices for a (2*n+1) x (2*n+1) window around the
    grid cell nearest (lat0, lon0)."""
    lat0, lon0, n = subset
    n = int(n)
    i = int(np.abs(lat - lat0).argmin())
    j = int(np.abs(lon - lon0).argmin())
    return slice(max(i - n, 0), i + n + 1), slice(max(j - n, 0), j + n + 1)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


def fwi_thresholds(booster: lgb.Booster) -> np.ndarray:
    """Distinct fwi split thresholds. The model is constant in fwi between them."""
    df = booster.trees_to_dataframe()
    thr = df.loc[df["split_feature"] == "fwi", "threshold"].astype(float)
    return np.sort(thr.unique())


def fwi_representatives(thr: np.ndarray) -> np.ndarray:
    """One fwi value per interval (-inf, t1], (t1, t2], ..., (tm, inf), placed
    strictly inside each interval so float rounding cannot cross a split."""
    return np.concatenate([[thr[0] - 1], (thr[:-1] + thr[1:]) / 2, [thr[-1] + 1]])


def build_table(
    booster: lgb.Booster,
    reps: np.ndarray,
    fuel_fine: np.ndarray,
    fuel_coarse: np.ndarray,
    path: Path,
) -> np.memmap:
    """P(intense) for each valid cell (rows) at each fwi representative (columns).
    Written to a memory-mapped file so worker processes can share it."""
    n_cells = len(fuel_fine)
    n_reps = len(reps)
    table = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float64, shape=(n_cells, n_reps)
    )
    for start in range(0, n_cells, APPLY_CELLS_PER_BATCH):
        stop = min(start + APPLY_CELLS_PER_BATCH, n_cells)
        n = stop - start
        X = np.empty((n * n_reps, 3), dtype=np.float64)
        X[:, 0] = np.tile(reps, n)
        X[:, 1] = np.repeat(fuel_fine[start:stop], n_reps)
        X[:, 2] = np.repeat(fuel_coarse[start:stop], n_reps)
        # Booster models P(not_intense); P(intense) is its complement
        table[start:stop] = (1.0 - booster.predict(X)).reshape(n, n_reps)
    table.flush()
    return table


def lookup_probability(
    vals: np.ndarray, vids: np.ndarray, table: np.ndarray, thr: np.ndarray
) -> np.ndarray:
    """P(intense) for values (days x cells) using the table. Interval index matches
    LightGBM's left-inclusive splits: fwi <= threshold goes left. NaN fwi gives NaN."""
    region = np.searchsorted(thr, vals, side="left")
    prob = table[vids[np.newaxis, :], region]
    return np.where(np.isnan(vals), np.nan, prob)


# --------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------

_W: dict = {}


def _worker_init(
    fwi_path: str,
    lat_slice: slice,
    lon_slice: slice,
    out_path: str,
    table_path: str,
    vid: np.ndarray,
    thr: np.ndarray,
    time_chunk: int,
) -> None:
    _W["fwi"] = open_zarr(fwi_path, chunks={})["fwi"].isel(
        latitude=lat_slice, longitude=lon_slice
    )
    _W["out_path"] = out_path
    _W["table"] = np.load(table_path, mmap_mode="r")
    _W["vid"] = vid
    _W["thr"] = thr
    _W["time_chunk"] = time_chunk


def _process_chunk(bounds: tuple[tuple[int, int], tuple[int, int]]) -> dict:
    (la0, la1), (lo0, lo1) = bounds
    ny, nx = la1 - la0, lo1 - lo0
    t0 = time.time()

    vid_c = _W["vid"][la0:la1, lo0:lo1].ravel()
    cols = np.flatnonzero(vid_c >= 0)
    if len(cols) == 0:
        return {"bounds": bounds, "skipped": True, "n_written": 0, "elapsed_s": time.time() - t0}
    vids = vid_c[cols].astype(np.int64)

    fwi_c = _W["fwi"].isel(latitude=slice(la0, la1), longitude=slice(lo0, lo1))
    n_time = fwi_c.sizes["time"]
    tc = _W["time_chunk"]
    n_written = 0

    for ts in range(0, n_time, tc):
        te = min(ts + tc, n_time)
        vals = (
            fwi_c.isel(time=slice(ts, te))
            .values.reshape(te - ts, -1)[:, cols]
            .astype(np.float64)
        )
        prob = lookup_probability(vals, vids, _W["table"], _W["thr"])
        if np.isnan(prob).all():
            continue

        out = np.full((te - ts, ny * nx), np.nan, dtype=np.float32)
        out[:, cols] = prob
        ds = xr.Dataset(
            {OUT_VAR: (("time", "latitude", "longitude"), out.reshape(te - ts, ny, nx))}
        )
        # Coordinates were written in full when the store was created
        ds.to_zarr(
            _W["out_path"],
            region={
                "time": slice(ts, te),
                "latitude": slice(la0, la1),
                "longitude": slice(lo0, lo1),
            },
            consolidated=False,
        )
        n_written += 1

    return {
        "bounds": bounds,
        "skipped": False,
        "n_written": n_written,
        "elapsed_s": time.time() - t0,
    }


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


def check_lookup(
    fwi_c: xr.DataArray,
    cols: np.ndarray,
    vids: np.ndarray,
    fuel_fine_v: np.ndarray,
    fuel_coarse_v: np.ndarray,
    booster: lgb.Booster,
    table: np.ndarray,
    thr: np.ndarray,
    time_chunk: int,
) -> None:
    """Table lookup equals direct booster prediction on real FWI values."""
    # Sample valid cell-days across the record: some chunks are NaN for early years
    n_time = fwi_c.sizes["time"]
    rng = np.random.default_rng(SEED)
    vals_list, ci_list = [], []
    n_total = 0
    for ts in range(0, n_time, time_chunk):
        te = min(ts + time_chunk, n_time)
        vals = (
            fwi_c.isel(time=slice(ts, te))
            .values.reshape(te - ts, -1)[:, cols]
            .astype(np.float64)
        )
        ok_t, ok_c = np.nonzero(~np.isnan(vals))
        if len(ok_t) == 0:
            continue
        pick = rng.choice(len(ok_t), size=min(1000, len(ok_t)), replace=False)
        vals_list.append(vals[ok_t[pick], ok_c[pick]])
        ci_list.append(ok_c[pick])
        n_total += len(pick)
        if n_total >= 5000:
            break
    if n_total == 0:
        raise RuntimeError("Lookup check found no valid cell-days in this chunk.")
    v = np.concatenate(vals_list)[:5000]
    ci = np.concatenate(ci_list)[:5000]

    X = np.column_stack([v, fuel_fine_v[vids[ci]], fuel_coarse_v[vids[ci]]])
    direct = 1.0 - booster.predict(X)
    region = np.searchsorted(thr, v, side="left")
    table_vals = table[vids[ci], region]
    max_diff = float(np.max(np.abs(direct - table_vals)))
    logger.info(
        "Check: table and direct predict() agree on %d cell-days; max abs difference %.3g",
        len(v),
        max_diff,
    )
    if max_diff > 1e-10:
        raise RuntimeError(f"Lookup table disagrees with direct prediction ({max_diff:.3g}).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Daily P(intense fire) per cell for a GCM, from daily FWI."
    )
    parser.add_argument("--model", "-m", required=True, help="Lowercase model name, e.g. mpi-esm1-2-hr.")
    parser.add_argument("--scenario", "-ssp", required=True, help="Lowercase scenario, e.g. ssp585.")
    parser.add_argument(
        "--out",
        default=None,
        help="Output Zarr path. Defaults to the project's daily probability location.",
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


def read_fuel_layer(name: str, shape: tuple[int, int]) -> np.ndarray:
    """One static fuel layer as float64 (lat x lon), NaN where missing. Checks that
    the raster is on the FWI grid: same shape, north-up, first pixel centre at (-180, 90)."""
    with rasterio.open(FUEL_DIR / f"{name}.tif") as src:
        if (src.height, src.width) != shape:
            raise RuntimeError(f"{name}.tif is {src.height} x {src.width}, expected {shape}.")
        t = src.transform
        if not (
            np.isclose(t.c + t.a / 2, -180.0)
            and np.isclose(t.f + t.e / 2, 90.0)
            and t.e < 0
            and t.b == 0
            and t.d == 0
        ):
            raise RuntimeError(f"{name}.tif is not north-up on the expected grid: {t}")
        arr = src.read(1).astype(np.float64)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
    return arr


def load_static_fuel(
    lat_s: slice, lon_s: slice, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fuel_fine_mean, fuel_coarse_mean, and the valid-cell mask (both non-NA),
    restricted to the given window."""
    fine = read_fuel_layer("fuel_fine_mean", shape)[lat_s, lon_s]
    coarse = read_fuel_layer("fuel_coarse_mean", shape)[lat_s, lon_s]
    valid = np.isfinite(fine) & np.isfinite(coarse)
    return fine, coarse, valid


def run(args: argparse.Namespace) -> None:
    t0 = time.time()
    model_upper = args.model.upper()
    fwi_path = input_zarr_path(model_upper, args.scenario)
    out_path = args.out or output_zarr_path(model_upper, args.scenario)

    if output_exists(out_path):
        logger.info("Output already exists at %s; skipping. Delete it to rebuild.", out_path)
        return

    # Input record and grid
    fwi_full = open_zarr(fwi_path, chunks={})["fwi"]
    calendar = fwi_full["time"].encoding.get("calendar")
    if calendar != "proleptic_gregorian":
        raise RuntimeError(
            f"Input calendar is {calendar!r}; this script assumes proleptic_gregorian (see header)."
        )
    time_vals = fwi_full["time"].values

    lat = fwi_full["latitude"].values
    lon = fwi_full["longitude"].values
    if args.subset is not None:
        lat_s, lon_s = subset_slices(lat, lon, args.subset)
    else:
        lat_s, lon_s = slice(None), slice(None)
    fwi = fwi_full.isel(latitude=lat_s, longitude=lon_s)
    sub_lat = fwi["latitude"].values
    sub_lon = fwi["longitude"].values
    tc = fwi.chunksizes["time"][0]
    ny_b = fwi.chunksizes["latitude"][0]
    nx_b = fwi.chunksizes["longitude"][0]
    logger.info(
        "Input %s: %d days, grid %d x %d, storage chunks (time %d, %d, %d)",
        fwi_path,
        len(time_vals),
        len(sub_lat),
        len(sub_lon),
        tc,
        ny_b,
        nx_b,
    )

    # Static inputs: cells with all model inputs available
    fuel_fine_all, fuel_coarse_all, valid_model = load_static_fuel(
        lat_s, lon_s, (len(lat), len(lon))
    )
    valid_idx = np.flatnonzero(valid_model)
    vid = np.full(valid_model.shape, -1, dtype=np.int32)
    vid.ravel()[valid_idx] = np.arange(len(valid_idx), dtype=np.int32)
    fuel_fine_v = fuel_fine_all.ravel()[valid_idx]
    fuel_coarse_v = fuel_coarse_all.ravel()[valid_idx]
    logger.info("Cells with model inputs: %d", len(valid_idx))

    # Model
    booster = lgb.Booster(model_file=str(BOOSTER_FILE))
    thr = fwi_thresholds(booster)
    reps = fwi_representatives(thr)
    logger.info("fwi intervals: %d", len(reps))

    TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    table = build_table(booster, reps, fuel_fine_v, fuel_coarse_v, TABLE_FILE)
    logger.info("Probability table built: %s", TABLE_FILE)

    # Spatial chunks of the (possibly subset) input
    lat_edges = np.cumsum((0,) + fwi.chunksizes["latitude"])
    lon_edges = np.cumsum((0,) + fwi.chunksizes["longitude"])
    chunk_bounds = [
        (
            (int(lat_edges[i]), int(lat_edges[i + 1])),
            (int(lon_edges[j]), int(lon_edges[j + 1])),
        )
        for i in range(len(lat_edges) - 1)
        for j in range(len(lon_edges) - 1)
    ]

    # Check on the first chunk that has cells with model inputs
    check_bounds = next(
        (
            b
            for b in chunk_bounds
            if (vid[b[0][0] : b[0][1], b[1][0] : b[1][1]] >= 0).any()
        ),
        None,
    )
    if check_bounds is None:
        raise RuntimeError("No chunk contains cells with model inputs; check inputs and subset.")
    (la0, la1), (lo0, lo1) = check_bounds
    vid_chk = vid[la0:la1, lo0:lo1].ravel()
    cols_chk = np.flatnonzero(vid_chk >= 0)
    check_lookup(
        fwi.isel(latitude=slice(la0, la1), longitude=slice(lo0, lo1)),
        cols_chk,
        vid_chk[cols_chk].astype(np.int64),
        fuel_fine_v,
        fuel_coarse_v,
        booster,
        table,
        thr,
        tc,
    )

    # Output store: metadata and coordinates only; data written chunk by chunk
    template = xr.Dataset(
        {
            OUT_VAR: (
                ("time", "latitude", "longitude"),
                da.full(
                    (len(time_vals), len(sub_lat), len(sub_lon)),
                    np.nan,
                    dtype=np.float32,
                    chunks=(tc, ny_b, nx_b),
                ),
            )
        },
        coords={"time": time_vals, "latitude": sub_lat, "longitude": sub_lon},
    )
    template[OUT_VAR].attrs = {
        "long_name": "Probability of intense fire on the day",
        "units": "1",
    }
    template.attrs = {
        "source_model": model_upper,
        "scenario": args.scenario,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    encoding = {
        OUT_VAR: {"chunks": (tc, ny_b, nx_b), "_FillValue": np.nan, "dtype": "float32"},
        "time": {
            k: fwi_full["time"].encoding[k]
            for k in ("units", "calendar", "dtype")
            if k in fwi_full["time"].encoding
        },
    }
    logger.info("Creating output store (metadata only) at %s", out_path)
    template.to_zarr(out_path, mode="w", compute=False, encoding=encoding, consolidated=False)

    # One spatial chunk per task
    n_workers = args.n_workers or default_n_workers()
    logger.info("Processing %d chunks with %d workers", len(chunk_bounds), n_workers)
    n_done = n_skipped = n_failed = 0
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_worker_init,
        initargs=(
            fwi_path,
            lat_s,
            lon_s,
            out_path,
            str(TABLE_FILE),
            vid,
            thr,
            tc,
        ),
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
                "[%d/%d] chunk %s: %s, %d time-chunk regions written, %.1f min",
                n_done,
                len(chunk_bounds),
                bounds,
                "skipped (no model inputs)" if result["skipped"] else "done",
                result["n_written"],
                result["elapsed_s"] / 60,
            )

    if n_failed:
        raise RuntimeError(f"{n_failed} of {len(chunk_bounds)} chunks failed; output is incomplete.")

    zarr.consolidate_metadata(fsspec.get_mapper(out_path))
    logger.info(
        "Finished: %d chunks (%d skipped) in %.1f min",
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
