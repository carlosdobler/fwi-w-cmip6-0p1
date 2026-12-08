"""Minimal sensitivity test of the FWI starting values (FFMC0, DMC0, DC0).

Runs `cffwis_indices` on point (single grid cell) time series from ERA5-Land for a
grid of starting values, and measures how many years it takes for each run's output
to get within a tolerance of a reference run that uses xclim's default starting values.
Results are per-location, per-variable, so the spin-up length can be judged per climate.

Only time series are used (no spatial arrays), so this runs in seconds per location.

Outputs (written to the working directory):
    fwi_seed_sensitivity_annual.csv      annual max absolute difference vs reference
    fwi_seed_sensitivity_convergence.csv first year after which the difference stays
                                         within tolerance, per location/seed/variable

Usage:
    python sensitivity_fwi_seeds.py
"""

from __future__ import annotations

import itertools
import logging
import time
import warnings

warnings.filterwarnings(
    "ignore", message="Import.*unavailable to set up matplotlib support"
)
warnings.filterwarnings("ignore", module="xclim.core.cfchecks")

import numpy as np
import pandas as pd
import xarray as xr
from xclim.indicators.atmos import cffwis_indices

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

BASE_PATH = "gs://clim_data_reg_useast1/era5_land/daily_aggregates"

# Full period available in the ERA5-Land daily aggregate stores.
PERIOD = ("1970-01-01", "2000-12-31")

# Three climatically different single grid cells (lat, lon).
LOCATIONS = {
    "tropical_congo": (0.0, 20.0),
    "boreal_siberia": (60.0, 100.0),
    "mediterranean_iberia": (38.5, -5.5),
    "mongolia_steppe": (47.0, 105.0),
}

# Starting-value grids. The reference is xclim's defaults (ffmc_start=85,
# dmc_start=6, dc_start=15); the grid brackets them.
FFMC0_GRID = (80.0, 85.0, 92.0, 97.0)
DMC0_GRID = (6.0, 30.0, 100.0)
DC0_GRID = (15.0, 100.0, 400.0)
REFERENCE = (85.0, 6.0, 15.0)

# Convergence tolerance (absolute, in each index's own units). These are placeholder
# values for judging "washed out"; they are not derived from anything and should be
# agreed on before drawing conclusions from the spin-up length.
TOLERANCE = {"ffmc": 0.5, "dmc": 1.0, "dc": 5.0, "isi": 0.1, "bui": 1.0, "fwi": 0.5}

# Each convergence year is reported at several multiples of TOLERANCE, because the
# year at which the runs "stabilize" depends strongly on how tight the tolerance is.
TOLERANCE_SCALES = (1.0, 0.1, 0.01)

OUTPUT_VARS = ("dc", "dmc", "ffmc", "isi", "bui", "fwi")

# xclim input name -> (store name, data variable inside the store, units of stored values)
ERA5_INPUTS = {
    "tas": ("temperature_2m", "temperature_2m", "K"),
    "pr": ("total_precipitation_sum", "total_precipitation_sum", "m/day"),
    "hurs": ("relative_humidity", "relative_humidity", "%"),
    "sfcWind": ("wind_speed_10m", "wind_speed", "m/s"),
}

logger = logging.getLogger("sensitivity_fwi_seeds")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M")
    )
    logger.addHandler(_handler)
    logger.propagate = False


# --------------------------------------------------------------------------------------
# Loading point time series
# --------------------------------------------------------------------------------------


def open_stores() -> dict[str, xr.DataArray]:
    """Open the four ERA5-Land stores lazily and restrict them to PERIOD."""
    stores = {}
    for xname, (store, data_var, _) in ERA5_INPUTS.items():
        ds = xr.open_zarr(f"{BASE_PATH}/{store}.zarr", consolidated=True)
        stores[xname] = ds[data_var].sel(time=slice(*PERIOD))
    return stores


def load_point(stores: dict[str, xr.DataArray], lat: float, lon: float) -> xr.Dataset:
    """Read one nearest grid cell as an in-memory 1-D (time) Dataset with xclim units."""
    raw = {}
    for xname, da in stores.items():
        raw[xname] = da.sel(y=lat, x=lon, method="nearest").load()

    actual_lat = float(raw["tas"]["y"])
    actual_lon = float(raw["tas"]["x"])
    logger.info(
        "Requested (%.2f, %.2f) -> nearest cell (%.2f, %.2f), %d days",
        lat,
        lon,
        actual_lat,
        actual_lon,
        raw["tas"].sizes["time"],
    )

    # Units: temperature K, RH %, wind m/s are already xclim-ready. ERA5-Land
    # precipitation is a daily total in metres; clip tiny negative round-off, then
    # convert to mm/day (x1000).
    point = xr.Dataset(
        {
            "tas": raw["tas"].drop_vars(["x", "y"]).assign_attrs(units="K"),
            "hurs": raw["hurs"].drop_vars(["x", "y"]).assign_attrs(units="%"),
            "sfcWind": raw["sfcWind"].drop_vars(["x", "y"]).assign_attrs(units="m s-1"),
            "pr": (raw["pr"].clip(min=0) * 1000.0)
            .drop_vars(["x", "y"])
            .assign_attrs(units="mm day-1"),
        }
    )
    point["lat"] = xr.DataArray(actual_lat, attrs={"units": "degrees_north"})
    return point


# --------------------------------------------------------------------------------------
# FWI runs
# --------------------------------------------------------------------------------------


def _seed(value: float) -> xr.DataArray:
    """Scalar starting value, as a 0-d DataArray (same convention as `dmc0` in
    `compute_fwi_era5_land.py`)."""
    return xr.DataArray(float(value), attrs={"units": ""})


def run_cffwis(
    point: xr.Dataset, ffmc0: float, dmc0: float, dc0: float
) -> dict[str, np.ndarray]:
    """Run the same cffwis_indices configuration as compute_fwi_era5_land.py,
    varying only the three starting values."""
    dc, dmc, ffmc, isi, bui, fwi = cffwis_indices(
        tas=point["tas"],
        pr=point["pr"],
        sfcWind=point["sfcWind"],
        hurs=point["hurs"],
        lat=point["lat"],
        season_method="WF93",
        overwintering=True,
        dry_start="CFS",
        ffmc0=_seed(ffmc0),
        dmc0=_seed(dmc0),
        dc0=_seed(dc0),
    )
    return {
        "dc": dc.values,
        "dmc": dmc.values,
        "ffmc": ffmc.values,
        "isi": isi.values,
        "bui": bui.values,
        "fwi": fwi.values,
    }


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def annual_max_abs_diff(
    run: dict[str, np.ndarray], ref: dict[str, np.ndarray], time_index: pd.DatetimeIndex
) -> dict[str, pd.Series]:
    """Per variable, the largest absolute daily difference from the reference in each year."""
    out = {}
    for var in OUTPUT_VARS:
        daily = pd.Series(np.abs(run[var] - ref[var]), index=time_index)
        out[var] = daily.groupby(daily.index.year).max()
    return out


def convergence_year(yearly: pd.Series, tol: float) -> int | None:
    """First year after which every later annual max difference is within `tol`.
    Returns None if the last year is still outside tolerance (not converged)."""
    above = yearly.index[yearly.values > tol]
    if len(above) == 0:
        return int(yearly.index[0])
    if above[-1] == yearly.index[-1]:
        return None
    return int(above[-1]) + 1


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def main() -> None:
    t0 = time.time()
    stores = open_stores()
    combos = [
        c for c in itertools.product(FFMC0_GRID, DMC0_GRID, DC0_GRID) if c != REFERENCE
    ]
    logger.info("%d locations x %d seed combinations", len(LOCATIONS), len(combos))

    annual_rows = []
    conv_rows = []
    for loc_name, (lat, lon) in LOCATIONS.items():
        point = load_point(stores, lat, lon)
        time_index = pd.DatetimeIndex(point["time"].values)
        ref = run_cffwis(point, *REFERENCE)

        for ffmc0, dmc0, dc0 in combos:
            run = run_cffwis(point, ffmc0, dmc0, dc0)
            yearly_all = annual_max_abs_diff(run, ref, time_index)
            for var, yearly in yearly_all.items():
                for year, value in yearly.items():
                    annual_rows.append(
                        {
                            "location": loc_name,
                            "ffmc0": ffmc0,
                            "dmc0": dmc0,
                            "dc0": dc0,
                            "variable": var,
                            "year": year,
                            "max_abs_diff": value,
                        }
                    )
                for scale in TOLERANCE_SCALES:
                    tol_value = TOLERANCE[var] * scale
                    conv_rows.append(
                        {
                            "location": loc_name,
                            "ffmc0": ffmc0,
                            "dmc0": dmc0,
                            "dc0": dc0,
                            "variable": var,
                            "tolerance_scale": scale,
                            "tolerance": tol_value,
                            "converged_year": convergence_year(yearly, tol_value),
                        }
                    )
        logger.info("Finished %s", loc_name)

    annual = pd.DataFrame(annual_rows)
    conv = pd.DataFrame(conv_rows)
    annual.to_csv("fwi_seed_sensitivity_annual.csv", index=False)
    conv.to_csv("fwi_seed_sensitivity_convergence.csv", index=False)

    # Worst case over the seed grid: the spin-up length that would be needed if the
    # true starting values were the most extreme ones tested. A None (not converged
    # within the record) makes the worst case undefined and is reported as such.
    worst = (
        conv.assign(not_converged=conv["converged_year"].isna())
        .groupby(["location", "tolerance_scale", "variable"])
        .agg(
            worst_converged_year=("converged_year", "max"),
            n_not_converged=("not_converged", "sum"),
            n_combos=("converged_year", "size"),
        )
        .reset_index()
    )
    logger.info(
        "Worst-case converged year per location and variable (record starts %s):\n%s",
        PERIOD[0],
        worst.to_string(index=False),
    )
    logger.info("Done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
