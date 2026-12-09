
from pathlib import Path
from datetime import datetime, timezone, timedelta
import os
import time
import traceback
import requests
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray

# ==========================================
# CONFIGURATION
# ==========================================

CWA = "TSA"
MAX_DATA_AGE_DAYS = 3
NODATA = -9999.0

OUTPUT_DIR = Path("output")
OUTPUT_FILE = OUTPUT_DIR / "ERC_TSA_latest.tif"

GRIDMET_URL = (
    "https://thredds.northwestknowledge.net/"
    "thredds/dodsC/MET/erc/"
    "erc_{year}.nc#fillmismatch"
)

ERC_VARIABLE = "energy_release_component-g"

CWA_URL = (
    "https://mapservices.weather.noaa.gov/static/"
    "rest/services/nws_reference_maps/"
    "nws_reference_map/FeatureServer/1/query"
)


# ==========================================
# GET NWS TULSA CWA BOUNDARY
# ==========================================

def get_cwa_boundary():

    params = {
        "where": f"cwa = '{CWA}'",
        "outFields": "*",
        "returnGeometry": "true",
        "outSR": 4326,
        "f": "geojson"
    }

    response = requests.get(
        CWA_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()
    data = response.json()

    if not data.get("features"):
        raise RuntimeError(
            f"No CWA boundary returned for {CWA}"
        )

    cwa = gpd.GeoDataFrame.from_features(
        data["features"],
        crs="EPSG:4326"
    )

    print(f"Retrieved boundary for {CWA}")
    print(f"Bounds: {cwa.total_bounds}")

    return cwa


# ==========================================
# RETRIEVE LATEST ERC DATA
# ==========================================

def get_latest_erc(cwa):

    west, south, east, north = cwa.total_bounds

    # Include surrounding grid cells so that
    # clipping does not truncate boundary pixels.
    padding = 0.1

    now = datetime.now(timezone.utc)

    # gridMET's nominal day ends at 07 UTC.
    latest_day = (
        now - timedelta(hours=7)
    ).date() - timedelta(days=1)

    earliest_day = (
        latest_day - timedelta(days=MAX_DATA_AGE_DAYS)
    )

    errors = []

    # Also check the preceding year's file
    # when running near January 1.
    for year in sorted(
        {latest_day.year, earliest_day.year},
        reverse=True
    ):

        url = GRIDMET_URL.format(year=year)

        try:
            print(f"Connecting to {url}")

            with xr.open_dataset(
                url,
                engine="netcdf4",
                decode_cf=True,
                mask_and_scale=True
            ) as ds:

                if ERC_VARIABLE in ds.data_vars:
                    erc = ds[ERC_VARIABLE]
                else:
                    matches = [
                        name for name in ds.data_vars
                        if "energy_release_component"
                        in name.lower()
                    ]

                    if len(matches) != 1:
                        raise RuntimeError(
                            "Could not identify ERC variable: "
                            f"{list(ds.data_vars)}"
                        )

                    erc = ds[matches[0]]

                time_dim = next(
                    (
                        d for d in ("day", "time")
                        if d in erc.dims
                    ),
                    None
                )

                if time_dim is None:
                    raise RuntimeError(
                        "No time dimension found."
                    )

                # Select the regional bounding box.
                lat = erc["lat"].values
                lon = erc["lon"].values

                lat_indices = np.flatnonzero(
                    (lat >= south - padding) &
                    (lat <= north + padding)
                )

                lon_indices = np.flatnonzero(
                    (lon >= west - padding) &
                    (lon <= east + padding)
                )

                if not len(lat_indices) or not len(lon_indices):
                    raise RuntimeError(
                        "No grid cells intersect CWA."
                    )

                erc = erc.isel(
                    lat=slice(
                        lat_indices[0],
                        lat_indices[-1] + 1
                    ),
                    lon=slice(
                        lon_indices[0],
                        lon_indices[-1] + 1
                    )
                )

                dates = pd.DatetimeIndex(
                    erc[time_dim].values
                )

                # Newest dates first.
                for index in np.argsort(dates)[::-1]:

                    valid_date = dates[index].date()

                    if not (
                        earliest_day <= valid_date <= latest_day
                    ):
                        continue

                    grid = erc.isel(
                        {time_dim: int(index)},
                        drop=True
                    ).load()

                    grid = grid.transpose("lat", "lon")
                    grid = grid.sortby("lon")
                    grid = grid.sortby("lat", ascending=False)

                    # Invalid negative ERC values become missing.
                    grid = grid.where(
                        np.isfinite(grid) & (grid >= 0)
                    )

                   
                    # Explicitly assign spatial dimensions and CRS.
                    grid = grid.rio.set_spatial_dims(
                        x_dim="lon",
                        y_dim="lat",
                        inplace=False
                    )
                    
                    grid = grid.rio.write_crs(
                        "EPSG:4326",
                        inplace=False
                    )
                    
                    grid = grid.rio.write_transform(
                        inplace=False
                    )
                    
                    print(f"Grid CRS: {grid.rio.crs}")
                    print(f"Grid shape before clipping: {grid.shape}")
                    
                    # Clip ERC data to Tulsa CWA.
                    clipped = grid.rio.clip(
                        cwa.geometry.values,
                        crs="EPSG:4326",
                        drop=True,
                        all_touched=False
                    )
                    
                    # Create a separate coverage mask.
                    mask = xr.ones_like(grid, dtype=np.float32)
                    
                    # Explicitly restore spatial metadata.
                    mask = mask.rio.set_spatial_dims(
                        x_dim="lon",
                        y_dim="lat",
                        inplace=False
                    )
                    
                    mask = mask.rio.write_crs(
                        "EPSG:4326",
                        inplace=False
                    )
                    
                    mask = mask.rio.write_transform(
                        inplace=False
                    )
                    
                    mask = mask.rio.write_nodata(
                        np.nan,
                        inplace=False
                    )
                    
                    print(f"Mask CRS: {mask.rio.crs}")
                    
                    # Clip the coverage mask to Tulsa CWA.
                    mask = mask.rio.clip(
                        cwa.geometry.values,
                        crs="EPSG:4326",
                        drop=True,
                        all_touched=False
                    )
                    
                    print(f"Grid shape after clipping: {clipped.shape}")


                    expected = np.isfinite(mask.values)
                    valid = np.isfinite(clipped.values)

                    if expected.sum() == 0:
                        continue

                    coverage = (
                        (expected & valid).sum()
                        / expected.sum()
                    )

                    print(
                        f"{valid_date}: "
                        f"{coverage:.1%} valid coverage"
                    )

                    if coverage < 0.99:
                        print("Incomplete data. Checking earlier date.")
                        continue

                    return clipped, valid_date, url

        except Exception as exc:
            print(f"Data retrieval failed: {exc}")
            traceback.print_exc()
            errors.append(str(exc))

    raise RuntimeError(
        "No recent, sufficiently complete ERC grid found. "
        f"Errors: {errors}"
    )


# ==========================================
# EXPORT GEOTIFF
# ==========================================

def export_geotiff(grid, valid_date, source_url):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Preserve numerical ERC values.
    # Do not convert to a colorized image.
    grid = grid.fillna(NODATA).astype("float32")

    grid.attrs = {}
    grid.encoding = {}

    grid = grid.rio.write_crs("EPSG:4326")
    grid = grid.rio.write_nodata(NODATA)

    temporary_file = OUTPUT_DIR / "ERC_TSA_temp.tif"

    grid.rio.to_raster(
        temporary_file,
        driver="GTiff",
        dtype="float32",
        compress="DEFLATE",
        predictor=3,
        tags={
            "VARIABLE": "Energy Release Component",
            "FUEL_MODEL": "G",
            "VALID_DATE": str(valid_date),
            "SOURCE": "gridMET Climatology Lab",
            "SOURCE_URL": source_url,
            "CWA": CWA,
            "UNITS": "dimensionless",
            "STATUS": "Preliminary"
        }
    )

    os.replace(temporary_file, OUTPUT_FILE)

    valid_values = grid.values[
        grid.values != NODATA
    ]

    print("\nGeoTIFF successfully created.")
    print(f"File: {OUTPUT_FILE}")
    print(f"Valid date: {valid_date}")
    print(f"Minimum ERC: {valid_values.min():.2f}")
    print(f"Maximum ERC: {valid_values.max():.2f}")
    print(f"Mean ERC: {valid_values.mean():.2f}")
    print(f"Valid pixels: {valid_values.size}")
    print(f"File size: {OUTPUT_FILE.stat().st_size / 1024:.1f} KB")


# ==========================================
# MAIN
# ==========================================

def main():

    cwa = get_cwa_boundary()

    # Retry temporary gridMET server failures.
    for attempt in range(3):

        try:
            grid, valid_date, source_url = get_latest_erc(cwa)
            break

        except Exception:

            if attempt == 2:
                raise

            print("Retrying in 30 seconds...")
            time.sleep(30)

    export_geotiff(
        grid,
        valid_date,
        source_url
    )


if __name__ == "__main__":
    main()
