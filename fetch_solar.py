"""
fetch_solar.py
==============
Downloads real hourly solar irradiance + temperature for Dubai
from NASA POWER (free, no API key needed).

Coordinates: Jebel Ali area — home of DEWA's large desalination plants.
    Latitude:  25.0657 N
    Longitude: 55.1713 E

Parameters fetched:
    ALLSKY_SFC_SW_DWN  — All-sky surface shortwave downward irradiance (W/m²)
    T2M                — Air temperature at 2m height (°C)

Output: solar_dubai_{year}.csv (8760 rows for a full year)

Usage:
    python fetch_solar.py               # fetches 2023 by default
    python fetch_solar.py --year 2022   # fetches a specific year
"""

import sys
import time
import argparse
import requests
import pandas as pd


NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

# Jebel Ali / DEWA desalination zone
LAT = 25.0657
LON = 55.1713


def fetch_dubai_solar(year: int = 2023) -> pd.DataFrame:
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community":  "RE",          # Renewable Energy community
        "longitude":  LON,
        "latitude":   LAT,
        "start":      f"{year}0101",
        "end":        f"{year}1231",
        "format":     "JSON",
        "time-standard": "UTC",
    }

    print(f"[fetch_solar] Contacting NASA POWER for Dubai {year} ...")
    print(f"              Lat={LAT}  Lon={LON}")

    for attempt in range(3):
        try:
            resp = requests.get(NASA_POWER_URL, params=params, timeout=90)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            print(f"  Attempt {attempt+1} failed: {exc}")
            if attempt < 2:
                time.sleep(5)
            else:
                sys.exit("ERROR: Could not reach NASA POWER after 3 attempts.")

    payload = resp.json()
    props   = payload["properties"]["parameter"]

    solar_raw = props["ALLSKY_SFC_SW_DWN"]   # dict  {yyyymmddhh: value}
    temp_raw  = props["T2M"]

    records = []
    for ts_str, irr in solar_raw.items():
        dt  = pd.to_datetime(ts_str, format="%Y%m%d%H")
        tmp = temp_raw.get(ts_str, 28.0)
        records.append({
            "datetime":   dt,
            "solar_wm2":  max(float(irr), 0.0),   # W/m²  — clamp negatives
            "temp_c":     float(tmp),
        })

    df = (
        pd.DataFrame(records)
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    # Derived columns
    peak_irr = df["solar_wm2"].max()
    df["solar_norm"]    = (df["solar_wm2"] / peak_irr).round(6)   # 0–1
    df["hour_of_day"]   = df["datetime"].dt.hour
    df["month"]         = df["datetime"].dt.month
    df["day_of_week"]   = df["datetime"].dt.dayofweek              # 0=Mon

    out_path = f"solar_dubai_{year}.csv"
    df.to_csv(out_path, index=False)

    print(f"\n[fetch_solar] Done.")
    print(f"  Rows saved   : {len(df):,}")
    print(f"  Output file  : {out_path}")
    print(f"  Peak irr.    : {peak_irr:.1f} W/m²")
    print(f"  Date range   : {df['datetime'].iloc[0]} → {df['datetime'].iloc[-1]}")
    print(f"  Max temp     : {df['temp_c'].max():.1f} °C")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NASA POWER solar data for Dubai.")
    parser.add_argument("--year", type=int, default=2023,
                        help="Calendar year to fetch (default: 2023)")
    args = parser.parse_args()
    fetch_dubai_solar(args.year)
