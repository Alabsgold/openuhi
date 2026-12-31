"""Manual hourly air temperatures from Chile's SINCA/MMA (https://sinca.mma.gob.cl/).

Download the temperature series for a station and set ``path`` to the local
semicolon-delimited CSV. No account or network access is needed to read the file.
The assumed clock is fixed UTC-04:00, including in summer. Only use temperature
exports in degrees Celsius. Other SINCA measurements may share the same layout.
"""

from __future__ import annotations

import datetime as dt
from io import StringIO
from pathlib import Path

import geopandas as gpd
import pandas as pd

from openuhi.connectors.base import StationConnector, clip_bbox, register

SINCA_TIME = dt.timezone(dt.timedelta(hours=-4))


def _numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values.str.strip().str.replace(",", ".", regex=False), errors="coerce")


def parse_sinca_csv(
    text: str,
    *,
    station_id: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    temperature_column: str | None = None,
) -> pd.DataFrame:
    """Parse an hourly export, keeping station codes and leading zeros intact."""
    df = pd.read_csv(StringIO(text), sep=";", dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(
        columns={
            "fecha (yymmdd)": "fecha",
            "hora (hhmm)": "hora",
            "latitud": "lat",
            "longitud": "lon",
            "nombre": "name",
        }
    )
    if not {"fecha", "hora"} <= set(df):
        raise ValueError("SINCA requires FECHA (YYMMDD) and HORA (HHMM) columns")

    if not df.columns.is_unique:
        raise ValueError("SINCA column names must be unique")

    if temperature_column is not None:
        column = temperature_column.strip().lower()
    else:
        labels = ("temperatura", "temperatura (°c)", "temperatura del aire", "temp", "air_temp_c")
        column = next((label for label in labels if label in df), None)
        # The hourly meteorological export can have an unnamed third column.
        if column is None and list(df.columns[:3]) in (
            ["fecha", "hora", "unnamed: 2"],
            ["fecha", "hora", ""],
        ):
            column = df.columns[2]
    if column is None or column not in df:
        raise ValueError("Set temperature_column to the SINCA air temperature header in °C")

    if station_id is not None:
        station_id = str(station_id).strip()
    if not {"lat", "lon"} <= set(df):
        if not station_id or lat is None or lon is None:
            raise ValueError(
                "SINCA files without coordinates require station_id, lat and lon in options"
            )
        if "station_id" in df and not df["station_id"].str.strip().eq(station_id).all():
            raise ValueError("SINCA station_id does not match the station in options")
        df["lat"], df["lon"] = str(lat), str(lon)
    if "station_id" not in df:
        if not station_id:
            raise ValueError("SINCA requires station_id in the CSV or options")
        df["station_id"] = station_id
    df["station_id"] = df["station_id"].str.strip()
    names = df.get("name", df["station_id"]).str.strip()
    df["name"] = names.where(names.ne(""), df["station_id"])

    date = df["fecha"].str.strip()
    hour = df["hora"].str.strip()
    stamp = date.where(date.str.fullmatch(r"\d{6}")) + hour.where(hour.str.fullmatch(r"\d{4}"))
    local = pd.to_datetime(stamp, format="%y%m%d%H%M", errors="coerce")
    df["time"] = local.dt.tz_localize(SINCA_TIME).dt.tz_convert("UTC")
    df["air_temp_c"] = _numbers(df[column])
    df["lat"] = _numbers(df["lat"])
    df["lon"] = _numbers(df["lon"])
    # Exclude missing-value codes such as -999 and -9999, as well as non-finite values.
    valid = (
        df["station_id"].ne("")
        & df["time"].notna()
        & df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
        & df["air_temp_c"].abs().lt(999)
    )
    return df.loc[valid, ["station_id", "name", "lat", "lon", "time", "air_temp_c"]]


@register("sinca")
class SINCAConnector(StationConnector):
    """Read a local SINCA air temperature export."""

    description = "SINCA/MMA (Chile), hourly air temperature from a local CSV"

    def fetch(self, bbox, start: dt.date, end: dt.date) -> gpd.GeoDataFrame:
        path = self.options.get("path")
        if not path:
            raise ValueError("SINCA requires the path to a local temperature CSV")
        raw = Path(path).read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        df = parse_sinca_csv(
            text,
            station_id=self.options.get("station_id"),
            lat=self.options.get("lat"),
            lon=self.options.get("lon"),
            temperature_column=self.options.get("temperature_column"),
        )
        gdf = self.to_standard(df)
        days = gdf["time"].dt.date
        return clip_bbox(gdf[days.between(start, end)], bbox).reset_index(drop=True)
