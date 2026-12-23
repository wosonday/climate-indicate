"""Write two synthetic temperature stations and the climate-indicate configs of the guide.

Usage:
  python make_temperature_example.py EMPTY_FOLDER

No measured data: a seasonal cycle plus random day-to-day changes. DEMO2 is DEMO1
with three errors put in on purpose, for `climate-indicate check`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

INDICES = """\
  - id: txx
  - id: txn
  - id: tnx
  - id: tnn
  - id: dtr
  - id: hot_days
  - id: hot_spell
  - id: tropical_nights
  - id: tx90p
  - id: tx10p
  - id: tn90p
  - id: tn10p
  - id: wsdi
  - id: csdi
  - id: aep_txx
    percent: [5]
  - id: aep_tnn
    percent: [5]
"""


def create_station() -> pd.DataFrame:
    """Return 1981-2014 of daily tmax and tmin for an invented warm, humid place."""
    dates = pd.date_range("1981-01-01", "2014-12-31", name="date")
    rng = np.random.default_rng(7)
    weather = np.zeros(dates.size)
    steps = rng.normal(0, 1.3, dates.size)
    for day in range(1, dates.size):
        weather[day] = 0.75 * weather[day - 1] + steps[day]
    season = -np.cos(2 * np.pi * (dates.day_of_year.to_numpy() - 15) / 365.25)
    mean = 25 + 5 * season + weather
    daily_range = np.clip(8 + 1.5 * season + rng.normal(0, 1.5, dates.size), 2, None)
    table = {"tmax": mean + daily_range / 2, "tmin": mean - daily_range / 2}
    return pd.DataFrame(table, index=dates).round(1)


def add_errors(station: pd.DataFrame) -> pd.DataFrame:
    wrong = station.copy()
    wrong.loc["1995-05-10", "tmax"] = 5.0
    wrong.loc["1988-08-14", "tmin"] = 1.0
    wrong.loc["2003-06-05":"2003-06-07", "tmin"] = wrong["tmax"]
    return wrong


def write_config(folder: Path, name: str, tasmax: str, tasmin: str) -> None:
    text = f"""\
input:
  format: csv
  path: {folder.name}/
  metadata: {folder.name}.csv
  variables:
    tasmax: {{name: {tasmax}, units: degC}}
    tasmin: {{name: {tasmin}, units: degC}}
reference_period: [1981, 2010]
indices:
{INDICES}output: {{path: results_{name}/}}
"""
    (folder.parent / f"{name}.yaml").write_text(text, encoding="utf-8")


def main(folder: Path) -> None:
    stations = folder / "stations"
    stations.mkdir(parents=True)
    clean = create_station()
    clean.to_csv(stations / "DEMO1.csv")
    add_errors(clean).to_csv(stations / "DEMO2.csv")
    metadata = (
        "id,name,lat,lon\nDEMO1,Synthetic,16.0,107.0\nDEMO2,With errors,16.0,107.0\n"
    )
    (folder / "stations.csv").write_text(metadata, encoding="utf-8")
    write_config(stations, "example", "tmax", "tmin")
    write_config(stations, "swapped", "tmin", "tmax")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
