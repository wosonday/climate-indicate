# Hướng dẫn sử dụng climate-indicate

`climate-indicate` tính các chỉ số mưa, nhiệt độ, độ ẩm, hạn và dòng chảy từ số liệu **ngày**. Cách dùng chính là gọi từ Python: đưa số liệu vào, gọi hàm, nhận về `xarray.Dataset`. Số liệu vào là bảng pandas, mảng NumPy hoặc xarray, hay tệp CSV, Parquet, NetCDF, Zarr.

| Bạn cần | Đọc |
|---|---|
| Đưa số liệu vào, gọi hàm, lưu kết quả | [python-api.md](python-api.md) |
| Chuẩn bị tệp số liệu, đơn vị, xử lý lỗi số liệu | [input-data-and-conventions.md](input-data-and-conventions.md) |
| Tra công thức, hàm, đơn vị của từng chỉ số | [indices.md](indices.md) |
| Chọn Tmax, Tmin, tìm ngày sai trong số liệu trạm | [../temperature-indices.md](../temperature-indices.md) |
| Chạy với kịch bản biến đổi khí hậu | [../climate-scenarios.md](../climate-scenarios.md) |
| Chạy bằng tệp YAML và dòng lệnh | [yaml-and-cli.md](yaml-and-cli.md) |

## Chạy thử trong vài phút

Cài đặt theo [README.md](../../README.md). Đoạn đầu tạo 32 năm số liệu giả cho hai trạm: mỗi trạm một tệp trong `weather/`, và danh sách trạm `stations.csv`.

```python
from pathlib import Path

import numpy as np
import pandas as pd

days = pd.date_range("1981-01-01", "2012-12-31")
rng = np.random.default_rng(1)
season = 5 * np.sin(2 * np.pi * (days.day_of_year.to_numpy() - 100) / 365.25)
Path("weather").mkdir(exist_ok=True)
for station in ("HUE", "DANANG"):
    mean = 25 + season + rng.normal(0, 1.5, days.size)
    pd.DataFrame(
        {
            "date": days.strftime("%Y-%m-%d"),
            "rain": np.where(rng.random(days.size) < 0.6, 0, rng.gamma(0.8, 15, days.size)).round(1),
            "tmax": (mean + rng.uniform(3, 8, days.size)).round(1),
            "tmin": (mean - rng.uniform(2, 6, days.size)).round(1),
        }
    ).to_csv(f"weather/{station}.csv", index=False)
pd.DataFrame(
    {"id": ["HUE", "DANANG"], "name": ["Huế", "Đà Nẵng"], "lat": [16.43, 16.07], "lon": [107.58, 108.2]}
).to_csv("stations.csv", index=False)
```

Đọc số liệu. Với mỗi biến, ghi tên cột trong tệp và đơn vị của nó:

```python
import climate_indicate as ci

data = ci.read_stations(
    "weather/",
    "stations.csv",
    pr=("rain", "mm d-1"),
    tasmax=("tmax", "degC"),
    tasmin=("tmin", "degC"),
)
print(data)
```

Tính chỉ số, xem dạng bảng và lưu ra tệp:

```python
rx5day = ci.calculate_rx_nday(data["pr"], days=5)
hot_days = ci.calculate_hot_days(data["tasmax"], threshold=35)
spi = ci.calculate_spi(data["pr"], [1, 3], (1981, 2010))

print(rx5day["rx5day"].to_pandas().head())     # years down, stations across
rx5day.to_dataframe().to_csv("rx5day.csv")
spi.to_netcdf("spi.nc")
```

Từ trị số năm, tính trị số theo xác suất năm (AEP):

```python
levels = ci.calculate_aep(rx5day["rx5day"], [5, 10])
print(levels["aep_rx5day"].to_pandas())
```
