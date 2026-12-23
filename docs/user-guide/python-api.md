# Gọi climate-indicate từ Python

[Mục lục](README.md) · [Dòng lệnh](cli.md) · [Số liệu và YAML](input-data-and-conventions.md) · [Chỉ số](indices.md)

Các đoạn mã dưới đây chạy nối tiếp nhau, trong thư mục của ví dụ ở [Mục lục](README.md).

## Chạy cả tệp YAML

```python
import logging
from pathlib import Path

from climate_indicate.runner import run

logging.getLogger("climate_indices").setLevel(logging.WARNING)   # hide the log of the SPI library
manifest = run(Path("config.yaml"))   # same as: climate-indicate run
print(manifest)
```

Nếu đã chạy lệnh `run` trước đó, đổi `output.path` hoặc dọn `results/` trước. Lỗi cấu hình hoặc số liệu là `ValueError`, lỗi tệp là `OSError`.

## Đọc số liệu rồi gọi từng hàm

`read_dataset` trả về một `xarray.Dataset` đã đổi đơn vị và đã kiểm tra. Dùng `with` để đóng tệp khi xong.

```python
from climate_indicate.config import load_config
from climate_indicate.indices.precipitation import calculate_rx_nday
from climate_indicate.indices.temperature import calculate_hot_days
from climate_indicate.readers import read_dataset

config = load_config(Path("config.yaml"))
with read_dataset(config.input) as data:
    data = data.load()
rx7day = calculate_rx_nday(data["pr"], days=7)
hot = calculate_hot_days(data["tasmax"], threshold=37, year_start_month=5)
print(rx7day["rx7day"].sel(station="HUE").values[:3])
print(hot["hot_days"].sel(station="HUE").values[:3])
```

## Dùng mảng có sẵn

Hàm nhận `xarray.DataArray` có chiều `time` theo ngày liên tục và thuộc tính `units` ghi đúng từng ký tự: `mm d-1` (`pr`), `degC` (nhiệt độ, `heat_index_hourly`), `%` (`hurs`), `m3 s-1` (`q`), `kPa` (`vpd_hourly`). Ý nghĩa từng biến: [bảng biến](input-data-and-conventions.md#biến-và-đơn-vị). Các hàm `standardize_*` trong `climate_indicate.quality` đổi đơn vị và kiểm tra giá trị.

```python
import numpy as np
import pandas as pd
import xarray as xr

from climate_indicate.indices.streamflow import calculate_q_lowest
from climate_indicate.quality import standardize_discharge

time = pd.date_range("2001-01-01", "2003-12-31")
flow = xr.DataArray(np.linspace(900.0, 100.0, time.size), {"time": time}, "time")
q = standardize_discharge(flow, "l s-1")     # converted to m3 s-1
q7min = calculate_q_lowest(q, year_start_month=6, days=7)
print(q7min.to_dataframe())
```

- Mỗi hàm trả về một `xarray.Dataset` có cùng tên cột như tệp kết quả, trừ `calculate_monthly_total` trả về một `xarray.DataArray` (mm).
- Mảng dask được giữ ở dạng lười: giá trị vô lý chỉ báo lỗi khi tính.

## Danh sách hàm

`year_start_month` mặc định 1. `reference_period` là một cặp năm, ví dụ `(1981, 2010)`.

| Module `climate_indicate.indices` | Hàm | Tham số sau số liệu |
|---|---|---|
| `precipitation` | `calculate_rx_nday` | `year_start_month`, `days=` |
| | `calculate_prcptot`, `calculate_sdii`, `calculate_cdd`, `calculate_cwd` | `year_start_month` |
| | `calculate_rain_days` | `thresholds`, `year_start_month` |
| | `calculate_heavy_rain` | `reference_period`, `year_start_month`, `percentile=` |
| `temperature` | `calculate_temperature_extreme` | `year_start_month`, `name=` (`txx`, `txn`, `tnx`, `tnn`) |
| | `calculate_dtr` (nhận `tasmin`, `tasmax`) | `year_start_month` |
| | `calculate_hot_days`, `calculate_hot_spell`, `calculate_cold_days`, `calculate_tropical_nights` | `threshold`, `year_start_month` |
| | `calculate_percentile_days` | `reference_period`, `year_start_month`, `name=` (`tx90p`, `tx10p`, `tn90p`, `tn10p`) |
| | `calculate_wsdi`, `calculate_csdi` | `reference_period`, `year_start_month` |
| `humidity` | `calculate_hurs_mean` | |
| | `calculate_vpd` (nhận `tas`, `hurs`) | `vpd_hourly` |
| | `calculate_heat_index` (nhận `tas`, `hurs`) | `threshold`, `year_start_month`, `heat_index_hourly` |
| `drought` | `calculate_monthly_total` | |
| | `calculate_spi`, `calculate_sri` | `scales`, `reference_period` |
| | `calculate_spi_drought`, `calculate_sri_drought` | `scale`, `reference_period`, `year_start_month` |
| `streamflow` | `calculate_q_mean`, `calculate_flashiness`, `calculate_bfi` | `year_start_month` |
| | `calculate_q_highest`, `calculate_q_lowest` | `year_start_month`, `days=` |
| | `calculate_q_exceeded` | `year_start_month`, `percent=` |
| | `calculate_flow_duration` | `exceedance` |
| | `calculate_high_flow`, `calculate_low_flow` | `reference_period`, `exceedance`, `year_start_month` |
| `return_levels` | `calculate_aep` (nhận chuỗi trị số năm) | `percent`, `period`, `is_lowest=` |

`days=`, `percent=`, `percentile=` nhận cả trị số ngoài các `id` có sẵn, như `days=7` ở trên. `calculate_aep` cũng dùng được với chuỗi năm bất kỳ có đơn vị `mm`, `degC` hoặc `m3 s-1`:

```python
from climate_indicate.indices.return_levels import calculate_aep

levels = calculate_aep(rx7day["rx7day"], [5, 10], (1981, 2010))
print(levels["aep_rx7day"].to_pandas())
```
