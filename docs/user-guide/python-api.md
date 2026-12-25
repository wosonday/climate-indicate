# Dùng climate-indicate từ Python

[Mục lục](README.md) · [Số liệu](input-data-and-conventions.md) · [Chỉ số](indices.md) · [YAML và dòng lệnh](yaml-and-cli.md)

Các đoạn mã chạy nối tiếp nhau, trong thư mục có số liệu giả của [ví dụ chạy thử](README.md#chạy-thử-trong-vài-phút). Mọi hàm nằm ngay trong `climate_indicate`:

```python
import climate_indicate as ci
```

Lần đầu dùng một hàm mất vài giây, vì khi đó các thư viện khoa học mới được nạp.

## Đưa số liệu vào

| Số liệu của bạn | Hàm |
|---|---|
| Bảng pandas, mảng NumPy hoặc xarray | `prepare(data, "pr", "mm d-1")` |
| Mỗi trạm một tệp CSV hoặc Parquet | `read_stations(folder, stations, pr=("rain", "mm d-1"), ...)` |
| Một tệp CSV hoặc Parquet, mỗi trạm một cột | `read_station_table(path, "q", "m3 s-1", stations=None)` |
| Lưới NetCDF | `read_netcdf(path, tas="t2m", ...)` |
| Lưới Zarr | `read_zarr(path, tas="t2m", ...)` |

Đường nào cũng qua cùng một bước tiền xử lý, và hàm chỉ số chỉ nhận số liệu đã qua bước này:

1. Xếp ngày theo thứ tự và thêm ngày vắng mặt dưới dạng `NaN`. Ngày trùng hoặc số liệu không theo ngày là lỗi.
2. Đổi các mã thiếu ghi trong `missing=`, như `missing=[-99, 9999]`, thành `NaN`.
3. Đổi sang [đơn vị chung](input-data-and-conventions.md#biến-và-đơn-vị).
4. Kiểm tra giá trị. Giá trị vô lý là lỗi, kèm tên trạm và ngày đầu tiên.

`prepare` trả về một biến (`xarray.DataArray`), các hàm đọc tệp trả về nhiều biến (`xarray.Dataset`). Số liệu sai hoặc tệp hỏng là `ValueError`, không có tệp là `OSError`.

### Từ bảng và mảng

```python
import numpy as np
import pandas as pd

hue = pd.read_csv("weather/HUE.csv", index_col="date", parse_dates=True)
danang = pd.read_csv("weather/DANANG.csv", index_col="date", parse_dates=True)

# One station: one column of the table
tasmax = ci.prepare(hue["tmax"], "tasmax", "degC")

# Several stations: a table with one column each
rain = pd.DataFrame({"HUE": hue["rain"], "DANANG": danang["rain"]})
pr = ci.prepare(rain, "pr", "mm d-1", missing=[-99])
print(ci.calculate_rx_nday(pr, days=1)["rx1day"].to_pandas().head())

# NumPy: days on the first axis, listed in time
days = pd.date_range("2001-01-01", "2003-12-31")
flow = np.linspace(900.0, 100.0, days.size)
q = ci.prepare(flow, "q", "l s-1", time=days)  # converted to m3 s-1
```

- **pandas:** chỉ mục (index) của bảng là ngày. Bảng dài, mỗi dòng là một trạm và một ngày, thì xoay trước: `long.pivot(index="date", columns="station", values="rain")`.
- **NumPy:** với nhiều trạm, nên đổi thành bảng pandas để kết quả mang mã trạm.
- **xarray:** chiều thời gian tên là `time` hoặc `valid_time`. Đơn vị lấy từ thuộc tính `units`, chỉ cần ghi khi mảng không có.
- **Số liệu theo giờ:** tính giá trị ngày trước, theo [cách này](../temperature-indices.md#chỉ-có-số-liệu-giờ).
- **Số liệu trên mạng:** mở bằng `xr.open_zarr(url)` hoặc `xr.open_dataset(url)`, rồi đưa từng biến vào `prepare`.

### Từ tệp

```python
data = ci.read_stations(
    "weather/", "stations.csv", pr=("rain", "mm d-1"), tasmax=("tmax", "degC")
)
```

Dạng tệp và ví dụ cho từng loại: [input-data-and-conventions.md](input-data-and-conventions.md).

### Xem ngày đáng ngờ

Với nhiệt độ của trạm, nên xem các ngày đáng ngờ trước khi tính chỉ số. Hàm trả về một bảng pandas và không sửa số liệu; cách đọc bảng: [temperature-indices.md](../temperature-indices.md#6-tìm-ngày-đáng-ngờ-trước-khi-dùng-kết-quả).

```python
doubtful = ci.find_suspicious_days(data)
print(doubtful)
```

## Gọi hàm và lưu kết quả

```python
rx7day = ci.calculate_rx_nday(data["pr"], days=7)
hot = ci.calculate_hot_days(data["tasmax"], threshold=37, year_start_month=5)

print(rx7day["rx7day"].sel(station="HUE").values[:3])
rx7day.to_dataframe().to_csv("rx7day.csv")
hot.to_netcdf("hot_days.nc")
```

- Mỗi hàm trả về một `xarray.Dataset`, trừ `calculate_monthly_total` trả về một `xarray.DataArray` (mm). Tên và nghĩa các cột: [indices.md](indices.md).
- `time` là ngày đầu của năm hoặc tháng. `year_start_month=5` nghĩa là năm tính từ tháng 5.
- Mỗi cột chỉ mang thuộc tính `units`, và `grid_mapping` nếu mảng có kèm phép chiếu bản đồ. Mô tả của số liệu ngày, như `long_name`, không được chép sang.
- Hàm nhiệt độ báo lỗi khi mảng mang tên một biến nhiệt độ khác, ví dụ đưa `data["tasmin"]` vào `calculate_hot_days`. Mảng không tên hoặc mang tên lạ như `t2m` thì hàm không nhận ra được, nên hãy đưa đúng biến.
- Số phần trăm viết là 95, không viết 0.95.

## AEP từ trị số năm

AEP tính từ chuỗi trị số năm, dùng được với chuỗi năm bất kỳ có đơn vị `mm`, `degC` hoặc `m3 s-1`. Hàm chọn phía theo tên chuỗi: `tnn`, `txn`, `q_min`, `q7min`, `q30min`… là trị số thấp, mọi tên khác là trị số cao. Với chuỗi tên khác, ghi `is_lowest=True` nếu cần phía thấp.

```python
levels = ci.calculate_aep(rx7day["rx7day"], [5, 10], (1981, 2010))
print(levels["aep_rx7day"].to_pandas())
```

`prepare` chỉ dành cho số liệu ngày. Chuỗi trị số năm có sẵn, như đỉnh lũ năm, thì đổi thẳng sang xarray:

```python
import xarray as xr

peaks = pd.Series(np.random.default_rng(1).gumbel(3000, 900, 30), index=range(1991, 2021))
years = pd.to_datetime(peaks.index.astype(str))  # 1991 becomes 1991-01-01
yearly = xr.DataArray(peaks.to_numpy(), {"time": years}, "time", "peak", {"units": "m3 s-1"})
print(ci.calculate_aep(yearly, [1, 5, 10])["aep_peak"].to_series())
```

## Lỗi thường gặp khi gọi hàm

| Thông báo chứa | Cách xử lý |
|---|---|
| `Expected an xarray.DataArray` | Đưa một biến, như `data["pr"]`, không đưa cả Dataset. Bảng pandas và mảng NumPy phải qua `prepare` trước |
| `Expected units`, `Expected a continuous daily time axis` | Số liệu chưa qua `prepare` |
| `no dates in the index of the table` | Đọc bảng bằng `pd.read_csv(path, index_col="date", parse_dates=True)`, hoặc đổi chỉ mục: `table.index = pd.to_datetime(table.index)` |
| `is a variable, not a station` | Bảng có mỗi cột một biến: đưa từng cột, như `table["pr"]` |
| `holds ..., not numbers` | Cột có chữ. Sửa nguồn, hoặc đổi chữ thành `NaN`: `pd.to_numeric(column, errors="coerce")` |
| `dates have a time zone` | Đổi về giờ địa phương trước khi gộp thành ngày, rồi `table.tz_localize(None)` |
| `no dates on the time axis` | Trục `time` là số thứ tự, chữ hoặc số năm. Đổi năm thành ngày: `pd.to_datetime(years.astype(str))` |
| `Expected tasmax, got tasmin` | Đưa đúng biến. Nếu chỉ tên mảng sai thì đổi tên: `da.rename("tasmax")` |
| `Inputs have different` | Hai biến không cùng trạm hoặc cùng ô; thông báo nêu tọa độ bị lệch, như `'lat'`. Nếu cố ý ghép hai điểm đã chọn, bỏ nhãn của chúng trước: `da.reset_coords(drop=True)` |
| `name must be one of` | Viết đúng tên chỉ số, chữ thường: `txx`, `tx90p` |
| `at least 1 and below 100` | Viết 95 thay cho 0.95 |

Lỗi của số liệu: [bảng này](input-data-and-conventions.md#lỗi-thường-gặp).

## Lưới lớn: tốc độ và bộ nhớ

`read_netcdf`, `read_zarr` và `prepare` quét hết giá trị một lần để kiểm tra, nên mất thời gian với lưới lớn, nhưng không giữ chúng trong bộ nhớ. Khi tính, giá trị được đọc lại theo khối. Vì vậy:

- Dùng `with` để đóng tệp khi xong, và gọi `.load()` hoặc `.to_netcdf()` **bên trong** khối `with`.
- Lưới nhỏ (đến khoảng 100 MB, tức 2.000 ô × 34 năm × 1 biến float32) nên nạp hết trước, bằng `data = data.load()`. Các chỉ số theo tháng (`spi`, `sri`, `vpd`, `hurs_mean`) khi đó nhanh hơn nhiều.
- Chỉ số phân vị theo ngày (`tx90p`, `tn10p`, `tx10p`, `tn90p`, `wsdi`, `csdi`) tốn bộ nhớ nhất: 3,2 GB cho 100 MB đầu vào. Nên thử trên một vùng nhỏ trước.

## Ẩn nhật ký của thư viện SPI

```python
import logging

logging.getLogger("climate_indices").setLevel(logging.WARNING)
spi = ci.calculate_spi(data["pr"], [3], (1981, 2010))
```

Đặt mức nhật ký một lần, trước khi tính.

## Danh sách hàm

`year_start_month` mặc định 1. `reference_period` là một cặp năm, ví dụ `(1981, 2010)`; nên dài ít nhất 30 năm.

| Nhóm | Hàm | Tham số sau số liệu |
|---|---|---|
| Mưa | `calculate_rx_nday` | `year_start_month`, `days=` |
| | `calculate_prcptot`, `calculate_sdii`, `calculate_cdd`, `calculate_cwd` | `year_start_month` |
| | `calculate_rain_days` | `thresholds`, `year_start_month` |
| | `calculate_heavy_rain` | `reference_period`, `year_start_month`, `percentile=` |
| Nhiệt độ | `calculate_temperature_extreme` | `year_start_month`, `name=` (`txx`, `txn`, `tnx`, `tnn`) |
| | `calculate_dtr` (nhận `tasmin`, `tasmax`) | `year_start_month` |
| | `calculate_hot_days`, `calculate_hot_spell`, `calculate_cold_days`, `calculate_tropical_nights` | `threshold`, `year_start_month` |
| | `calculate_percentile_days` | `reference_period`, `year_start_month`, `name=` (`tx90p`, `tx10p`, `tn90p`, `tn10p`) |
| | `calculate_wsdi`, `calculate_csdi` | `reference_period`, `year_start_month` |
| Độ ẩm | `calculate_hurs_mean` | |
| | `calculate_vpd` (nhận `tas`, `hurs`) | `vpd_hourly` |
| | `calculate_heat_index` (nhận `tas`, `hurs`) | `threshold`, `year_start_month`, `heat_index_hourly` |
| Hạn | `calculate_monthly_total` | |
| | `calculate_spi`, `calculate_sri` | `scales`, `reference_period` |
| | `calculate_spi_drought`, `calculate_sri_drought` | `scale`, `reference_period`, `year_start_month` |
| Dòng chảy | `calculate_q_mean`, `calculate_flashiness`, `calculate_bfi` | `year_start_month` |
| | `calculate_q_highest`, `calculate_q_lowest` | `year_start_month`, `days=` |
| | `calculate_q_exceeded` | `year_start_month`, `percent=` |
| | `calculate_flow_duration` | `exceedance` |
| | `calculate_high_flow`, `calculate_low_flow` | `reference_period`, `exceedance`, `year_start_month` |
| AEP | `calculate_aep` (nhận chuỗi trị số năm) | `percent`, `period`, `is_lowest=` |

`days=`, `percent=`, `percentile=` nhận cả trị số ngoài các `id` có sẵn, như `days=7` ở trên. Các hàm `standardize_*` là từng bước bên trong `prepare`, vẫn gọi riêng được. Các đường import cũ, như `from climate_indicate.indices.drought import calculate_spi`, vẫn dùng được.
