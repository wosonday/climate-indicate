# Chỉ số nhiệt độ: chọn, tìm và dùng Tmax, Tmin

Mỗi chỉ số nhiệt độ chỉ dùng đúng biến của nó. Hàm báo lỗi khi mảng mang tên của biến khác, nhưng không nhận ra được nếu mảng không có tên hoặc số liệu đã bị khai báo sai từ lúc đọc. Khi đó kết quả là số sai, nên hãy đọc phần 1 và 2 trước khi viết mã.

## 1. Ba biến nhiệt độ ngày

| Tên trong climate-indicate | Ý nghĩa | Thường gặp lúc |
|---|---|---|
| `tasmax` (Tmax, Tx) | Nhiệt độ **cao nhất trong ngày** | đầu giờ chiều |
| `tasmin` (Tmin, Tn, Tm) | Nhiệt độ **thấp nhất trong ngày** | gần sáng |
| `tas` (Tmean) | Nhiệt độ **trung bình ngày** | |

- Ba biến không thay thế nhau. climate-indicate không tự suy biến này từ biến kia.
- `tas` thường không bằng (Tmax + Tmin) / 2. Mức lệch tùy nơi và tùy mùa.

**Đọc tên chỉ số:** chữ thứ hai là biến, chữ thứ ba là cách lấy trong năm.

| | Cao nhất năm (`x`) | Thấp nhất năm (`n`) |
|---|---|---|
| **Tmax** (`tx…`) | `txx`: ngày nóng nhất | `txn`: ngày có Tmax thấp nhất, tức ngày lạnh nhất |
| **Tmin** (`tn…`) | `tnx`: đêm ấm nhất | `tnn`: đêm lạnh nhất |

"Max" xuất hiện ở hai bước khác nhau: Tmax là cao nhất trong **ngày**, còn `x` là cao nhất trong **năm**. Vì vậy `tnx` là giá trị cao nhất năm của Tmin, không phải của Tmax.

## 2. Tìm Tmax và Tmin trong số liệu

### Số liệu ngày có sẵn

Khi đọc, ghi tên cột (CSV, Parquet) hoặc tên biến (NetCDF, Zarr). Bên trái dấu `=` là tên của climate-indicate, bên phải là tên trong tệp và đơn vị:

```python
import climate_indicate as ci

data = ci.read_stations(
    "weather/", "stations.csv", tasmax=("tmax", "degC"), tasmin=("tmin", "degC")
)
```

- **Coi chừng tên viết tắt.** `Tm` có bộ số liệu dùng cho Tmin, có bộ dùng cho trung bình ngày. Hãy đọc mô tả đi kèm số liệu.
- Nếu Tmax và Tmin nằm ở hai tệp, hãy ghép thành một tệp `<trạm>.csv` có các cột `date,tmax,tmin`.
- Nếu bộ số liệu chỉ có `tas`, không tính được các chỉ số cần Tmax hoặc Tmin.

### Chỉ có số liệu giờ

climate-indicate không đọc số liệu giờ. Hãy tính Tmax và Tmin ngày trước. Giờ UTC phải đổi sang giờ Việt Nam **trước khi** gộp ngày, nếu không ngày bị cắt lúc 7 giờ sáng, gần lúc có Tmin. Trong đoạn mẫu, `hourly` là một `xr.DataArray` nhiệt độ giờ.

```python
import pandas as pd
import xarray as xr

if not (hourly.time.diff("time") == pd.Timedelta(hours=1)).all():
    raise ValueError("Missing or repeated hours")
hourly["time"] = hourly.time + pd.Timedelta(hours=7)  # UTC to Vietnam time
days = hourly.resample(time="D")
complete = days.count() == 24
daily = xr.Dataset(
    {
        "tasmax": days.max().where(complete),
        "tasmin": days.min().where(complete),
        "tas": days.mean().where(complete),
    }
)
for name in daily:
    daily[name].attrs["units"] = hourly.attrs["units"]
```

- Giờ bị thiếu trong tệp phải được thêm vào dưới dạng `NaN` trước (`hourly.resample(time="h").asfreq()`); giờ bị lặp phải được xử lý riêng. Ngày không đủ 24 giá trị cho `NaN`.
- Đoạn mẫu giữ đơn vị gốc. Đưa từng biến qua `prepare` trước khi tính, bước này đổi sang °C: `tasmax = ci.prepare(daily["tasmax"], "tasmax")`.
- Giá trị cao nhất trong 24 số liệu giờ thường thấp hơn Tmax đo bằng nhiệt kế tối cao, vì đỉnh có thể rơi vào giữa hai giờ. Không nên so trực tiếp hai loại.

## 3. Chỉ số nào dùng biến nào

### Dùng Tmax

| `id` | Cách tính trong một năm | Hàm |
|---|---|---|
| `txx` | max(Tmax) | `calculate_temperature_extreme(tasmax, name="txx")` |
| `txn` | min(Tmax) | `calculate_temperature_extreme(tasmax, name="txn")` |
| `hot_days` | số ngày Tmax ≥ 35 °C | `calculate_hot_days(tasmax)` |
| `hot_spell` | số ngày liên tiếp dài nhất có Tmax ≥ 35 °C | `calculate_hot_spell(tasmax)` |
| `tx90p` | % số ngày Tmax > phân vị 90 của Tmax | `calculate_percentile_days(tasmax, ref, name="tx90p")` |
| `tx10p` | % số ngày Tmax < phân vị 10 của Tmax | `calculate_percentile_days(tasmax, ref, name="tx10p")` |
| `wsdi` | số ngày thuộc đợt từ 6 ngày có Tmax > phân vị 90 | `calculate_wsdi(tasmax, ref)` |
| `aep_txx` | GEV khớp với chuỗi `txx`, phía cao | `calculate_aep(result["txx"], [5, 10])` |

### Dùng Tmin

| `id` | Cách tính trong một năm | Hàm |
|---|---|---|
| `tnx` | max(Tmin) | `calculate_temperature_extreme(tasmin, name="tnx")` |
| `tnn` | min(Tmin) | `calculate_temperature_extreme(tasmin, name="tnn")` |
| `tropical_nights` | số ngày Tmin > 20 °C | `calculate_tropical_nights(tasmin)` |
| `tn90p` | % số ngày Tmin > phân vị 90 của Tmin | `calculate_percentile_days(tasmin, ref, name="tn90p")` |
| `tn10p` | % số ngày Tmin < phân vị 10 của Tmin | `calculate_percentile_days(tasmin, ref, name="tn10p")` |
| `csdi` | số ngày thuộc đợt từ 6 ngày có Tmin < phân vị 10 | `calculate_csdi(tasmin, ref)` |
| `aep_tnn` | GEV khớp với chuỗi `tnn`, phía thấp | `calculate_aep(result["tnn"], [5, 10])` |

### Dùng cả hai, hoặc dùng Tmean

| `id` | Biến | Cách tính |
|---|---|---|
| `dtr` | Tmax và Tmin | trung bình năm của (Tmax − Tmin) **cùng ngày**. Không phải `txx` − `tnn` |
| `cold_days` | `tas` | số ngày trung bình ngày ≤ 15 °C, và đợt dài nhất (`cold_spell`) |
| `vpd`, `heat_index` | `tas` và `hurs` | xem [indices.md](user-guide/indices.md#độ-ẩm) |

- `result` là kết quả của `calculate_temperature_extreme`. AEP cần ít nhất 20 năm hợp lệ.
- `ref` là thời kỳ tham chiếu, ví dụ `(1981, 2010)`, nên dài ít nhất 30 năm. Các ngưỡng 35, 20, 15 °C đổi được bằng `threshold`.
- **Đưa đúng biến:** `calculate_hot_days(data["tasmin"])` là lỗi, vì mảng do climate-indicate đọc mang tên `tasmin`. Với mảng không tên, hoặc mang tên lạ như `t2m`, bạn phải tự kiểm tra. Các hàm đều nằm trong `climate_indicate`.

## 4. Quy tắc tính

- **Phân vị theo ngày trong năm:** mỗi ngày có ngưỡng riêng, lấy từ cửa sổ 5 ngày quanh ngày đó trong thời kỳ tham chiếu. Ngưỡng của Tmax chỉ lấy từ Tmax, của Tmin chỉ lấy từ Tmin. Mẫu số của % là số ngày hợp lệ. Ngưỡng cần ít nhất 80% số liệu trong cửa sổ; năm có ngày không xác định được ngưỡng cho `NaN`.
- **Đợt vắt qua đầu năm:** `hot_spell` và `cold_spell` đếm từ ngày đầu thật của đợt, kể cả khi đợt bắt đầu từ năm trước. Ví dụ đợt nóng 29/12–4/1 cho năm trước 3 ngày, năm sau 7 ngày. `wsdi` và `csdi` xét đủ 6 ngày trên cả đợt, rồi chia số ngày cho từng năm. Ngày thiếu làm đứt đợt.
- **Ngày thiếu** đếm theo biến của chỉ số. Tmin thiếu không ảnh hưởng `txx`. Riêng `dtr` cần cả hai. Năm thiếu quá 15 ngày cho `NaN`.
- **Ngày Tmax < Tmin** bị coi là thiếu khi tính `dtr`. Các chỉ số khác vẫn dùng giá trị của ngày đó.
- **Bằng ngưỡng:** `hot_days`, `hot_spell` và `cold_days` tính cả ngày bằng ngưỡng; `tropical_nights` thì không. Dung sai 0,0001 °C bù sai số đổi đơn vị từ Kelvin. Ngưỡng phân vị phải bị vượt hơn 0,000001 °C.

## 5. Ví dụ chạy được

Ví dụ dùng số liệu **giả**, do script sinh ra; không phải số đo của trạm nào. `DEMO1` là chuỗi sạch, `DEMO2` là chuỗi đó có thêm ba lỗi cố ý. Chạy trong thư mục gốc của dự án:

```bash
uv run python docs/examples/make_temperature_example.py ../climate-example
```

```python
import climate_indicate as ci

folder = "../climate-example"
data = ci.read_stations(
    f"{folder}/stations",
    f"{folder}/stations.csv",
    tasmax=("tmax", "degC"),
    tasmin=("tmin", "degC"),
)
ref = (1981, 2010)
txx = ci.calculate_temperature_extreme(data["tasmax"], name="txx")
tnn = ci.calculate_temperature_extreme(data["tasmin"], name="tnn")
tx90p = ci.calculate_percentile_days(data["tasmax"], ref, name="tx90p")
aep_tnn = ci.calculate_aep(tnn["tnn"], [5])     # the name tnn chooses the low side
print(txx["txx"].sel(station="DEMO1", time="2004").values)
print(aep_tnn["aep_tnn"].to_pandas())
```

Kết quả của `DEMO1`, năm 2004:

| Từ Tmax | | Từ Tmin | |
|---|---|---|---|
| `txx` | 40,0 °C (26/6) | `tnx` | 31,2 °C (25/6) |
| `txn` | 18,6 °C (29/1) | `tnn` | 12,0 °C (8/1) |
| `hot_days` | 35 ngày | `tropical_nights` | 196 đêm |
| `hot_spell` | 11 ngày | | |
| `tx90p` | 11,2% | `tn90p` | 10,7% |
| `tx10p` | 14,8% | `tn10p` | 16,4% |
| `wsdi` | 8 ngày | `csdi` | 13 ngày |
| `aep_txx` 5% | 41,1 °C | `aep_tnn` 5% | 10,5 °C |

`dtr` = 8,1 °C, trong khi `txx` − `tnn` = 28,0 °C. AEP dùng cả 34 năm, 1981–2014.

**Nếu khai báo ngược Tmax và Tmin**, cùng năm đó sẽ cho `txx` = 31,2 °C, `tnn` = 18,6 °C, `hot_days` = 0. Khi đọc cả hai biến cùng lúc, chương trình dừng và báo tên trạm nếu quá nửa số ngày có Tmax < Tmin; với YAML, chạy thử `../climate-example/swapped.yaml` để xem. Nếu chỉ đọc một biến và khai báo nhầm cột, chương trình **không** phát hiện được. Vì vậy nên đọc cả hai.

## 6. Tìm ngày đáng ngờ trước khi dùng kết quả

Khi đọc, chương trình chỉ chặn từng giá trị khi nhiệt độ ngoài khoảng −90 đến 60 °C. Một giá trị sai nằm trong khoảng này vẫn lọt qua và làm hỏng chỉ số cực trị. Hàm sau liệt kê các ngày đáng ngờ và không sửa số liệu:

```python
days = ci.find_suspicious_days(data)     # a pandas DataFrame
print(days[["station", "time", "reason"]])
```

Hàm tìm ra đủ ba lỗi cài sẵn trong `DEMO2` và không báo ngày nào của `DEMO1`:

| Lỗi cài sẵn | Lý do được báo | Ảnh hưởng nếu không sửa |
|---|---|---|
| 10/5/1995: Tmax 5,0 °C, trong khi Tmin 21,6 °C | `tasmax <= tasmin`, `tasmax far from normal`, `tasmax jump` | `txn` 1995 = 5,0 thay vì 18,2 °C |
| 14/8/1988: Tmin 1,0 °C, mức thường 24,8 °C | `tasmin far from normal`, `tasmin jump` | `tnn` 1988 = 1,0 thay vì 12,7 °C; `aep_tnn` 5% = 8,7 thay vì 10,5 °C |
| 5–7/6/2003: Tmin bằng Tmax | `tasmax <= tasmin` | `tnx` 2003 = 34,1 thay vì 30,3 °C |

Một ngày được liệt kê khi có ít nhất một dấu hiệu:

- `tasmax <= tasmin`: Tmax không cao hơn Tmin.
- `far from normal`: giá trị lệch hơn 6 lần độ phân tán so với mức thường của 15 ngày quanh ngày đó, tính trên mọi năm.
- `jump`: giá trị cao hơn, hoặc thấp hơn, cả hai ngày bên cạnh trên 10 °C.

Đợt lạnh hoặc nóng thật cũng có thể bị liệt kê, nên cần người xem. Sau đó:

1. So `txx` với `tnx` và `txn` với `tnn`: giá trị từ Tmax thường phải cao hơn. Năm nào ngược lại thì cần xem số liệu gốc.
2. Xem lại năm có `txx`, `txn`, `tnx`, `tnn` khác hẳn các năm bên cạnh.
3. Xem các cột có đuôi `_missing_days`, và `_years` với AEP.
