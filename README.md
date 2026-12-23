# climflow

Công cụ tính các chỉ số về mưa, hạn, nhiệt độ, độ ẩm và dòng chảy từ dữ liệu trạm dạng CSV hoặc dữ liệu lưới dạng NetCDF bằng một tệp cấu hình YAML và một dòng lệnh duy nhất. Cùng một định nghĩa chỉ số sẽ cho kết quả nhất quán giữa hai định dạng đầu vào.

## Cài đặt

Yêu cầu **Python >= 3.14** và [uv](https://docs.astral.sh/uv/).

Trên **Linux / WSL**:

```bash
uv sync
```

Trên **Windows (PowerShell)**:

```powershell
$env:UV_PROJECT_ENVIRONMENT = ".venv-windows"
uv sync
```

## Chuẩn bị dữ liệu đầu vào

Dữ liệu đầu vào phải là **dữ liệu theo ngày**.

- **Dữ liệu trạm (CSV):**
  - Một thư mục chứa tệp `<id>.csv` cho từng trạm, mã hóa UTF-8 (có hoặc không có BOM).
  - Mỗi tệp trạm có cột `date` theo ngày với định dạng **`YYYY-MM-DD`** hoặc **`YYYYMMDD`** và một cột cho mỗi biến khai báo trong `variables` của YAML. Giá trị thiếu để ô trống hoặc ghi `NA` (không dùng mã như `-99`, vì giá trị ngoài khoảng hợp lý sẽ bị báo lỗi).
  - Một tệp siêu dữ liệu trạm (ví dụ `stations.csv`) gồm các cột `id,name,lat,lon,elev` (cột `elev` là tùy chọn). Mã trạm được giữ nguyên dạng văn bản (ví dụ `007` không bị mất số `0` đầu).
- **Một tệp CSV cho mọi trạm:** cột `date` và mỗi trạm một cột, tên cột là mã trạm. Mỗi tệp chỉ chứa một biến. Không cần tệp siêu dữ liệu trạm.
- **Dữ liệu lưới (NetCDF):**
  - Một tệp `.nc` chứa mọi biến, hoặc mỗi biến một tệp (khai báo `path` cho từng biến). Các biến phải có cùng ngày và cùng lưới.
  - Tệp có trục thời gian theo ngày và thuộc tính đơn vị (`units`, ví dụ `mm d-1` hoặc `kg m-2 s-1`). Nếu tệp chưa có thuộc tính đơn vị hoặc chỉ ghi giá trị giữ chỗ (placeholder như `unknown`, `-`, `none`), cần khai báo `units` trong tệp YAML.

## Cấu hình YAML

Tạo tệp cấu hình (ví dụ `config.yaml`). Các đường dẫn tương đối được tính theo thư mục chứa tệp YAML. Mọi khóa lạ hoặc thiếu đơn vị đều bị từ chối.

```yaml
input:
  format: csv            # csv | netcdf
  path: weather/         # CSV folder with <id>.csv, or one NetCDF file
  metadata: stations.csv # csv folder only; required there
  variables:             # pr, tasmax, tasmin, tas, hurs, q
    pr: {name: precip, units: mm d-1}
    tasmax: {name: tmax, units: degC}
    tasmin: {name: tmin, units: degC}
year_start_month: 1      # 1-12, default 1
reference_period: [1981, 2010]
indices:
  - id: rx5day
  - id: spi
    scales: [1, 3]
  - id: txx
  - id: hot_days
    threshold: 35        # degC, default 35
  - id: tx90p
  - id: aep_rx1day       # yearly highest daily rain by annual probability
    percent: [5, 10]     # %, optional
output: {path: results/}
```

Với NetCDF mỗi biến một tệp:

```yaml
input:
  format: netcdf
  variables:
    tasmax: {name: tasmax, path: tasmax_day.nc}
    tasmin: {name: tasmin, path: tasmin_day.nc}
```

Với một tệp CSV cho mọi trạm, `path` là tệp `.csv`:

```yaml
input:
  format: csv
  path: daily_streamflow.csv     # date,Q_BA_0001,Q_BA_0003,...
  variables:
    q: {name: q, units: m3 s-1}  # name is not used here
year_start_month: 6
indices:
  - id: q7min
  - id: flow_duration
    exceedance: [5, 50, 95]      # % of time; optional
```

Lưu ý cấu hình:
- `year_start_month`: tháng bắt đầu năm tính toán (từ `1` đến `12`, mặc định `1`), dùng cho năm thủy văn.
- `reference_period`: bắt buộc với các chỉ số ghi "cần `reference_period`" trong bảng dưới (không có giá trị mặc định), phải dài tối thiểu 30 năm. Khi được khai báo (kể cả khi chỉ tính `rx5day`), dữ liệu đầu vào phải phủ đầy đủ từ ngày đầu tiên đến ngày cuối cùng của `reference_period`.
- `scales` cho `spi` và `sri`: chấp nhận các thang `1`, `3`, `6`, `12` tháng.

## Các chỉ số

| `id` | Biến cần có | Kết quả |
|---|---|---|
| `rx5day` | `pr` | Mưa 5 ngày lớn nhất năm (mm) |
| `spi` | `pr` | Chỉ số mưa chuẩn hóa theo tháng; cần `reference_period` |
| `rx1day`, `rx3day` | `pr` | Mưa 1 ngày, 3 ngày lớn nhất năm (mm) |
| `prcptot`, `sdii` | `pr` | Tổng mưa năm (mm) và cường độ trung bình (mm/ngày) của các ngày mưa từ 1 mm |
| `rain_days` | `pr` | Số ngày mưa từ mỗi ngưỡng trong `thresholds` trở lên (mặc định 10, 20, 50, 100 mm) |
| `cdd`, `cwd` | `pr` | Số ngày liên tiếp dài nhất không mưa (dưới 1 mm) và có mưa |
| `r95p`, `r99p` | `pr` | Mưa của các ngày vượt phân vị 95, 99 của ngày mưa tham chiếu: tổng (mm), % của mưa năm, số ngày, ngưỡng; cần `reference_period` |
| `spi_drought` | `pr` | Hạn khí tượng từng năm theo SPI ở `scale` tháng (mặc định 3); cần `reference_period` |
| `txx` | `tasmax` | Nhiệt độ cao nhất năm (degC) |
| `txn`, `tnx` | `tasmax`, `tasmin` | `tasmax` thấp nhất và `tasmin` cao nhất năm (degC) |
| `tnn` | `tasmin` | Nhiệt độ thấp nhất năm (degC) |
| `dtr` | `tasmin`, `tasmax` | Biên độ nhiệt ngày, trung bình năm (degC) |
| `hot_days` | `tasmax` | Số ngày `tasmax` từ `threshold` trở lên (mặc định 35 degC) |
| `tx90p` | `tasmax` | % số ngày nóng hơn phân vị 90 của cùng ngày trong thời kỳ tham chiếu; cần `reference_period` |
| `tn10p` | `tasmin` | % số đêm lạnh hơn phân vị 10; cần `reference_period` |
| `tx10p`, `tn90p` | `tasmax`, `tasmin` | % số ngày mát hơn phân vị 10 và % số đêm ấm hơn phân vị 90; cần `reference_period` |
| `wsdi`, `csdi` | `tasmax`, `tasmin` | Số ngày trong các đợt nóng, đợt lạnh từ 6 ngày trở lên (phân vị 90 và 10); cần `reference_period` |
| `hot_spell` | `tasmax` | Đợt nóng dài nhất: số ngày liên tiếp từ `threshold` trở lên (mặc định 35 degC) |
| `cold_days` | `tas` | Số ngày rét và đợt rét dài nhất: trung bình ngày từ `threshold` trở xuống (mặc định 15 degC, rét đậm; đặt 13 cho rét hại) |
| `tropical_nights` | `tasmin` | Số đêm trên `threshold` (mặc định 20 degC) |
| `hurs_mean` | `hurs` | Độ ẩm tương đối trung bình tháng (%) |
| `vpd` | `tas`, `hurs` | Độ hụt áp suất hơi nước trung bình tháng (kPa) |
| `heat_index` | `tas`, `hurs` | Heat Index cao nhất năm (degC) và số ngày từ `threshold` trở lên (mặc định 41 degC) |
| `q_mean`, `q_max` | `q` | Lưu lượng trung bình năm và lưu lượng ngày lớn nhất năm (m3/s) |
| `q7min` | `q` | Lưu lượng trung bình 7 ngày thấp nhất năm (m3/s) |
| `q95` | `q` | Lưu lượng được vượt qua trong 95% số ngày của năm (m3/s) |
| `q_min`, `q30min` | `q` | Lưu lượng 1 ngày và 30 ngày thấp nhất năm (m3/s) |
| `q3max`, `q7max` | `q` | Lưu lượng trung bình 3 ngày, 7 ngày lớn nhất năm (m3/s) |
| `q5`, `q10`, `q90` | `q` | Lưu lượng được vượt qua trong 5%, 10%, 90% số ngày của năm (m3/s) |
| `flashiness` | `q` | Chỉ số Richards-Baker: mức thay đổi từ ngày này sang ngày khác so với tổng lượng |
| `high_flow` | `q` | Lũ: số ngày, số đợt, đợt dài nhất và thể tích vượt ngưỡng (triệu m3). Ngưỡng là lưu lượng bị vượt trong `exceedance` % số ngày tham chiếu (mặc định 5); cần `reference_period` |
| `low_flow` | `q` | Hạn dòng chảy: các cột như `high_flow`, thể tích là lượng nước thiếu so với ngưỡng (mặc định 95); cần `reference_period` |
| `sri_drought` | `q` | Hạn dòng chảy từng năm theo SRI, như `spi_drought`; cần `reference_period` |
| `bfi` | `q` | Tỷ lệ dòng chảy nền trong tổng lượng dòng chảy năm |
| `flow_duration` | `q` | Đường duy trì lưu lượng của cả chuỗi (m3/s) theo `exceedance` (% thời gian) |
| `sri` | `q` | Chỉ số dòng chảy chuẩn hóa theo tháng, cùng cách tính với `spi`; cần `reference_period` |

### Trị số theo xác suất năm (AEP)

AEP 5% là trị số có 5% khả năng bị vượt trong một năm bất kỳ, trung bình 20 năm một lần. AEP 10% là 10 năm một lần.

| `id` | Trị số năm được dùng |
|---|---|
| `aep_rx1day`, `aep_rx3day`, `aep_rx5day` | Mưa lớn nhất 1, 3, 5 ngày |
| `aep_txx` | Nhiệt độ cao nhất |
| `aep_q_max`, `aep_q3max`, `aep_q7max` | Lũ lớn nhất 1, 3, 7 ngày |
| `aep_tnn` | Nhiệt độ thấp nhất, tính ở phía thấp |
| `aep_q7min`, `aep_q30min` | Dòng chảy kiệt 7, 30 ngày, tính ở phía thấp: `aep_q7min` 10% là 7Q10 |

- Tùy chọn `percent` (mặc định 1, 2, 5, 10, 20, 50) và `period: [1981, 2000]` (mặc định mọi năm; tên năm là năm bắt đầu).
- Phân phối GEV khớp bằng L-moments. Cần ít nhất 20 năm hợp lệ, nếu không cho `NaN`; cột `_years` ghi số năm đã dùng.
- Trị số hiếm hơn nhiều so với độ dài chuỗi (như 1% từ 30 năm) là ngoại suy, sai số lớn.
- `q5`, `q10` là % số **ngày** trong năm; AEP là % số **năm**. Hai loại này khác nhau.

### Quy tắc thêm cho cực đoan

- Mọi chỉ số mưa theo năm cho `NaN` khi năm thiếu quá 15 ngày. Năm thiếu ít ngày hơn vẫn có thể bỏ sót trận mưa lớn, nên hãy xem cột `_missing_days`.
- `cdd`, `cwd`, `hot_spell` và các cột `_spell` giữ nguyên độ dài khi đợt vắt qua đầu năm. Ngày thiếu làm đứt đợt.
- Hai đợt lũ được tính riêng khi cách nhau từ 5 ngày trở lên; mỗi đợt thuộc năm nó bắt đầu.
- `spi_drought` và `sri_drought` gồm số tháng hạn (từ -1 trở xuống), hạn nặng (-1,5), hạn cực đoan (-2), đợt dài nhất, tổng mức thiếu hụt và trị số thấp nhất. Năm có tháng không xác định cho `NaN`.

Quy tắc cho dòng chảy:
- Lưu lượng âm hoặc trên 400.000 m³/s làm chương trình dừng và báo tên trạm, ngày. Năm thiếu quá 15 ngày cho `NaN`.
- `bfi` dùng phương pháp cực tiểu trơn của Viện Thủy văn Anh (khối 5 ngày, hệ số 0,9), khác `base_flow_index` của xclim. Năm có hơn 10% số ngày không xác định được dòng chảy nền cho `NaN`.
- `flow_duration` cho `NaN` khi trạm có dưới 80% số ngày hợp lệ, tính từ ngày đo đầu đến ngày đo cuối của trạm đó.
- Ở miền Trung, mùa lũ kéo qua cuối năm dương lịch, nên đặt `year_start_month` theo năm thủy văn.

Quy tắc cho nhiệt độ và độ ẩm:
- Cách chọn, tìm và dùng `tasmax`, `tasmin`, `tas` cho từng chỉ số: [docs/temperature-indices.md](docs/temperature-indices.md).
- Năm thiếu quá 15 ngày, hoặc tháng thiếu quá 3 ngày, cho `NaN`. Biến `<chỉ_số>_missing_days` ghi số ngày thiếu.
- Nhiệt độ ngoài khoảng -90 đến 60 degC, độ ẩm dưới 0 hoặc trên 105% làm chương trình dừng.
- Ngày có `tasmax` thấp hơn `tasmin` bị coi là thiếu khi tính `dtr`. Nếu quá nửa số ngày của một trạm hoặc ô như vậy, chương trình dừng vì hai biến có thể bị khai báo ngược.
- `vpd` và `heat_index` dùng trung bình ngày, nên thấp hơn giá trị lúc nóng nhất buổi trưa. Đây là kết quả chính.
- Có số liệu giờ thì khai báo thêm `vpd_hourly` (trung bình ngày của VPD từng giờ) và `heat_index_hourly` (Heat Index giờ cao nhất trong ngày). Cùng tệp kết quả sẽ có thêm `vpd_hourly`, `heat_index_hourly_max`, `heat_index_hourly_days`; kết quả chính không đổi.
- Heat Index không xác định từ 20 degC trở xuống.

## Gọi trực tiếp từ Python

Các chỉ số chỉ khác nhau một tham số dùng chung một hàm:

```python
from climflow.indices.precipitation import calculate_rx_nday
from climflow.indices.streamflow import calculate_q_lowest

rx7day = calculate_rx_nday(pr, days=7)                      # rx1day, rx3day, rx5day, ...
q7min = calculate_q_lowest(q, year_start_month=6, days=7)   # q_min, q7min, q30min, ...
```

| Hàm | Chỉ số | Tham số |
|---|---|---|
| `calculate_rx_nday` | `rx1day`, `rx3day`, `rx5day` | `days` |
| `calculate_heavy_rain` | `r95p`, `r99p` | `percentile` |
| `calculate_q_highest` | `q_max`, `q3max`, `q7max` | `days` |
| `calculate_q_lowest` | `q_min`, `q7min`, `q30min` | `days` |
| `calculate_q_exceeded` | `q5`, `q10`, `q90`, `q95` | `percent` |
| `calculate_temperature_extreme` | `txx`, `txn`, `tnx`, `tnn` | `name` |
| `calculate_percentile_days` | `tx90p`, `tx10p`, `tn90p`, `tn10p` | `name` |

## Cách chạy

Kiểm tra tính hợp lệ của tệp cấu hình trước khi chạy:

```bash
uv run climflow validate config.yaml
```

Liệt kê ngày có nhiệt độ đáng ngờ ở số liệu trạm CSV, để người dùng tự xem (không xóa, không sửa số liệu):

```bash
uv run climflow check config.yaml ngay_dang_ngo.csv
```

Mỗi dòng là một ngày của một trạm, cột `reason` ghi lý do: `tasmax <= tasmin`; `far from normal` (lệch hơn 6 lần độ lệch chuẩn so với trung vị của 15 ngày quanh ngày đó trong mọi năm); `jump` (cao hơn hoặc thấp hơn cả hôm trước lẫn hôm sau trên 10 degC). Ngày lạnh hoặc nóng thật cũng có thể nằm trong danh sách.

Chạy tính toán và xuất kết quả:

```bash
uv run climflow run config.yaml
```

Khi chạy thành công, lệnh trả về mã `0` và in ra đường dẫn tới tệp `manifest.json`. Nếu thư mục đầu ra đã tồn tại và có sẵn tệp bên trong, `climflow` sẽ dừng lại và báo lỗi để tránh ghi đè kết quả cũ; nếu quá trình chạy gặp lỗi, thư mục đầu ra sẽ không chứa kết quả dở dang.

Chạy với kịch bản biến đổi khí hậu: [docs/climate-scenarios.md](docs/climate-scenarios.md).

## Tệp kết quả đầu ra

Trong thư mục `output.path`:

- **Với đầu vào CSV:** mỗi chỉ số một tệp `<id>.csv` ở dạng bảng dài (`time,station,<các_biến>`; riêng `flow_duration` có cột `exceedance`, các `aep_*` có cột `aep` thay cho `time`). Ngày ghi theo định dạng `YYYY-MM-DD`, giá trị `NaN` được ghi là ô trống, và mã trạm được giữ nguyên dạng văn bản (ví dụ `007`).
- **Với đầu vào NetCDF:** mỗi chỉ số một tệp `<id>.nc`.
- **`manifest.json`:** ghi lại trạng thái chạy (`status`), cấu hình đã giải quyết đường dẫn, đường dẫn dữ liệu đầu vào, danh sách tệp kết quả, cùng phiên bản của Python, `climflow`, `xclim`, `climate-indices`, `xarray` và `numpy` để tái lập kết quả.

`spi` và `sri` đi kèm tỷ lệ ngày hợp lệ (`spi_<scale>_valid_fraction`); các chỉ số năm đi kèm số ngày thiếu (`rx5day_missing_days`).

## Quy tắc tính SPI cho dữ liệu thiếu và tháng khô

- **Thời kỳ tham chiếu cố định:** phân phối Gamma của SPI chỉ được khớp trên `reference_period` đã khai báo và không được khớp lại trên giai đoạn tương lai. Dữ liệu đầu vào phải phủ đầy đủ từ ngày đầu tiên đến ngày cuối cùng của `reference_period`; nếu không, chương trình sẽ báo lỗi thay vì âm thầm dùng toàn bộ chuỗi.
- **Dữ liệu thiếu:** ngày thiếu luôn được biểu diễn bằng `NaN`, tuyệt đối không thay bằng `0`. Tổng mưa tháng chỉ được tính khi tháng có đủ 100% số ngày hợp lệ; nếu thiếu dù chỉ một ngày, tổng tháng đó là `NaN` và kéo theo các cửa sổ tích lũy SPI chứa tháng đó là `NaN`. Với từng trạm hoặc ô lưới, nếu một tháng lịch có ít hơn **80%** số năm hợp lệ trong thời kỳ tham chiếu thì toàn bộ chuỗi SPI của tháng lịch đó được đặt là `NaN`.
- **Tháng khô:** nếu tổng mưa tích lũy trong thời kỳ tham chiếu của một tháng lịch đều bằng `0` (tháng hoàn toàn không mưa trong thời kỳ chuẩn), giá trị SPI của tháng lịch đó được đặt là `NaN` thay vì giá trị cực trị `-3.09` của thư viện gốc, tránh báo nhầm hạn hán cực đoan cho mùa vốn khô hạn bình thường.

## Lấy độ ẩm từ ERA5-Land

```bash
uv run --script scripts/fetch_era5_humidity.py LUOI.nc TEN_BIEN data/era5 1980 2014
```

- Cần khóa CDS trong `~/.cdsapirc` và đã chấp nhận giấy phép của bộ `reanalysis-era5-land-timeseries`.
- `LUOI.nc` là lưới 0,1 độ; script chỉ tải các ô 1 độ có số liệu. Kết quả nằm trên đúng lưới đó.
- Kết quả theo ngày, giờ Việt Nam: `tas`, `hurs`, `vpd` là trung bình của 24 giá trị giờ; `heat_index` là giờ cao nhất.
- Tính cả hai cách từ tệp này:

  ```yaml
  input:
    format: netcdf
    path: data/era5/era5_land_daily_1980_2014.nc
    variables:
      tas: {name: tas}
      hurs: {name: hurs}
      vpd_hourly: {name: vpd}
      heat_index_hourly: {name: heat_index}
  ```
- Không chạy hai bản cùng lúc: ECMWF yêu cầu gửi tuần tự. Bị ngắt thì chạy lại, các ô đã xong được giữ nguyên.
