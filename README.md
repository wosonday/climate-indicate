# climflow

Công cụ tính các chỉ số về mưa, hạn, nhiệt độ, độ ẩm và dòng chảy từ dữ liệu trạm dạng CSV, dữ liệu lưới dạng NetCDF hoặc kết quả SWAT 2012 bằng một tệp cấu hình YAML và một dòng lệnh duy nhất. Cùng một định nghĩa chỉ số sẽ cho kết quả nhất quán giữa các định dạng đầu vào.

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
  - Mỗi tệp trạm có cột `date` theo ngày với định dạng **`YYYY-MM-DD`** hoặc **`YYYYMMDD`** và một cột cho mỗi biến khai báo trong `variables` của YAML. Giá trị thiếu để ô trống (không dùng mã như `-99`, vì giá trị ngoài khoảng hợp lý sẽ bị báo lỗi).
  - Một tệp siêu dữ liệu trạm (ví dụ `stations.csv`) gồm các cột `id,name,lat,lon,elev` (cột `elev` là tùy chọn). Mã trạm được giữ nguyên dạng văn bản (ví dụ `007` không bị mất số `0` đầu).
- **Dữ liệu lưới (NetCDF):**
  - Một tệp `.nc` chứa mọi biến, hoặc mỗi biến một tệp (khai báo `path` cho từng biến). Các biến phải có cùng ngày và cùng lưới.
  - Tệp có trục thời gian theo ngày và thuộc tính đơn vị (`units`, ví dụ `mm d-1` hoặc `kg m-2 s-1`). Nếu tệp chưa có thuộc tính đơn vị hoặc chỉ ghi giá trị giữ chỗ (placeholder như `unknown`, `-`, `none`), cần khai báo `units` trong tệp YAML.
- **Kết quả SWAT 2012:**
  - Thư mục chạy có `output.rch` in theo ngày (`IPRINT` 1, `ICALEN` 0) và đúng `file.cio` của lần chạy đó. `output.rch` không ghi năm, nên năm được lấy từ `file.cio`; số ngày không khớp thì chương trình dừng. Đừng sửa `file.cio` sau khi chạy SWAT: dời `IYR` đúng 4 năm thì chương trình không phát hiện được.
  - Chưa đọc được SWAT+ và kết quả in theo tháng.

## Cấu hình YAML

Tạo tệp cấu hình (ví dụ `config.yaml`). Các đường dẫn tương đối được tính theo thư mục chứa tệp YAML. Mọi khóa lạ hoặc thiếu đơn vị đều bị từ chối.

```yaml
input:
  format: csv            # csv | netcdf | swat
  path: weather/         # CSV folder with <id>.csv, or one NetCDF file
  metadata: stations.csv # csv only; required there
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

Với kết quả SWAT, `reaches` đặt tên cho các đoạn sông cần tính:

```yaml
input:
  format: swat
  path: TxtInOut/
  reaches: {CungSon: 5, AnKhe: 32}
  variables:
    q: {name: FLOW_OUTcms}   # or FLOW_INcms
year_start_month: 9
indices:
  - id: q7min
  - id: flow_duration
    exceedance: [5, 50, 95]  # % of time; optional
```

Lưu ý cấu hình:
- `year_start_month`: tháng bắt đầu năm tính toán (từ `1` đến `12`, mặc định `1`), dùng cho năm thủy văn.
- `reference_period`: bắt buộc khi có chỉ số `spi`, `sri`, `tx90p` hoặc `tn10p` (không có giá trị mặc định), phải dài tối thiểu 30 năm. Khi được khai báo (kể cả khi chỉ tính `rx5day`), dữ liệu đầu vào phải phủ đầy đủ từ ngày đầu tiên đến ngày cuối cùng của `reference_period`.
- `scales` cho `spi` và `sri`: chấp nhận các thang `1`, `3`, `6`, `12` tháng.

## Các chỉ số

| `id` | Biến cần có | Kết quả |
|---|---|---|
| `rx5day` | `pr` | Mưa 5 ngày lớn nhất năm (mm) |
| `spi` | `pr` | Chỉ số mưa chuẩn hóa theo tháng; cần `reference_period` |
| `txx` | `tasmax` | Nhiệt độ cao nhất năm (degC) |
| `tnn` | `tasmin` | Nhiệt độ thấp nhất năm (degC) |
| `dtr` | `tasmin`, `tasmax` | Biên độ nhiệt ngày, trung bình năm (degC) |
| `hot_days` | `tasmax` | Số ngày `tasmax` từ `threshold` trở lên (mặc định 35 degC) |
| `tx90p` | `tasmax` | % số ngày nóng hơn phân vị 90 của cùng ngày trong thời kỳ tham chiếu; cần `reference_period` |
| `tn10p` | `tasmin` | % số đêm lạnh hơn phân vị 10; cần `reference_period` |
| `hurs_mean` | `hurs` | Độ ẩm tương đối trung bình tháng (%) |
| `vpd` | `tas`, `hurs` | Độ hụt áp suất hơi nước trung bình tháng (kPa) |
| `heat_index` | `tas`, `hurs` | Heat Index cao nhất năm (degC) và số ngày từ `threshold` trở lên (mặc định 41 degC) |
| `q_mean`, `q_max` | `q` | Lưu lượng trung bình năm và lưu lượng ngày lớn nhất năm (m3/s) |
| `q7min` | `q` | Lưu lượng trung bình 7 ngày thấp nhất năm (m3/s) |
| `q95` | `q` | Lưu lượng được vượt qua trong 95% số ngày của năm (m3/s) |
| `bfi` | `q` | Tỷ lệ dòng chảy nền trong tổng lượng dòng chảy năm |
| `flow_duration` | `q` | Đường duy trì lưu lượng của cả chuỗi (m3/s) theo `exceedance` (% thời gian) |
| `sri` | `q` | Chỉ số dòng chảy chuẩn hóa theo tháng, cùng cách tính với `spi`; cần `reference_period` |

Quy tắc cho dòng chảy:
- Lưu lượng âm hoặc vô hạn làm chương trình dừng. Năm thiếu quá 15 ngày cho `NaN`.
- `bfi` dùng phương pháp cực tiểu trơn của Viện Thủy văn Anh (khối 5 ngày, hệ số 0,9), khác `base_flow_index` của xclim. Năm có hơn 10% số ngày không xác định được dòng chảy nền cho `NaN`.
- `flow_duration` cho `NaN` khi chuỗi có dưới 80% số ngày hợp lệ.
- Ở miền Trung, mùa lũ kéo qua cuối năm dương lịch, nên đặt `year_start_month` theo năm thủy văn.

Quy tắc cho nhiệt độ và độ ẩm:
- Năm thiếu quá 15 ngày, hoặc tháng thiếu quá 3 ngày, cho `NaN`. Biến `<chỉ_số>_missing_days` ghi số ngày thiếu.
- Nhiệt độ ngoài khoảng -90 đến 60 degC, độ ẩm dưới 0 hoặc trên 105% làm chương trình dừng.
- Ngày có `tasmax` thấp hơn `tasmin` bị coi là thiếu khi tính `dtr`.
- `vpd` và `heat_index` dùng trung bình ngày, nên thấp hơn giá trị lúc nóng nhất buổi trưa. Đây là kết quả chính.
- Có số liệu giờ thì khai báo thêm `vpd_hourly` (trung bình ngày của VPD từng giờ) và `heat_index_hourly` (Heat Index giờ cao nhất trong ngày). Cùng tệp kết quả sẽ có thêm `vpd_hourly`, `heat_index_hourly_max`, `heat_index_hourly_days`; kết quả chính không đổi.
- Heat Index không xác định từ 20 degC trở xuống.

## Cách chạy

Kiểm tra tính hợp lệ của tệp cấu hình trước khi chạy:

```bash
uv run climflow validate config.yaml
```

Chạy tính toán và xuất kết quả:

```bash
uv run climflow run config.yaml
```

Khi chạy thành công, lệnh trả về mã `0` và in ra đường dẫn tới tệp `manifest.json`. Nếu thư mục đầu ra đã tồn tại và có sẵn tệp bên trong, `climflow` sẽ dừng lại và báo lỗi để tránh ghi đè kết quả cũ; nếu quá trình chạy gặp lỗi, thư mục đầu ra sẽ không chứa kết quả dở dang.

## Tệp kết quả đầu ra

Trong thư mục `output.path`:

- **Với đầu vào CSV hoặc SWAT:** mỗi chỉ số một tệp `<id>.csv` ở dạng bảng dài (`time,station,<các_biến>`; riêng `flow_duration` có cột `exceedance` thay cho `time`). Ngày ghi theo định dạng `YYYY-MM-DD`, giá trị `NaN` được ghi là ô trống, và mã trạm được giữ nguyên dạng văn bản (ví dụ `007`).
- **Với đầu vào NetCDF:** mỗi chỉ số một tệp `<id>.nc`.
- **`manifest.json`:** ghi lại trạng thái chạy (`status`), cấu hình đã giải quyết đường dẫn, đường dẫn dữ liệu đầu vào, danh sách tệp kết quả, cùng phiên bản của Python, `climflow`, `xclim`, `climate-indices`, `xarray` và `numpy` để tái lập kết quả.

`rx5day` và `spi` đi kèm tỷ lệ ngày hợp lệ (`rx5day_valid_fraction`, `spi_<scale>_valid_fraction`); các chỉ số nhiệt độ và độ ẩm đi kèm số ngày thiếu.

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
