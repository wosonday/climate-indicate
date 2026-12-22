# climflow

Công cụ tính các chỉ số khí hậu (hiện hỗ trợ `Rx5day` và `SPI`) từ dữ liệu trạm dạng CSV hoặc dữ liệu lưới dạng NetCDF bằng một tệp cấu hình YAML và một dòng lệnh duy nhất. Cùng một định nghĩa chỉ số sẽ cho kết quả nhất quán giữa hai định dạng đầu vào.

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

Dữ liệu đầu vào (cả CSV và NetCDF) phải là **dữ liệu theo ngày**.

- **Dữ liệu trạm (CSV):**
  - Một thư mục chứa tệp `<id>.csv` cho từng trạm, mã hóa UTF-8 (có hoặc không có BOM).
  - Mỗi tệp trạm có cột `date` theo ngày với định dạng **`YYYY-MM-DD`** hoặc **`YYYYMMDD`** và cột biến lượng mưa (trùng với trường `variable` trong YAML). Giá trị thiếu để ô trống (không dùng mã như `-99`, vì giá trị âm dưới `-0.01 mm d-1` sẽ bị báo lỗi).
  - Một tệp siêu dữ liệu trạm (ví dụ `stations.csv`) gồm các cột `id,name,lat,lon,elev` (cột `elev` là tùy chọn). Mã trạm được giữ nguyên dạng văn bản (ví dụ `007` không bị mất số `0` đầu).
- **Dữ liệu lưới (NetCDF):**
  - Một tệp `.nc` có trục thời gian theo ngày và thuộc tính đơn vị (`units`, ví dụ `mm d-1` hoặc `kg m-2 s-1`). Nếu tệp chưa có thuộc tính đơn vị hoặc chỉ ghi giá trị giữ chỗ (placeholder như `unknown`, `-`, `none`), cần khai báo `units` trong tệp YAML.

## Cấu hình YAML

Tạo tệp cấu hình (ví dụ `config.yaml`). Các đường dẫn tương đối được tính theo thư mục chứa tệp YAML. Mọi khóa lạ hoặc thiếu đơn vị đều bị từ chối.

```yaml
input:
  format: csv            # csv | netcdf
  path: weather/         # CSV folder with <id>.csv, or one NetCDF file
  metadata: stations.csv # csv only; required there
  variable: precip
  units: mm d-1          # required for csv, optional for netcdf
year_start_month: 1      # 1-12, default 1
reference_period: [1981, 2010]
indices:
  - id: rx5day
  - id: spi
    scales: [1, 3]
output: {path: results/}
```

Lưu ý cấu hình:
- `year_start_month`: tháng bắt đầu năm tính toán (từ `1` đến `12`, mặc định `1`), dùng cho năm thủy văn.
- `reference_period`: bắt buộc khi có chỉ số `spi` (không có giá trị mặc định), phải dài tối thiểu 30 năm. Khi được khai báo (kể cả khi chỉ tính `rx5day`), dữ liệu đầu vào phải phủ đầy đủ từ ngày đầu tiên đến ngày cuối cùng của `reference_period`.
- `scales` cho `spi`: chấp nhận các thang `1`, `3`, `6`, `12` tháng.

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

- **Với đầu vào CSV:** `rx5day.csv` và `spi.csv` ở dạng bảng dài (`time,station,<các_biến>`). Ngày ghi theo định dạng `YYYY-MM-DD`, giá trị `NaN` được ghi là ô trống, và mã trạm được giữ nguyên dạng văn bản (ví dụ `007`).
- **Với đầu vào NetCDF:** `rx5day.nc` và `spi.nc`.
- **`manifest.json`:** ghi lại trạng thái chạy (`status`), cấu hình đã giải quyết đường dẫn, đường dẫn dữ liệu đầu vào, danh sách tệp kết quả, cùng phiên bản của Python, `climflow`, `xclim`, `climate-indices`, `xarray` và `numpy` để tái lập kết quả.

Mỗi chỉ số đều đi kèm biến tỷ lệ ngày hợp lệ (`rx5day_valid_fraction`, `spi_<scale>_valid_fraction`).

## Quy tắc tính SPI cho dữ liệu thiếu và tháng khô

- **Thời kỳ tham chiếu cố định:** phân phối Gamma của SPI chỉ được khớp trên `reference_period` đã khai báo và không được khớp lại trên giai đoạn tương lai. Dữ liệu đầu vào phải phủ đầy đủ từ ngày đầu tiên đến ngày cuối cùng của `reference_period`; nếu không, chương trình sẽ báo lỗi thay vì âm thầm dùng toàn bộ chuỗi.
- **Dữ liệu thiếu:** ngày thiếu luôn được biểu diễn bằng `NaN`, tuyệt đối không thay bằng `0`. Tổng mưa tháng chỉ được tính khi tháng có đủ 100% số ngày hợp lệ; nếu thiếu dù chỉ một ngày, tổng tháng đó là `NaN` và kéo theo các cửa sổ tích lũy SPI chứa tháng đó là `NaN`. Với từng trạm hoặc ô lưới, nếu một tháng lịch có ít hơn **80%** số năm hợp lệ trong thời kỳ tham chiếu thì toàn bộ chuỗi SPI của tháng lịch đó được đặt là `NaN`.
- **Tháng khô:** nếu tổng mưa tích lũy trong thời kỳ tham chiếu của một tháng lịch đều bằng `0` (tháng hoàn toàn không mưa trong thời kỳ chuẩn), giá trị SPI của tháng lịch đó được đặt là `NaN` thay vì giá trị cực trị `-3.09` của thư viện gốc, tránh báo nhầm hạn hán cực đoan cho mùa vốn khô hạn bình thường.
