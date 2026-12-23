# Số liệu đầu vào và tệp YAML

[Mục lục](README.md) · [Dòng lệnh](cli.md) · [Chỉ số](indices.md) · [Python](python-api.md)

## Biến và đơn vị

Số liệu phải theo **ngày**. Bên trái là tên của climate-indicate, dùng làm khóa trong `input.variables`.

| Khóa | Đại lượng | Đơn vị sau khi đọc | Giá trị làm chương trình dừng |
|---|---|---|---|
| `pr` | Mưa ngày | mm/ngày | dưới -0,01 hoặc vô hạn |
| `tasmax`, `tasmin`, `tas` | Nhiệt độ cao nhất, thấp nhất, trung bình ngày | °C | ngoài -90 đến 60 |
| `hurs` | Độ ẩm tương đối trung bình ngày | % | ngoài 0 đến 105 |
| `q` | Lưu lượng trung bình ngày | m³/s | ngoài 0 đến 400.000 |
| `vpd_hourly` | Trung bình ngày của VPD từng giờ | kPa | ngoài 0 đến 20 |
| `heat_index_hourly` | Heat Index giờ cao nhất trong ngày | °C | ngoài -90 đến 100 |

- Đơn vị khác được đổi tự động, ví dụ `K` sang °C hoặc `kg m-2 s-1` sang mm/ngày. Thiếu đơn vị thì chương trình dừng.
- Mưa từ -0,01 đến 0 được đặt thành 0. Độ ẩm từ 100 đến 105% được đặt thành 100%.
- Độ ẩm ghi `%` mà không giá trị nào vượt 1,5 làm chương trình dừng, vì có lẽ là tỷ số 0–1. Khi đó khai báo `units: "1"`.
- Trạm hoặc ô có `tasmax` thấp hơn `tasmin` ở hơn nửa số ngày làm chương trình dừng.
- Ngày thiếu luôn là `NaN`, không bao giờ là 0. Ngày vắng mặt trong tệp cũng là ngày thiếu.
- Ngày trùng nhau hoặc số liệu không theo ngày làm chương trình dừng.

## Trạm: thư mục CSV

Mỗi trạm một tệp `<id>.csv`, mã hóa UTF-8, có cột `date` (`YYYY-MM-DD` hoặc `YYYYMMDD`) và một cột cho mỗi biến. Giá trị thiếu để trống hoặc ghi `NA`.

Tệp `metadata` liệt kê các trạm cần đọc với các cột `id,name,lat,lon` và tùy chọn `elev`. Mã trạm giữ nguyên dạng chữ, ví dụ `007`.

```yaml
input:
  format: csv
  path: weather/
  metadata: stations.csv
  variables:
    pr: {name: rain, units: mm d-1}   # name: column in the files
```

## Trạm: một tệp CSV cho mọi trạm

Khi `path` là một tệp `.csv`, mỗi cột ngoài `date` là một trạm và cả tệp chỉ chứa một biến. `name` bắt buộc có nhưng không được dùng. `metadata` là tùy chọn; nếu có, chỉ những trạm trong danh sách được đọc.

```yaml
input:
  format: csv
  path: daily_streamflow.csv         # date,Q_BA_0001,Q_BA_0003
  variables:
    q: {name: q, units: m3 s-1}
```

## Lưới: NetCDF

Mọi biến trong một tệp (`input.path`) hoặc mỗi biến một tệp (`path` của biến). Các biến phải cùng ngày và cùng ô. Lịch của tệp (`noleap`, `360_day`) được giữ nguyên.

```yaml
input:
  format: netcdf
  variables:
    tasmax: {name: tasmax, path: tasmax_day.nc}
    tasmin: {name: tasmin, path: tasmin_day.nc}
```

`units` trong YAML chỉ cần khi tệp không ghi đơn vị hoặc ghi giá trị giữ chỗ. Nếu cả hai đều có mà khác nhau, chương trình dừng.

## Các khóa của tệp YAML

| Khóa | Bắt buộc | Nghĩa |
|---|---|---|
| `input` | có | Như trên |
| `indices` | có | Danh sách `id` và tùy chọn, xem [indices.md](indices.md). Mỗi `id` một lần |
| `output.path` | có | Thư mục kết quả |
| `year_start_month` | không, mặc định 1 | Tháng đầu của năm tính toán, 1–12. Ở miền Trung, mùa lũ kéo qua cuối năm dương lịch, nên dùng năm thủy văn |
| `reference_period` | với chỉ số cần thời kỳ tham chiếu | `[năm đầu, năm cuối]`, ít nhất 30 năm |

- Đường dẫn tương đối tính từ thư mục chứa tệp YAML.
- Khóa lạ hoặc khóa lặp lại là lỗi.
- Khi có `reference_period`, số liệu phải phủ từ ngày đầu đến ngày cuối của thời kỳ đó, kể cả khi không chỉ số nào dùng tới.

## Độ ẩm từ ERA5-Land

```bash
uv run --script scripts/fetch_era5_humidity.py LUOI.nc TEN_BIEN data/era5 1980 2014
```

- Cần khóa CDS trong `~/.cdsapirc` và đã chấp nhận giấy phép của bộ `reanalysis-era5-land-timeseries`.
- `LUOI.nc` là lưới 0,1 độ. Script chỉ tải các ô 1 độ có số liệu, và kết quả nằm trên đúng lưới đó.
- Kết quả theo ngày giờ Việt Nam: `tas`, `hurs`, `vpd` là trung bình của 24 giá trị giờ; `heat_index` là giờ cao nhất.
- Không chạy hai bản cùng lúc: ECMWF yêu cầu gửi tuần tự. Bị ngắt thì chạy lại, các ô đã xong được giữ nguyên.

Dùng tệp này cho cả hai cách tính (từ trung bình ngày và từ số liệu giờ):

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
