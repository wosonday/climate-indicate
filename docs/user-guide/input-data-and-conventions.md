# Số liệu đầu vào

[Mục lục](README.md) · [Python](python-api.md) · [Chỉ số](indices.md) · [YAML và dòng lệnh](yaml-and-cli.md)

## Biến và đơn vị

Số liệu phải theo **ngày**. Bên trái là tên của climate-indicate, dùng khi đọc tệp, như `pr=("rain", "mm d-1")`, và khi đưa bảng hoặc mảng vào, như `prepare(table, "pr", "mm d-1")`. Các quy tắc dưới đây áp dụng cho mọi đường vào.

| Tên | Đại lượng | Đơn vị chung | Giá trị làm chương trình dừng |
|---|---|---|---|
| `pr` | Mưa ngày | mm/ngày | dưới -0,01 hoặc trên 3.000 |
| `tasmax`, `tasmin`, `tas` | Nhiệt độ cao nhất, thấp nhất, trung bình ngày | °C | ngoài -90 đến 60 |
| `hurs` | Độ ẩm tương đối trung bình ngày | % | ngoài 0 đến 105 |
| `q` | Lưu lượng trung bình ngày | m³/s | ngoài 0 đến 400.000 |
| `vpd_hourly` | Trung bình ngày của VPD từng giờ | kPa | ngoài 0 đến 20 |
| `heat_index_hourly` | Heat Index giờ cao nhất trong ngày | °C | ngoài -90 đến 100 |

- Đơn vị khác được đổi tự động, ví dụ `K` sang °C hoặc `kg m-2 s-1` sang mm/ngày. Thiếu đơn vị thì chương trình dừng.
- Mưa ghi bằng lượng (`mm`, `m`, `kg m-2`) được hiểu là tổng của ngày đó.
- Giới hạn mưa 3.000 mm/ngày để bắt đơn vị sai và mã như `9999`. Kỷ lục thế giới khoảng 1.825 mm trong 24 giờ.
- Mưa từ -0,01 đến 0 được đặt thành 0. Độ ẩm từ 100 đến 105% được đặt thành 100%.
- Độ ẩm ghi `%` mà không giá trị nào vượt 1,5 làm chương trình dừng, vì có lẽ là tỷ số 0–1. Khi đó khai báo đơn vị `"1"`.
- Trạm hoặc ô có `tasmax` thấp hơn `tasmin` ở hơn nửa số ngày làm chương trình dừng.
- Ngày thiếu luôn là `NaN`, không bao giờ là 0. Ngày vắng mặt trong tệp cũng là ngày thiếu.
- Mỗi ngày có nhiều nhất một giá trị; giờ ghi kèm có thể khác nhau giữa các ngày. Số liệu giờ, số liệu tháng hoặc ngày trùng nhau làm chương trình dừng.

## Mã của giá trị thiếu

Trong CSV, ô trống và `NA` là giá trị thiếu. Nếu số liệu dùng một con số để ghi giá trị thiếu, khai báo bằng `missing`, theo đơn vị gốc của số liệu. `prepare` và mọi hàm đọc đều có tham số này. Giá trị lệch mã dưới một phần triệu cũng được coi là mã, vì số 32 bit bị làm tròn. Trong tệp nén bằng `scale_factor`, mã cũng bị làm tròn khi lưu, nên giá trị cách mã không quá khoảng nửa bước nén được coi là mã.

```python
import climate_indicate as ci

data = ci.read_stations(
    "weather/", "stations.csv", missing=[-99, 9999], pr=("rain", "mm d-1")
)
```

Mã không khai báo thường làm chương trình dừng vì nằm ngoài giới hạn. Mã nằm trong giới hạn thì không phát hiện được, ví dụ `-9` hoặc `-1` trong cột nhiệt độ.

## Trạm: mỗi trạm một tệp

Mỗi trạm một tệp `<id>.csv` hoặc `<id>.parquet`, có cột `date` và một cột cho mỗi biến. Danh sách trạm là một tệp khác, cũng CSV hoặc Parquet, liệt kê các trạm cần đọc với các cột `id,name,lat,lon` và tùy chọn `elev`. Mã trạm giữ nguyên dạng chữ, ví dụ `007`.

```python
data = ci.read_stations("weather/", "stations.csv", pr=("rain", "mm d-1"))
```

Hai loại tệp này không ghi đơn vị, nên luôn phải khai báo. Mọi trạm dùng chung tên cột. Hai cột cùng tên là lỗi nếu cột đó được đọc.

- **CSV:** mã hóa UTF-8, ngày viết `YYYY-MM-DD` hoặc `YYYYMMDD`.
- **Parquet:** cột `date` là kiểu ngày, hoặc viết như trong CSV. Bảng pandas lưu kèm chỉ mục ngày cũng đọc được. Cần gói `pyarrow`, xem [cài đặt](../../README.md#cài-đặt).

## Trạm: một tệp cho mọi trạm

Mỗi cột ngoài `date` là một trạm, và cả tệp chỉ chứa một biến:

```text
date,Q_BA_0001,Q_BA_0003
2001-01-01,12.5,30.1
```

```python
flow = ci.read_station_table("daily_streamflow.csv", "q", "m3 s-1")
flow = ci.read_station_table("daily_streamflow.parquet", "q", "m3 s-1")
```

Tham số `stations` là tùy chọn. Khi có, kết quả có thêm tọa độ và chỉ những trạm trong danh sách được đọc.

## Lưới: NetCDF và Zarr

`read_netcdf` đọc NetCDF4 và NetCDF3, trừ loại NetCDF3 64-bit data (CDF-5). `read_zarr` đọc kho Zarr định dạng 2 và 3 trên máy, `path` là thư mục của kho. Hai hàm dùng giống nhau: mọi biến ở một nguồn, hoặc mỗi biến một nguồn.

- Các biến phải cùng ngày và cùng ô. Kinh độ, vĩ độ lệch nhau đến 0,0001 độ vẫn là cùng ô, vì tệp lưu 32 bit và tệp lưu 64 bit làm tròn khác nhau. Kết quả mang tọa độ của biến khai báo trước.
- Nếu lưới không có trục tọa độ, hoặc trục chỉ đánh số 0, 1, 2…, mà ghi vị trí từng ô bằng biến phụ, tên các biến phụ đó phải giống nhau giữa các tệp, ví dụ cùng là `lat`, `lon`.
- Trục thời gian tên là `time`, hoặc `valid_time` như trong tệp ERA5 mới. Lịch của tệp (`noleap`, `360_day`) được giữ nguyên.

```python
with ci.read_netcdf("humidity.nc", tas="t2m", hurs="rh") as grid:
    vpd = ci.calculate_vpd(grid["tas"], grid["hurs"]).load()

files = {"tasmax": "tasmax_day.nc", "tasmin": "tasmin_day.nc"}
with ci.read_netcdf(files, tasmax="tasmax", tasmin=("tasmin", "K")) as grid:
    dtr = ci.calculate_dtr(grid["tasmin"], grid["tasmax"]).load()
```

Chỉ cần ghi đơn vị, như `("tasmin", "K")`, khi tệp không ghi đơn vị hoặc ghi giá trị giữ chỗ. Nếu cả hai đều có mà khác nhau, chương trình dừng.

### Riêng với Zarr

```python
with ci.read_zarr("rain.zarr", pr="tp") as grid:
    rx1day = ci.calculate_rx_nday(grid["pr"], days=1).load()
```

- Cần gói `zarr`, xem [cài đặt](../../README.md#cài-đặt).
- **Thiếu tệp chứa ngày hoặc vị trí là lỗi**, vì các giá trị sẽ nằm sai chỗ: `parts of 'time' are absent`. Khi không thể biết chắc, chương trình chỉ cảnh báo và nêu ngày hoặc vị trí đã đọc được. Hãy so kho với bản gốc.
- **Thiếu tệp chứa giá trị không phải là lỗi.** Zarr coi một phần vắng mặt là phần chỉ chứa giá trị nền. Giá trị nền thường là `NaN`, nên các ngày đó thành ngày thiếu. Khi giá trị nền là một con số, như 0, chương trình cảnh báo `parts of ... are absent and read as 0`. Kho đủ tệp cũng có thể gặp cảnh báo này, vì nhiều công cụ không ghi những phần toàn số 0. Nếu kho được chép từ nơi khác, hãy so số tệp với bản gốc.
- Kho trên mạng hoặc trong tệp zip: mở bằng `xr.open_zarr`, rồi đưa từng biến vào [`prepare`](python-api.md#từ-bảng-và-mảng). Cách này không phát hiện kho thiếu tệp.

## Lỗi thường gặp

| Thông báo chứa | Cách xử lý |
|---|---|
| `Unknown variable` | Tên biến phải là một trong bảng trên, như `pr`, không phải tên cột |
| `expected (column, units)` | Ghi cả tên cột và đơn vị: `pr=("rain", "mm d-1")` |
| `missing column`, `missing variable` | Tên cột hoặc tên biến không có trong tệp. Với NetCDF, thông báo liệt kê các biến có trong tệp |
| `Missing ... units` hoặc `Invalid ... units` | Khai báo đơn vị, như `pr=("pr", "mm d-1")`, hoặc sửa đơn vị viết sai |
| `no column for station` | Danh sách trạm có mã không phải là một cột của tệp |
| `outside` | Số liệu có giá trị vô lý, thường là mã thiếu hoặc đơn vị khai báo sai. Mã thiếu thì khai báo: `missing=[-99, 9999]` |
| `may be fractions` | Độ ẩm là tỷ số 0–1: khai báo đơn vị `"1"` |
| `are the two swapped?` | `tasmax` và `tasmin` có thể bị khai báo ngược |
| `Expected 2 fields in line 5, saw 3` | Dòng đó của tệp CSV có dấu phẩy thập phân hoặc thừa cột. Nếu là `Expected 1 fields`, tệp ngăn cột bằng dấu khác, như `;`; lưu lại với dấu phẩy |
| `more than one column` | Tệp CSV có hai cột cùng tên; đổi tên hoặc xóa một cột |
| `not UTF-8 text` | Lưu lại tệp CSV bằng mã hóa UTF-8 (trong Excel: "CSV UTF-8") |
| `dates must be YYYY-MM-DD` | Ngày viết kiểu khác, như `31/12/2001`, có ô ngày bị trống, hoặc ngày trong tệp Parquet kèm múi giờ |
| `expected daily data` | Số liệu không phải mỗi ngày một giá trị. Số liệu giờ thì [tính giá trị ngày](../temperature-indices.md#chỉ-có-số-liệu-giờ) trước; ngày bị ghi hai lần thì xóa một dòng |
| `both ... and ...; keep one` | Một trạm có cả tệp `.csv` và tệp `.parquet`; giữ một tệp |
| `no dates on the time axis` | Trục thời gian của tệp chỉ có số thứ tự, không có ngày |
| `days or cells differ` | Các biến không cùng ngày hoặc cùng ô; phần sau của thông báo nêu trục bị lệch, như `time` hoặc `lat` |
| `Cannot compare cells` | Hai tệp đặt tên tọa độ khác nhau, như `lat` và `nav_lat`; đổi cho giống nhau |
| `Only one input has labels` | Một bên có mã trạm hoặc trục tọa độ, bên kia không có; gắn cho cả hai |
| `cannot be read as` | Tệp hoặc kho bị hỏng, tải dở dang, hoặc là loại khác. Tệp CDF-5 thì đổi sang NetCDF4 |
| `parts of 'time' are absent` | Kho Zarr thiếu tệp chứa ngày hoặc vị trí; chép lại từ bản gốc |
| `is a folder; read_zarr` | Kho Zarr là một thư mục: dùng `read_zarr`, không dùng `read_netcdf` |
| `package is required`, `Import pyarrow failed` | Cài thêm `zarr` hoặc `pyarrow`, xem [cài đặt](../../README.md#cài-đặt) |
| `Data must cover the full reference period` | Chuỗi số liệu ngắn hơn thời kỳ tham chiếu |

## Độ ẩm từ ERA5-Land

```bash
uv run --script scripts/fetch_era5_humidity.py LUOI.nc TEN_BIEN data/era5 1980 2014
```

- Cần khóa CDS trong `~/.cdsapirc` và đã chấp nhận giấy phép của bộ `reanalysis-era5-land-timeseries`.
- `LUOI.nc` là lưới 0,1 độ. Script chỉ tải các ô 1 độ có số liệu, và kết quả nằm trên đúng lưới đó.
- Kết quả theo ngày giờ Việt Nam: `tas`, `hurs`, `vpd` là trung bình của 24 giá trị giờ; `heat_index` là giờ cao nhất.
- Không chạy hai bản cùng lúc: ECMWF yêu cầu gửi tuần tự. Bị ngắt thì chạy lại, các ô đã xong được giữ nguyên.

Dùng tệp này cho cả hai cách tính (từ trung bình ngày và từ số liệu giờ):

```python
with ci.read_netcdf(
    "data/era5/era5_land_daily_1980_2014.nc",
    tas="tas",
    hurs="hurs",
    vpd_hourly="vpd",
    heat_index_hourly="heat_index",
) as grid:
    vpd = ci.calculate_vpd(grid["tas"], grid["hurs"], grid["vpd_hourly"]).load()
    heat = ci.calculate_heat_index(
        grid["tas"], grid["hurs"], heat_index_hourly=grid["heat_index_hourly"]
    ).load()
```
