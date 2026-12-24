# Chạy bằng tệp YAML và dòng lệnh

[Mục lục](README.md) · [Python](python-api.md) · [Số liệu](input-data-and-conventions.md) · [Chỉ số](indices.md)

Đây là lớp phụ bên trên [Python API](python-api.md): cùng phép đọc, cùng hàm, cùng kết quả. Dùng khi muốn tính nhiều chỉ số một lượt và lưu lại cấu hình cùng phiên bản thư viện. Lớp này dành cho CSV và NetCDF, và không có `missing`; với các dạng khác, như Zarr, bảng pandas và mảng, hãy dùng Python.

## Ví dụ

Tạo số liệu giả bằng đoạn đầu của [ví dụ chạy thử](README.md#chạy-thử-trong-vài-phút), rồi lưu cấu hình thành `config.yaml` ở cùng thư mục:

```yaml
input:
  format: csv
  path: weather/
  metadata: stations.csv
  variables:
    pr: {name: rain, units: mm d-1}
    tasmax: {name: tmax, units: degC}
    tasmin: {name: tmin, units: degC}
reference_period: [1981, 2010]
indices:
  - id: rx5day
  - id: spi
    scales: [1, 3]
  - id: hot_days
    threshold: 35
  - id: aep_rx1day
    percent: [5, 10]
output: {path: results/}
```

```bash
uv run climate-indicate validate config.yaml
uv run climate-indicate run config.yaml
```

Kết quả nằm trong `results/`: mỗi chỉ số một tệp và `manifest.json`. Từ Python, `run` làm đúng việc của lệnh đó:

```python
from pathlib import Path

from climate_indicate.runner import run

manifest = run(Path("config.yaml"))
```

Nếu đã chạy lệnh `run` trước đó, đổi `output.path` hoặc dọn `results/` trước.

Để dùng phần `input` của tệp YAML rồi tự gọi hàm:

```python
import climate_indicate as ci
from climate_indicate.config import load_config
from climate_indicate.readers import read_dataset

with read_dataset(load_config(Path("config.yaml")).input) as data:
    rx7day = ci.calculate_rx_nday(data["pr"], days=7).load()
```

## Các khóa của tệp YAML

| Khóa | Bắt buộc | Nghĩa |
|---|---|---|
| `input` | có | Kiểu số liệu, đường dẫn và các biến, xem [dưới đây](#khai-báo-input) |
| `indices` | có | Danh sách `id` và tùy chọn, xem [indices.md](indices.md). Mỗi `id` một lần |
| `output.path` | có | Thư mục kết quả |
| `year_start_month` | không, mặc định 1 | Tháng đầu của năm tính toán, 1–12. Ở miền Trung, mùa lũ kéo qua cuối năm dương lịch, nên dùng năm thủy văn |
| `reference_period` | với chỉ số cần thời kỳ tham chiếu | `[năm đầu, năm cuối]`, ít nhất 30 năm |

- Đường dẫn tương đối tính từ thư mục chứa tệp YAML.
- Khóa lạ hoặc khóa lặp lại là lỗi.
- Khi có `reference_period`, số liệu phải phủ từ ngày đầu đến ngày cuối của thời kỳ đó, kể cả khi không chỉ số nào dùng tới.

## Khai báo `input`

`name` là tên cột hoặc tên biến trong tệp. Quy tắc về tệp và đơn vị: [input-data-and-conventions.md](input-data-and-conventions.md).

- **Thư mục CSV:** như ví dụ trên. `metadata` là danh sách trạm.
- **Một tệp CSV cho mọi trạm:** `path` là tệp `.csv`. `name` bắt buộc có nhưng không được dùng; `metadata` là tùy chọn.

```yaml
input:
  format: csv
  path: daily_streamflow.csv         # date,Q_BA_0001,Q_BA_0003
  variables:
    q: {name: q, units: m3 s-1}
```

- **NetCDF:** mọi biến trong một tệp (`input.path`) hoặc mỗi biến một tệp (`path` của biến). `units` chỉ cần khi tệp không ghi đơn vị.

```yaml
input:
  format: netcdf
  variables:
    tasmax: {name: tasmax, path: tasmax_day.nc}
    tasmin: {name: tasmin, path: tasmin_day.nc}
```

## Các lệnh

| Lệnh | Việc làm | In ra khi thành công |
|---|---|---|
| `climate-indicate validate config.yaml` | Kiểm tra tệp YAML, không đọc số liệu | không in gì |
| `climate-indicate run config.yaml` | Tính mọi chỉ số và ghi kết quả | đường dẫn `manifest.json` |
| `climate-indicate check config.yaml days.csv` | Liệt kê ngày có nhiệt độ đáng ngờ của trạm | đường dẫn tệp CSV vừa ghi |

Chạy qua uv: `uv run climate-indicate ...`. Mã thoát là `0` khi thành công, `1` khi có lỗi (nội dung lỗi ở stderr) và `2` khi gõ sai lệnh.

`validate` chỉ xem tệp YAML. Đường dẫn sai, cột thiếu hay giá trị vô lý chỉ hiện ra khi `run`.

## `run`: thư mục kết quả

- Thư mục `output.path` phải chưa có hoặc đang rỗng. Kết quả cũ không bao giờ bị ghi đè.
- Kết quả được ghi vào một thư mục tạm bên cạnh, xong hết mới đổi tên. Khi có lỗi, không có kết quả dở dang.

| Đầu vào | Tệp cho mỗi chỉ số | Cột hoặc chiều đầu tiên |
|---|---|---|
| CSV | `<id>.csv`, dạng bảng dài | `time,station`; `flow_duration` dùng `exceedance`, `aep_*` dùng `aep` thay cho `time` |
| NetCDF | `<id>.nc` | giống trên, cộng các chiều của lưới |

Trong CSV, ngày có dạng `YYYY-MM-DD`, giá trị không xác định là ô trống và mã trạm giữ nguyên dạng chữ. `time` là ngày đầu của năm hoặc tháng.

`manifest.json` ghi cấu hình đã đọc, đường dẫn đầu vào, danh sách tệp kết quả và phiên bản của Python, `climate-indicate`, `xclim`, `climate-indices`, `xarray`, `numpy`, `scipy`. Giữ tệp này để tính lại được kết quả.

## `check`: ngày có nhiệt độ đáng ngờ

Lệnh cần đầu vào CSV có ít nhất một trong `tasmax`, `tasmin`, `tas`. Nó không sửa và không xóa số liệu; người dùng tự xem. Tệp ghi ra phải chưa có.

Cột `reason` ghi lý do:

| Lý do | Nghĩa |
|---|---|
| `tasmax <= tasmin` | Tmax không cao hơn Tmin |
| `<biến> far from normal` | Lệch hơn 6 lần độ lệch chuẩn bền vững (tính từ trung vị độ lệch tuyệt đối, tối thiểu 0,5 °C) so với trung vị của 15 ngày quanh ngày đó trong mọi năm; cần ít nhất 30 giá trị |
| `<biến> jump` | Cao hơn, hoặc thấp hơn, cả hôm trước lẫn hôm sau trên 10 °C |

Các cột `<biến>_normal` là trung vị nói trên. Đợt nóng hoặc lạnh thật cũng có thể nằm trong danh sách. Ví dụ với lỗi cài sẵn: [temperature-indices.md](../temperature-indices.md).

## Tốc độ và bộ nhớ

Đầu vào đến 100 MB trong bộ nhớ (khoảng 2.000 ô × 34 năm × 1 biến float32) được nạp một lần; lưới lớn hơn được đọc theo khối. Xem thêm [phần này của Python API](python-api.md#lưới-lớn-tốc-độ-và-bộ-nhớ).

## Lỗi của tệp YAML

| Thông báo chứa | Cách xử lý |
|---|---|
| `Output directory is not empty` | Đổi `output.path` hoặc tự dọn thư mục cũ |
| `Extra inputs are not permitted` | Khóa YAML viết sai tên hoặc đặt sai chỗ |
| `requires variable` | Khai báo biến còn thiếu trong `input.variables` |
| `requires 'reference_period'` | Thêm `reference_period` |

Lỗi của số liệu: [bảng này](input-data-and-conventions.md#lỗi-thường-gặp).
