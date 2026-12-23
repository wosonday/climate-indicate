# Dòng lệnh

[Mục lục](README.md) · [Số liệu và YAML](input-data-and-conventions.md) · [Chỉ số](indices.md) · [Python](python-api.md)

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

- Đầu vào đến 100 MB trong bộ nhớ (khoảng 2.000 ô × 34 năm × 1 biến float32) được nạp một lần. Lưới lớn hơn được đọc theo khối, không nạp hết cùng lúc, nhưng chậm hơn nhiều với chỉ số theo tháng (`spi`, `sri`, `vpd`, `hurs_mean`, `spi_drought`, `sri_drought`).
- Chỉ số phân vị theo ngày (`tx90p`, `tn10p`, `tx10p`, `tn90p`, `wsdi`, `csdi`) tốn bộ nhớ nhất: 3,2 GB cho 100 MB đầu vào.
- Nên thử trên một vùng nhỏ trước khi chạy cả lưới.

## Lỗi thường gặp

| Thông báo chứa | Cách xử lý |
|---|---|
| `Output directory is not empty` | Đổi `output.path` hoặc tự dọn thư mục cũ |
| `Extra inputs are not permitted` | Khóa YAML viết sai tên hoặc đặt sai chỗ |
| `requires variable` | Khai báo biến còn thiếu trong `input.variables` |
| `requires 'reference_period'` | Thêm `reference_period` |
| `Data must cover the full reference period` | Chuỗi số liệu ngắn hơn thời kỳ tham chiếu |
| `Missing ... units` hoặc `Invalid ... units` | Khai báo `units` cho biến trong YAML |
| `outside`, `negative precipitation` | Số liệu có giá trị vô lý, thường là mã thiếu như `-99`; để ô trống hoặc `NA` |
| `are the two swapped?` | `tasmax` và `tasmin` có thể bị khai báo ngược |
| `rows have more fields than the header` | Tệp CSV có dấu phẩy thập phân hoặc thừa cột |
