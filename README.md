# climate-indicate

Công cụ tính các chỉ số về mưa, hạn, nhiệt độ, độ ẩm và dòng chảy từ số liệu ngày của trạm hoặc lưới, dùng từ **Python**.

Số liệu vào là bảng pandas, mảng NumPy hoặc xarray, hay tệp CSV, Parquet, NetCDF, Zarr. Mọi đường vào đều qua cùng một bước tiền xử lý: xếp ngày, đổi mã thiếu, đổi đơn vị, kiểm tra giá trị. Vì vậy cùng số liệu thì cùng kết quả, dù ở định dạng nào.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/images/rainfall-to-spi-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/rainfall-to-spi-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rainfall-to-spi-dark.gif">
  <img src="docs/images/rainfall-to-spi-light.gif" width="100%" alt="Tổng mưa 3 tháng và SPI-3 giai đoạn 2003–2010 trên số liệu giả; đợt hạn dài nhất trong hình kéo dài 4 tháng, từ 10/2005 đến 1/2006">
</picture>

Ví dụ với số liệu giả: tổng mưa 3 tháng (trên) được so với cùng tháng trong kỳ tham chiếu 1981–2010 để ra SPI-3 (dưới). Tháng có SPI-3 từ −1 trở xuống là tháng hạn.

Bản tương tác: tải repo về rồi mở [`docs/visuals/rainfall-to-spi/page.html`](docs/visuals/rainfall-to-spi/page.html) bằng trình duyệt.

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

Hai lệnh trên đã cài sẵn `pyarrow` (đọc Parquet) và `zarr`. Khi cài gói này vào một dự án khác, hai thư viện đó là tùy chọn:

```bash
uv add "climate-indicate[parquet,zarr] @ git+https://github.com/wosonday/climate-indicate"
```

Nếu đã có sẵn mã nguồn trên máy, thay phần sau `@` bằng đường dẫn tới thư mục đó.

## Dùng thử

Lưu thành `try_it.py` rồi chạy `uv run python try_it.py`. Số liệu là giả.

```python
import numpy as np
import pandas as pd

import climate_indicate as ci

# Made-up daily rain: days in the index, one column per station
days = pd.date_range("1981-01-01", "2012-12-31", name="date")
rain = np.random.default_rng(1).gamma(0.2, 30, (days.size, 2)).round(1)
table = pd.DataFrame(rain, days, ["HUE", "DANANG"])

pr = ci.prepare(table, "pr", "mm d-1", missing=[-99])  # days, units and values checked
rx5day = ci.calculate_rx_nday(pr, days=5)              # an xarray.Dataset
print(rx5day.to_dataframe().head())
rx5day.to_netcdf("rx5day.nc")

levels = ci.calculate_aep(rx5day["rx5day"], [5, 10])   # 5% and 10% a year
print(levels.to_dataframe())

# The same data from a file
table.to_csv("rain.csv")
pr = ci.read_station_table("rain.csv", "pr", "mm d-1")["pr"]
```

## Tài liệu

- [Mục lục hướng dẫn, với ví dụ đầy đủ hơn](docs/user-guide/README.md)
- [Đưa số liệu vào và gọi hàm từ Python](docs/user-guide/python-api.md)
- [Quy tắc của số liệu và từng loại tệp](docs/user-guide/input-data-and-conventions.md)
- [Công thức và quy tắc của từng chỉ số](docs/user-guide/indices.md)
- [Chọn, tìm và dùng Tmax, Tmin](docs/temperature-indices.md)
- [Chạy với kịch bản biến đổi khí hậu](docs/climate-scenarios.md)
- [Chạy bằng tệp YAML và dòng lệnh](docs/user-guide/yaml-and-cli.md)

## Dựng lại hình minh họa

Sửa [`page.html`](docs/visuals/rainfall-to-spi/page.html) rồi chạy lệnh sau để tạo lại SVG và GIF, mỗi loại có bản nền sáng và nền tối. Cần Chrome hoặc Edge và Node 22 trở lên.

```bash
uv run --no-project --with pillow python docs/visuals/export_readme.py docs/visuals/rainfall-to-spi/page.html docs/images/rainfall-to-spi
```
