# climate-indicate

Công cụ tính các chỉ số về mưa, hạn, nhiệt độ, độ ẩm và dòng chảy từ số liệu ngày của trạm (CSV) hoặc lưới (NetCDF), dùng từ **Python**. Cùng một định nghĩa chỉ số cho kết quả nhất quán giữa hai định dạng đầu vào.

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

## Dùng thử

Lưu thành `try_it.py` rồi chạy `uv run python try_it.py`. Số liệu là giả.

```python
import numpy as np
import pandas as pd

import climate_indicate as ci

# Made-up daily rain, one column per station
days = pd.date_range("1981-01-01", "2012-12-31", name="date")
rain = np.random.default_rng(1).gamma(0.2, 30, (days.size, 2)).round(1)
pd.DataFrame(rain, days, ["HUE", "DANANG"]).to_csv("rain.csv")

data = ci.read_station_table("rain.csv", "pr", "mm d-1")   # units are checked
rx5day = ci.calculate_rx_nday(data["pr"], days=5)          # an xarray.Dataset
print(rx5day.to_dataframe().head())
rx5day.to_netcdf("rx5day.nc")

levels = ci.calculate_aep(rx5day["rx5day"], [5, 10])       # 5% and 10% a year
print(levels.to_dataframe())
```

## Tài liệu

- [Mục lục hướng dẫn, với ví dụ đầy đủ hơn](docs/user-guide/README.md)
- [Đọc số liệu và gọi hàm từ Python](docs/user-guide/python-api.md)
- [Chuẩn bị số liệu đầu vào](docs/user-guide/input-data-and-conventions.md)
- [Công thức và quy tắc của từng chỉ số](docs/user-guide/indices.md)
- [Chọn, tìm và dùng Tmax, Tmin](docs/temperature-indices.md)
- [Chạy với kịch bản biến đổi khí hậu](docs/climate-scenarios.md)
- [Chạy bằng tệp YAML và dòng lệnh](docs/user-guide/yaml-and-cli.md)
