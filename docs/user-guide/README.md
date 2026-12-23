# Hướng dẫn sử dụng climate-indicate

`climate-indicate` tính các chỉ số mưa, nhiệt độ, độ ẩm, hạn và dòng chảy từ số liệu **ngày**, bằng một tệp YAML và một lệnh, hoặc từ Python.

| Bạn cần | Đọc |
|---|---|
| Chạy lệnh, đọc tệp kết quả, xử lý lỗi | [cli.md](cli.md) |
| Chuẩn bị số liệu, đơn vị, viết tệp YAML | [input-data-and-conventions.md](input-data-and-conventions.md) |
| Tra công thức, đơn vị, mặc định của từng chỉ số | [indices.md](indices.md) |
| Gọi hàm từ Python | [python-api.md](python-api.md) |
| Chọn Tmax, Tmin, tìm ngày sai trong số liệu trạm | [../temperature-indices.md](../temperature-indices.md) |
| Chạy với kịch bản biến đổi khí hậu | [../climate-scenarios.md](../climate-scenarios.md) |

## Chạy thử trong vài phút

Cài đặt theo [README.md](../../README.md), rồi lưu đoạn sau thành `make_example.py`. Nó tạo 32 năm số liệu giả cho hai trạm.

```python
from pathlib import Path

import numpy as np
import pandas as pd

days = pd.date_range("1981-01-01", "2012-12-31")
rng = np.random.default_rng(1)
season = 5 * np.sin(2 * np.pi * (days.day_of_year.to_numpy() - 100) / 365.25)
Path("weather").mkdir(exist_ok=True)
for station in ("HUE", "DANANG"):
    mean = 25 + season + rng.normal(0, 1.5, days.size)
    pd.DataFrame(
        {
            "date": days.strftime("%Y-%m-%d"),
            "rain": np.where(rng.random(days.size) < 0.6, 0, rng.gamma(0.8, 15, days.size)).round(1),
            "tmax": (mean + rng.uniform(3, 8, days.size)).round(1),
            "tmin": (mean - rng.uniform(2, 6, days.size)).round(1),
        }
    ).to_csv(f"weather/{station}.csv", index=False)
pd.DataFrame(
    {"id": ["HUE", "DANANG"], "name": ["Huế", "Đà Nẵng"], "lat": [16.43, 16.07], "lon": [107.58, 108.2]}
).to_csv("stations.csv", index=False)
```

Lưu cấu hình thành `config.yaml` ở cùng thư mục:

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

Chạy:

```bash
uv run python make_example.py
uv run climate-indicate validate config.yaml
uv run climate-indicate run config.yaml
```

Kết quả nằm trong `results/`: `rx5day.csv`, `spi.csv`, `hot_days.csv`, `aep_rx1day.csv` và `manifest.json`.
