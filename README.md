# climflow

Công cụ tính các chỉ số về mưa, hạn, nhiệt độ, độ ẩm và dòng chảy từ số liệu ngày của trạm (CSV) hoặc lưới (NetCDF), bằng một tệp cấu hình YAML và một dòng lệnh. Cùng một định nghĩa chỉ số cho kết quả nhất quán giữa hai định dạng đầu vào.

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

## Cách chạy

```bash
uv run climflow validate config.yaml
uv run climflow run config.yaml
```

Chưa có số liệu? Làm theo [ví dụ chạy thử](docs/user-guide/README.md#chạy-thử-trong-vài-phút).

## Tài liệu

- [Mục lục hướng dẫn](docs/user-guide/README.md)
- [Dòng lệnh và tệp kết quả](docs/user-guide/cli.md)
- [Số liệu đầu vào và tệp YAML](docs/user-guide/input-data-and-conventions.md)
- [Công thức và quy tắc của từng chỉ số](docs/user-guide/indices.md)
- [Gọi từ Python](docs/user-guide/python-api.md)
- [Chọn, tìm và dùng Tmax, Tmin](docs/temperature-indices.md)
- [Chạy với kịch bản biến đổi khí hậu](docs/climate-scenarios.md)

Thiết kế và lý do của các quy tắc: [design.md](docs/superpowers/specs/2026-12-22-climate-index-toolkit-design.md).
