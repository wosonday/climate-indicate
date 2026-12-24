# Các chỉ số

[Mục lục](README.md) · [Python](python-api.md) · [Số liệu](input-data-and-conventions.md) · [YAML và dòng lệnh](yaml-and-cli.md)

`id` là tên trong tệp YAML và thường cũng là tên cột kết quả. Các hàm nằm trong `climate_indicate`; `ref` là thời kỳ tham chiếu, ví dụ `(1981, 2010)`. Cột "Tùy chọn" ghi mặc định. Riêng `thresholds`, `scale`, `percent` và `exceedance` của `flow_duration` chỉ có mặc định trong YAML; trong Python phải ghi rõ.

## Quy tắc chung

- **Năm** bắt đầu từ `year_start_month` và mang tên năm nó bắt đầu. Ở miền Trung, mùa lũ kéo qua cuối năm dương lịch, nên dùng năm thủy văn.
- **Thiếu số liệu:** năm thiếu quá 15 ngày, hoặc tháng thiếu quá 3 ngày, cho `NaN`, trừ khi bảng ghi khác. Cột `<id>_missing_days` ghi số ngày thiếu; ngày nằm ngoài chuỗi ở năm đầu, năm cuối cũng là thiếu. Năm thiếu ít ngày hơn vẫn có thể bỏ sót một trận mưa lớn.
- **Cửa sổ nhiều ngày** cần đủ mọi ngày và thuộc về năm chứa ngày cuối.
- **Đợt** (ngày liên tiếp) giữ nguyên độ dài khi vắt qua đầu năm. Ngày thiếu làm đứt đợt.
- Dấu **(R)**: cần thời kỳ tham chiếu (`reference_period`). Ngưỡng chỉ lấy từ thời kỳ này, không tính lại cho tương lai.
- Phép so với ngưỡng có biên rất nhỏ để làm tròn không làm mất ngày đúng bằng ngưỡng.

## Mưa (`pr`)

"Ngày mưa" là ngày có từ 1 mm.

| `id` | Hàm | Cách tính | Đơn vị | Tùy chọn |
|---|---|---|---|---|
| `rx1day`, `rx3day`, `rx5day` | `calculate_rx_nday(pr, days=1)`, `days=3`, `days=5` | Tổng mưa lớn nhất của 1, 3, 5 ngày liền | mm | |
| `prcptot` | `calculate_prcptot(pr)` | Tổng mưa của các ngày mưa | mm | |
| `sdii` | `calculate_sdii(pr)` | Mưa trung bình một ngày mưa | mm/ngày | |
| `rain_days` | `calculate_rain_days(pr, thresholds)` | Số ngày có mưa từ mỗi ngưỡng; cột `r<ngưỡng>mm` | ngày | `thresholds`, mặc định `[10, 20, 50, 100]` mm |
| `cdd`, `cwd` | `calculate_cdd(pr)`, `calculate_cwd(pr)` | Đợt dài nhất gồm ngày dưới 1 mm; gồm ngày mưa | ngày | |
| `r95p`, `r99p` (R) | `calculate_heavy_rain(pr, ref, percentile=95)`, `percentile=99` | Mưa của các ngày vượt phân vị 95, 99 của ngày mưa tham chiếu | mm | |

`r95p` và `r99p` có thêm `_percent` (% của `prcptot`), `_days` và `_threshold` (mm). Trạm thiếu quá 20% số ngày tham chiếu cho `NaN`.

## Nhiệt độ

Cách đọc tên và chọn biến: [temperature-indices.md](../temperature-indices.md).

| `id` | Hàm | Biến | Cách tính | Đơn vị | Tùy chọn |
|---|---|---|---|---|---|
| `txx`, `txn` | `calculate_temperature_extreme(tasmax, name="txx")`, `name="txn"` | `tasmax` | Cao nhất, thấp nhất năm | °C | |
| `tnx`, `tnn` | `calculate_temperature_extreme(tasmin, name="tnx")`, `name="tnn"` | `tasmin` | Cao nhất, thấp nhất năm | °C | |
| `dtr` | `calculate_dtr(tasmin, tasmax)` | `tasmin`, `tasmax` | Trung bình năm của Tmax − Tmin; ngày Tmax < Tmin là ngày thiếu | °C | |
| `hot_days` | `calculate_hot_days(tasmax)` | `tasmax` | Số ngày từ ngưỡng trở lên | ngày | `threshold`, mặc định 35 |
| `hot_spell` | `calculate_hot_spell(tasmax)` | `tasmax` | Đợt dài nhất từ ngưỡng trở lên | ngày | `threshold`, mặc định 35 |
| `cold_days` | `calculate_cold_days(tas)` | `tas` | Số ngày từ ngưỡng trở xuống; thêm `cold_spell` là đợt dài nhất | ngày | `threshold`, mặc định 15 (rét đậm; 13 cho rét hại) |
| `tropical_nights` | `calculate_tropical_nights(tasmin)` | `tasmin` | Số đêm trên ngưỡng | ngày | `threshold`, mặc định 20 |
| `tx90p`, `tn90p` (R) | `calculate_percentile_days(tasmax, ref, name="tx90p")`, `(tasmin, ref, name="tn90p")` | `tasmax`, `tasmin` | % số ngày hợp lệ cao hơn phân vị 90 | % | |
| `tx10p`, `tn10p` (R) | `calculate_percentile_days(tasmax, ref, name="tx10p")`, `(tasmin, ref, name="tn10p")` | `tasmax`, `tasmin` | % số ngày hợp lệ thấp hơn phân vị 10 | % | |
| `wsdi` (R) | `calculate_wsdi(tasmax, ref)` | `tasmax` | Số ngày nằm trong chuỗi từ 6 ngày cao hơn phân vị 90 | ngày | |
| `csdi` (R) | `calculate_csdi(tasmin, ref)` | `tasmin` | Số ngày nằm trong chuỗi từ 6 ngày thấp hơn phân vị 10 | ngày | |

- Mỗi ngày trong năm có phân vị riêng, lấy từ 5 ngày quanh nó trong thời kỳ tham chiếu. Cần 80% giá trị; nếu không, năm chứa ngày đó cho `NaN`.
- Ngày được đánh số thứ tự trong năm, từ 1 đến 366. Khi thời kỳ tham chiếu có năm nhuận, xclim tính 365 phân vị rồi giãn đều ra 366 ngày. Vì vậy ngày 366 (31/12 của năm nhuận) dùng phân vị của ngày 365, và các ngày khác xê dịch chưa đến một ngày.
- Không dùng bootstrap, nên trị số trong chính thời kỳ tham chiếu hơi lệch.
- Với `wsdi`, `csdi`, chuỗi vắt qua đầu năm chia cho mỗi năm phần ngày của nó.

## Độ ẩm

| `id` | Hàm | Biến | Cách tính | Đơn vị | Tùy chọn |
|---|---|---|---|---|---|
| `hurs_mean` | `calculate_hurs_mean(hurs)` | `hurs` | Trung bình tháng | % | |
| `vpd` | `calculate_vpd(tas, hurs)` | `tas`, `hurs` | Trung bình tháng của (1 − RH/100) × áp suất hơi bão hòa (Sonntag, 1990) | kPa | |
| `heat_index` | `calculate_heat_index(tas, hurs)` | `tas`, `hurs` | `heat_index_max`: cao nhất năm; `heat_index_days`: số ngày từ ngưỡng trở lên | °C, ngày | `threshold`, mặc định 41 |

- Kết quả chính dùng trung bình ngày, nên thấp hơn giá trị lúc nóng nhất buổi trưa.
- Nếu đưa thêm `vpd_hourly` hoặc `heat_index_hourly`, kết quả có thêm các cột `*_hourly*`. Kết quả chính không đổi, và hai nguồn không bù cho nhau.
- Heat Index theo cách của Cơ quan Thời tiết Hoa Kỳ (hồi quy Rothfusz có hiệu chỉnh). Nó không xác định từ 20 °C trở xuống; những ngày đó hợp lệ nhưng không được đếm. Khi Heat Index dưới khoảng 27 °C, trị số có thể lệch tới 1 °C so với cách gốc, vì xclim rút gọn bước đầu của công thức; điều này không ảnh hưởng số ngày trên ngưỡng 41 °C.

## Hạn: SPI và SRI

| `id` | Hàm | Biến | Cách tính | Tùy chọn |
|---|---|---|---|---|
| `spi` (R) | `calculate_spi(pr, scales, ref)` | `pr` | Tổng mưa `scale` tháng, khớp phân phối Gamma cho từng tháng lịch rồi đổi sang phân phối chuẩn | `scales`, bắt buộc, chọn trong 1, 3, 6, 12 |
| `sri` (R) | `calculate_sri(q, scales, ref)` | `q` | Như `spi`, trên dòng chảy tháng | `scales`, như trên |
| `spi_drought`, `sri_drought` (R) | `calculate_spi_drought(pr, scale, ref)`, `calculate_sri_drought(q, scale, ref)` | `pr`; `q` | Tóm tắt từng năm của SPI, SRI ở một thang | `scale`, mặc định 3 |

- Tháng thiếu dù một ngày cho `NaN`, kéo theo mọi cửa sổ chứa tháng đó. Cột `_valid_fraction` là tỷ lệ ngày hợp lệ của cửa sổ.
- Với cả SPI và SRI, một tháng lịch cho `NaN` ở mọi năm khi có dưới 80% số năm tham chiếu hợp lệ, hoặc khi tổng tích lũy bằng 0 ở hơn nửa số năm tham chiếu hợp lệ (nếu không, tháng khô sẽ có trị số dương, tức là "ẩm").
- Tháng lịch có tổng tích lũy giống hệt nhau ở mọi năm tham chiếu, như lưu lượng xả cố định của hồ chứa, cũng cho `NaN`: không có mức dao động nào để so sánh.
- Cột của `*_drought`: `_months`, `_severe_months`, `_extreme_months` (số tháng từ -1, -1,5, -2 trở xuống), `_longest` (đợt dài nhất từ -1 trở xuống, tháng), `_severity` (tổng độ lớn của các tháng đó), `_lowest` và `_missing_months`. Năm có tháng không xác định cho `NaN`.

## Dòng chảy (`q`)

| `id` | Hàm | Cách tính | Đơn vị | Tùy chọn |
|---|---|---|---|---|
| `q_mean` | `calculate_q_mean(q)` | Trung bình năm | m³/s | |
| `q_max`, `q3max`, `q7max` | `calculate_q_highest(q, days=1)`, `days=3`, `days=7` | Trung bình 1, 3, 7 ngày lớn nhất năm | m³/s | |
| `q_min`, `q7min`, `q30min` | `calculate_q_lowest(q, days=1)`, `days=7`, `days=30` | Trung bình 1, 7, 30 ngày nhỏ nhất năm | m³/s | |
| `q5`, `q10`, `q90`, `q95` | `calculate_q_exceeded(q, percent=5)`, `percent=10`, `percent=90`, `percent=95` | Lưu lượng bị vượt trong 5, 10, 90, 95% số ngày của năm (vị trí Weibull m/(n+1)) | m³/s | |
| `flashiness` | `calculate_flashiness(q)` | Richards-Baker: tổng trị tuyệt đối của thay đổi so với ngày trước / tổng lưu lượng; chỉ tính ngày có ngày trước hợp lệ | 1 | |
| `bfi` | `calculate_bfi(q)` | Tỷ lệ dòng chảy nền, cực tiểu trơn của Viện Thủy văn Anh (khối 5 ngày, hệ số 0,9) | 1 | |
| `flow_duration` | `calculate_flow_duration(q, exceedance)` | Đường duy trì lưu lượng của cả chuỗi | m³/s | `exceedance`, mặc định `[1, 5, 10, 20, …, 90, 95, 99]` % |
| `high_flow` (R) | `calculate_high_flow(q, ref)` | Lưu lượng trên mức bị vượt trong `exceedance` % số ngày tham chiếu | xem dưới | `exceedance`, mặc định 5 |
| `low_flow` (R) | `calculate_low_flow(q, ref)` | Lưu lượng dưới mức đó | xem dưới | `exceedance`, mặc định 95 |

- `bfi` cho `NaN` khi hơn 10% số ngày của năm không xác định được dòng chảy nền (`bfi_undefined_days`). Nó khác `base_flow_index` của xclim.
- `flow_duration` cho `NaN` khi trạm có dưới 80% ngày hợp lệ giữa ngày đo đầu và ngày đo cuối của nó.
- Cột của `high_flow`, `low_flow`: `_days`, `_events` (số đợt), `_spell` (đợt dài nhất, ngày), `_volume` (triệu m³ vượt hoặc thiếu so với ngưỡng) và `_threshold`. Hai đợt tách nhau khi có ít nhất 5 ngày không vượt ngưỡng ở giữa; mỗi đợt thuộc năm nó bắt đầu.
- `high_flow`, `low_flow` cho `NaN` khi trạm có dưới 80% số ngày tham chiếu hợp lệ.
- Với `exceedance` 95, sông cạn trên 5% số ngày tham chiếu có ngưỡng `low_flow` bằng 0, nên không có ngày nào dưới ngưỡng.

## Trị số theo xác suất năm (AEP)

AEP 5% là trị số có 5% khả năng bị vượt trong một năm bất kỳ, trung bình 20 năm một lần.

| `id` | Hàm | Trị số năm được dùng | Phía |
|---|---|---|---|
| `aep_rx1day`, `aep_rx3day`, `aep_rx5day` | `calculate_aep(rx1day["rx1day"], percent)` | `rx1day`, `rx3day`, `rx5day` | cao |
| `aep_txx` | `calculate_aep(txx["txx"], percent)` | `txx` | cao |
| `aep_q_max`, `aep_q3max`, `aep_q7max` | `calculate_aep(q_max["q_max"], percent)` | `q_max`, `q3max`, `q7max` | cao |
| `aep_tnn` | `calculate_aep(tnn["tnn"], percent)` | `tnn` | thấp |
| `aep_q7min`, `aep_q30min` | `calculate_aep(q7min["q7min"], percent)` | `q7min`, `q30min` | thấp; `aep_q7min` 10% là 7Q10 |

- Tùy chọn: `percent`, mặc định `[1, 2, 5, 10, 20, 50]`; `period`, ví dụ `[1981, 2010]`, ít nhất 20 năm, mặc định mọi năm. Trong tên hàm trên, `rx1day`, `txx`… là kết quả của hàm tính trị số năm tương ứng.
- Phía được chọn theo tên chuỗi: `tnn`, `txn`, `q_min`, `q7min`, `q30min`… lấy phía thấp, tức là khả năng một năm bằng hoặc thấp hơn trị số đó; mọi tên khác lấy phía cao. `is_lowest=True` hoặc `False` để tự chọn.
- Phân phối GEV khớp bằng L-moments. Dưới 20 năm hợp lệ cho `NaN`; cột `_years` ghi số năm đã dùng.
- Trị số hiếm hơn nhiều so với độ dài chuỗi (như 1% từ 30 năm) là ngoại suy, sai số lớn. Chương trình không cho khoảng tin cậy.
- `q5` nói về % số **ngày** trong năm, AEP nói về % số **năm**.
