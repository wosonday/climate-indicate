# Chạy climate-indicate với kịch bản biến đổi khí hậu

Tên tệp và tên mô hình trong các ví dụ chỉ để minh họa.

## Các bước

1. **Hiệu chỉnh sai lệch trước.** climate-indicate không hiệu chỉnh số liệu mô hình.
2. **Nối quá khứ và tương lai thành một chuỗi** cho mỗi mô hình và mỗi kịch bản, ví dụ `historical` 1980–2014 và `ssp245` 2015–2100. Chỉ số cần `reference_period` phải thấy cả hai giai đoạn, vì ngưỡng lấy từ quá khứ.
3. **Giữ một thời kỳ tham chiếu trong quá khứ**, ví dụ `[1981, 2010]`. Không đặt lại cho tương lai, nếu không phần lớn mức thay đổi sẽ bị che mất.
4. **Chạy riêng từng mô hình.** Lấy trung vị và khoảng dao động của **chỉ số** sau khi tính.
5. **So các giai đoạn dài bằng nhau**, khoảng 30 năm. Với AEP, chạy một lần cho mỗi giai đoạn bằng `period`.

```yaml
input:
  format: netcdf
  variables:
    tasmax: {name: tasmax, path: model_tasmax.nc, units: degC}   # 1980-2100
    tasmin: {name: tasmin, path: model_tasmin.nc, units: degC}
reference_period: [1981, 2010]
indices:
  - id: hot_days
  - id: tx90p
  - id: aep_txx
    percent: [10]
    period: [2071, 2100]
output: {path: results/ssp245_end/}
```

Với dòng chảy, đặt mỗi mô hình và kịch bản vào một cột của cùng một tệp CSV (`date,CanESM5|ssp245,...`). Một lần chạy tính hết.

## Lỗi dễ gặp

- **Dùng chuỗi trung bình các mô hình (Ensemble) để tính cực đoan.** Trung bình từng ngày san phẳng đỉnh lũ và ngày nóng. Các mô hình có lũ vào những ngày khác nhau, nên đỉnh lũ của chuỗi trung bình thấp hơn nhiều so với đỉnh lũ của từng mô hình.
- **Không xem đỉnh lũ mô phỏng.** climate-indicate chỉ dừng khi lưu lượng âm hoặc trên 400.000 m³/s, và một cột sai làm cả lần chạy dừng. Nên so đỉnh với lũ lịch sử trước.
- **Đọc `tx90p`, `wsdi` tương lai như một đợt nắng nóng.** `tx90p` là % số ngày nóng hơn ngưỡng của quá khứ; `wsdi` chỉ đếm những ngày như vậy nằm trong chuỗi từ 6 ngày trở lên.
- **Hiệu chỉnh riêng Tmax và Tmin** có thể làm một số ngày có Tmax < Tmin. `dtr` bỏ các ngày này.
- **AEP trong giai đoạn đang ấm lên** mô tả chung cả giai đoạn, không phải riêng những năm cuối, vì GEV giả định khí hậu không đổi.
