# Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG

Chương trình Python gồm:

| File | Vai trò |
|---|---|
| `jpeg_core.py` | Lõi tính toán: bảng lượng tử hóa, nén/giải nén JPEG (Pillow/libjpeg), DCT, MSE, PSNR, SSIM, histogram, Canny, so sánh biên, lọc làm mượt/làm sắc, cân bằng histogram |
| `app.py` | Giao diện web (Streamlit): kéo thanh quality, xem kết quả ngay |
| `khao_sat.py` | Quét nhiều mức quality, xuất `ket_qua_<chế độ>.csv`, `bieu_do_<chế độ>.png` và ảnh nén (không cần giao diện) |
| `samples/` | Ảnh mẫu PNG chưa nén |
| `requirements.txt` | Danh sách thư viện cần cài |

## 1. Cài thư viện (một lần)

Mở terminal trong VS Code (**Terminal → New Terminal**) tại thư mục `C:\XLA`:

```
pip install -r requirements.txt
```

Nếu máy có nhiều bản Python, dùng `python -m pip install -r requirements.txt`.

## 2. Chạy giao diện web

```
streamlit run app.py
```

Trình duyệt tự mở trang `http://localhost:8501`. Dừng chương trình: bấm `Ctrl + C` trong terminal.
Nếu báo không tìm thấy lệnh `streamlit`, chạy: `python -m streamlit run app.py`.

**Trong giao diện:**

- Thanh bên trái: chọn ảnh mẫu hoặc tải ảnh lên; chọn đặt bảng Q **theo quality** hoặc **bước đều k**; kéo thanh trượt.
- Hàng chỉ số: dung lượng gốc, dung lượng JPEG, CR, bpp, MSE, PSNR, SSIM.
- Các tab:
  1. **Ảnh gốc và ảnh nén** – đặt cạnh nhau, có phóng to vùng nhiều biên, tải ảnh JPEG về.
  2. **Bảng lượng tử hóa** – bảng Q đang dùng, tỷ lệ hệ số AC bị làm tròn về 0.
  3. **Ảnh sai số** – |gốc − nén|, MSE vùng sát biên so với vùng phẳng, histogram sai số, chỉ số khối.
  4. **Histogram** – histogram mức xám gốc/nén; histogram hệ số DCT tại vị trí (u,v) tự chọn.
  5. **Phát hiện biên** – biên còn giữ (trắng), biên bị mất (cam), biên giả (xanh); Recall, Precision.
  6. **Lọc ảnh** – áp lên ảnh đã nén, so sánh chỉ số với ảnh gốc:
     - *Làm mượt* (trung bình, Gauss, trung vị, song phương) để giảm nhiễu khối; có nút quét PSNR trước/sau lọc theo quality.
     - *Làm sắc nét* (Laplacian, unsharp mask) và bản đồ biên sau làm sắc.
     - *Cân bằng histogram* (toàn cục, CLAHE): histogram + CDF trước/sau, ảnh phóng to cho thấy nhiễu nén lộ rõ.
  7. **Quét nhiều mức quality** – bảng số liệu, tải CSV, đồ thị CR, PSNR, tỷ lệ hệ số 0, tỷ lệ giữ biên, đường tốc độ – méo.
  8. **Công thức** – các công thức chính.

## 3. Chạy khảo sát hàng loạt (cho báo cáo)

```
python khao_sat.py                                   # mọi ảnh trong samples/, 15 mức quality
python khao_sat.py --anh samples/coffee.png          # một ảnh
python khao_sat.py --che-do flat --gia-tri 1 4 8 16 32 64 128 255   # bước lượng tử đều k
python khao_sat.py --xam                             # chuyển ảnh sang xám
python khao_sat.py --loc gauss trungvi unsharp canbang   # chỉ chạy một số bộ lọc
python khao_sat.py --co-loc 5                        # cỡ cửa sổ lọc làm mượt 5x5
python khao_sat.py --khong-loc                       # bỏ phần lọc ảnh
```

Bộ lọc có sẵn: `trungbinh`, `gauss`, `trungvi`, `songphuong` (làm mượt), `laplacian`, `unsharp` (làm sắc nét),
`canbang`, `clahe` (cân bằng histogram). Mặc định chạy tất cả.

Kết quả nằm trong `ketqua/<tên ảnh>/`: `ket_qua_<chế độ>.csv` (mở được bằng Excel), `bieu_do_<chế độ>.png`, và ảnh nén ở từng mức.
Phần lọc ảnh thêm: `ket_qua_loc_<chế độ>.csv` (mỗi dòng = một mức nén × một bộ lọc), `bieu_do_loc_<chế độ>.png`
(PSNR, chỉ số khối, biên giả, độ sắc nét theo từng bộ lọc) và `histogram_can_bang_<chế độ>.png`
(histogram + CDF trước/sau cân bằng ở mức nén nhẹ, vừa, mạnh). Với cân bằng histogram, MSE/PSNR được tính so với
ảnh gốc đã cân bằng cùng cách.

## Ghi chú thiết lập

- Nén bằng Pillow (thư viện libjpeg), **4:4:4** (không lấy mẫu con màu) để sai số chỉ do lượng tử hóa.
- Ngưỡng Canny tính bằng Otsu trên ảnh gốc và dùng chung cho mọi mức nén; so khớp biên với dung sai 1 điểm ảnh.
- Nên dùng ảnh gốc PNG/BMP; ảnh JPEG làm đầu vào sẽ thành nén hai lần.
