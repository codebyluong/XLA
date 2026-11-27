<div align="center">

# 🖼️ Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG

**Đề tài môn Xử lý ảnh** — thay đổi bảng lượng tử hóa, nén JPEG thật bằng libjpeg và đo định lượng
dung lượng, sai số, biên, nhiễu khối, histogram; thử các bộ lọc hậu xử lý để giảm nhiễu nén.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/ki%E1%BB%83m%20th%E1%BB%AD-56%2F56%20%C4%91%E1%BA%A1t-2EA44F)

<img src="docs/phong_to.png" alt="Phóng to vùng nhiều biên ở các mức quality" width="900">

<sub>Cùng một vùng ảnh ở quality 75 → 20 → 5: dung lượng giảm mạnh, nhiễu khối 8×8 xuất hiện rõ dần.</sub>

</div>

---

## 📑 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Tính năng](#-tính-năng)
- [Cài đặt](#%EF%B8%8F-cài-đặt)
- [Sử dụng](#-sử-dụng)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Thuật toán](#-thuật-toán)
- [Kết quả](#-kết-quả)
- [Kiểm thử](#-kiểm-thử)
- [Tài liệu](#-tài-liệu)

## 💡 Giới thiệu

Trong quy trình nén JPEG, **lượng tử hóa là bước duy nhất làm mất thông tin**: mỗi hệ số DCT được chia cho
một phần tử của bảng Q rồi làm tròn. Chương trình cho phép điều khiển bảng Q, nén ảnh thật và trả lời các câu hỏi:

- Bảng Q lớn dần thì **dung lượng** giảm bao nhiêu, **chất lượng** (MSE, PSNR, SSIM) giảm thế nào?
- **Chi tiết nào** bị mất trước: biên, kết cấu, vùng phẳng hay màu?
- Khi nào xuất hiện **nhiễu khối** và **nhiễu vòng**? **Lọc ảnh** sau giải nén có khắc phục được không?

<p align="center"><img src="docs/luong_jpeg.png" alt="Luồng nén JPEG" width="820"></p>

## ✨ Tính năng

| | Tính năng |
|---|---|
| 🎚️ | Hai cách đặt bảng Q: **theo quality** (bảng chuẩn Annex K × hệ số tỉ lệ, giống libjpeg) hoặc **bước đều k** cho cả 64 hệ số |
| 🗜️ | Nén/giải nén **JPEG thật** bằng Pillow (libjpeg), chế độ 4:4:4 để sai số chỉ do lượng tử hóa |
| 🔬 | Mô phỏng **DCT → lượng tử → IDCT** bằng NumPy để xem từng hệ số, tỷ lệ hệ số AC bị làm tròn về 0 |
| 📏 | Thước đo: **CR, bpp, MSE, PSNR, SSIM**, MSE vùng biên / vùng phẳng, chỉ số khối, độ sắc nét |
| 🧭 | Phát hiện biên **Canny** (ngưỡng Otsu từ ảnh gốc), so khớp có dung sai: biên còn giữ / bị mất / biên giả |
| 📊 | Histogram mức xám, histogram hệ số DCT tại vị trí (u,v) bất kỳ |
| 🧹 | Hậu xử lý: làm mượt (trung bình, Gauss, trung vị, song phương), làm sắc (Laplacian, unsharp), cân bằng histogram (HE, CLAHE) |
| 🌐 | Giao diện web **Streamlit** với 8 tab; công cụ dòng lệnh xuất **CSV + biểu đồ** cho báo cáo |

## ⚙️ Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
git clone https://github.com/codebyluong/XLA.git
cd XLA
pip install -r requirements.txt
```

> Nếu máy có nhiều bản Python, dùng `python -m pip install -r requirements.txt`.

## 🚀 Sử dụng

### 1. Giao diện web

```bash
streamlit run app.py        # hoặc: python -m streamlit run app.py
```

Trình duyệt mở `http://localhost:8501`. Chọn ảnh mẫu hoặc tải ảnh lên ở thanh bên, chọn cách đặt bảng Q và kéo thanh trượt.

<details>
<summary><b>Các tab trong giao diện</b></summary>

| Tab | Nội dung |
|---|---|
| 1. Ảnh gốc và ảnh nén | Đặt cạnh nhau, phóng to vùng nhiều biên, tải ảnh JPEG |
| 2. Bảng lượng tử hóa | Bảng Q đang dùng, tỷ lệ hệ số AC bị làm tròn về 0 |
| 3. Ảnh sai số | \|gốc − nén\|, MSE vùng biên / vùng phẳng, histogram sai số, chỉ số khối |
| 4. Histogram | Histogram mức xám gốc / nén; histogram hệ số DCT tại (u,v) |
| 5. Phát hiện biên | Biên còn giữ (trắng), bị mất (cam), biên giả (xanh); Recall, Precision |
| 6. Lọc ảnh | Làm mượt, làm sắc nét, cân bằng histogram; so sánh trước / sau lọc |
| 7. Quét nhiều mức quality | Bảng số liệu, tải CSV, đồ thị CR, PSNR, đường tốc độ – méo |
| 8. Công thức | Tóm tắt các công thức |

</details>

### 2. Khảo sát hàng loạt (cho báo cáo)

```bash
python khao_sat.py                                    # mọi ảnh trong samples/, 15 mức quality
python khao_sat.py --anh samples/coffee.png           # một ảnh
python khao_sat.py --che-do flat --gia-tri 1 4 8 16 32 64 128 255   # bước lượng tử đều k
python khao_sat.py --xam                              # chuyển ảnh sang xám
python khao_sat.py --loc gauss trungvi unsharp canbang   # chỉ chạy một số bộ lọc
python khao_sat.py --co-loc 5                         # cửa sổ lọc làm mượt 5×5
python khao_sat.py --khong-loc                        # bỏ phần lọc ảnh
```

Bộ lọc: `trungbinh` `gauss` `trungvi` `songphuong` (làm mượt) · `laplacian` `unsharp` (làm sắc) · `canbang` `clahe` (cân bằng histogram).

Kết quả được ghi vào `ketqua/<tên ảnh>/`:

| File | Nội dung |
|---|---|
| `ket_qua_<chế độ>.csv` | Mỗi dòng một mức nén: dung lượng, CR, bpp, MSE, PSNR, SSIM, tỷ lệ AC = 0, recall / precision biên… |
| `bieu_do_<chế độ>.png` | 4 đồ thị: CR, PSNR, tỷ lệ AC = 0, tỷ lệ biên còn giữ |
| `ket_qua_loc_<chế độ>.csv`, `bieu_do_loc_<chế độ>.png` | Mỗi dòng một mức nén × một bộ lọc |
| `histogram_can_bang_<chế độ>.png` | Histogram + CDF trước / sau cân bằng |
| `quality_XXX.png`, `flat_XXX.png` | Ảnh giải nén ở từng mức |

## 📁 Cấu trúc dự án

```
XLA/
├── jpeg_core.py               # Lõi tính toán: bảng Q, nén JPEG, DCT, thước đo, biên, lọc, lớp Reference
├── app.py                     # Giao diện web Streamlit
├── khao_sat.py                # Khảo sát hàng loạt từ dòng lệnh
├── kiem_thu.py                # Bộ kiểm thử 4 mức, xuất file Excel
├── requirements.txt
├── samples/                   # Ảnh mẫu PNG chưa nén
├── ketqua/                    # Kết quả khảo sát (CSV, biểu đồ, ảnh nén)
├── docs/                      # Hình minh họa cho README
├── KiemThu_4_MucDo.xlsx       # Báo cáo kiểm thử
└── GiaiThich_ThuatToan.docx   # Báo cáo giải thích thuật toán
```

```mermaid
flowchart TD
    A["app.py<br/>Giao diện Streamlit"] --> C
    B["khao_sat.py<br/>Dòng lệnh: CSV + biểu đồ"] --> C
    C["jpeg_core.py<br/>Lõi tính toán"]
    C --> P["Pillow / libjpeg"]
    C --> N["NumPy"]
    C --> O["OpenCV"]
    C --> S["scikit-image (SSIM)"]
```

## 🧮 Thuật toán

<details open>
<summary><b>1. Bảng lượng tử hóa theo quality (giống libjpeg)</b></summary>

$$
S = \begin{cases} \dfrac{5000}{q} & q < 50 \\[4pt] 200 - 2q & q \ge 50 \end{cases}
\qquad
Q(u,v) = \mathrm{clip}\left( \left\lfloor \frac{Q_{50}(u,v)\cdot S + 50}{100} \right\rfloor,\ 1,\ 255 \right)
$$

Bước lượng tử nhỏ ở tần số thấp, lớn ở tần số cao (góc dưới phải), vì mắt người kém nhạy với chi tiết nhỏ.

<p align="center"><img src="docs/bang_q.png" alt="Bảng Q ở quality 90, 50, 10" width="760"></p>
</details>

<details>
<summary><b>2. DCT – lượng tử hóa – IDCT</b></summary>

$$
F = C\,(f - 128)\,C^{T}, \qquad
F_q(u,v) = \mathrm{sign}(F)\left\lfloor \frac{|F(u,v)|}{Q(u,v)} + 0.5 \right\rfloor, \qquad
f' = C^{T}\,(F_q \cdot Q)\,C + 128
$$

Ví dụ một khối 8×8 ở quality 50: sau lượng tử chỉ còn **20/64 hệ số khác 0**, toàn bộ tần số cao bị triệt tiêu.

<p align="center"><img src="docs/khoi_8x8.png" alt="Ví dụ khối 8x8" width="860"></p>
</details>

<details>
<summary><b>3. Thước đo chất lượng</b></summary>

| Thước đo | Công thức | Ý nghĩa |
|---|---|---|
| CR | $\dfrac{W \cdot H \cdot \text{số kênh}}{\text{dung lượng JPEG}}$ | Càng lớn càng nén nhiều |
| bpp | $\dfrac{8 \cdot \text{dung lượng}}{W \cdot H}$ | Số bit trung bình mỗi điểm ảnh |
| MSE | $\frac{1}{N}\sum (f - f')^2$ | Sai số bình phương trung bình |
| PSNR | $10 \log_{10}\dfrac{255^2}{\text{MSE}}$ dB | > 40 dB gần như không thấy khác; < 25 dB kém |
| SSIM | độ sáng × tương phản × cấu trúc | 0…1, sát cảm nhận mắt người |
| Chỉ số khối | $\dfrac{\overline{\lvert\Delta\rvert}_{\text{ranh giới khối}}}{\overline{\lvert\Delta\rvert}_{\text{trong khối}}}$ | ≈ 1 khi không có nhiễu khối |

</details>

<details>
<summary><b>4. So sánh biên</b></summary>

Ngưỡng Canny tính bằng Otsu trên **ảnh gốc** và dùng chung cho mọi mức nén. Mỗi bản đồ biên được giãn nở 1 px để chấp nhận lệch nhỏ:

$$
\text{Recall} = \frac{|E_0 \cap \mathrm{dilate}(E_1)|}{|E_0|}, \qquad
\text{Precision} = \frac{|E_1 \cap \mathrm{dilate}(E_0)|}{|E_1|}
$$

`1 − Recall` là biên bị mất, `1 − Precision` là biên giả do nén.

<p align="center"><img src="docs/ban_do_bien.png" alt="Bản đồ biên" width="460"><br>
<sub>Quality 10 · trắng = biên còn giữ · cam = biên bị mất · xanh = biên giả</sub></p>
</details>

Giải thích chi tiết từng hàm và luồng xử lý có trong [`GiaiThich_ThuatToan.docx`](GiaiThich_ThuatToan.docx).

## 📈 Kết quả

Ảnh `chelsea_meo.png` (451×300, màu, gốc 396,4 KB):

| Quality | Dung lượng (KB) | CR | PSNR (dB) | SSIM | AC = 0 | Biên giữ lại | Chỉ số khối |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 100 | 143,2 | 2,8 | 55,14 | 0,999 | 42,9 % | 99,6 % | 0,99 |
| 90 | 42,0 | 9,4 | 40,15 | 0,977 | 71,9 % | 96,1 % | 1,07 |
| **75** | **24,0** | **16,5** | **36,57** | **0,952** | 82,7 % | 93,4 % | 1,26 |
| 50 | 15,9 | 25,0 | 34,32 | 0,922 | 88,8 % | 92,5 % | 1,50 |
| 25 | 10,6 | 37,2 | 32,07 | 0,876 | 93,5 % | 88,2 % | 1,91 |
| 10 | 6,8 | 58,6 | 28,66 | 0,766 | 97,5 % | 76,7 % | 3,19 |
| 5 | 5,3 | 75,4 | 25,33 | 0,632 | 99,1 % | 60,6 % | 6,26 |
| 3 | 4,8 | 83,1 | 21,95 | 0,528 | 99,7 % | 56,0 % | 12,63 |

<p align="center"><img src="ketqua/chelsea_meo/bieu_do_quality.png" alt="Biểu đồ khảo sát" width="760"></p>

**Nhận xét chính**

- Từ quality 100 xuống 75, dung lượng giảm **≈ 6 lần** mà PSNR vẫn > 36 dB, SSIM > 0,95 — mắt thường khó phân biệt.
- File nhỏ đi vì tỷ lệ hệ số AC bằng 0 tăng từ 43 % lên hơn 99 %.
- Dưới quality ≈ 20, chất lượng giảm nhanh: nhiễu khối tăng vọt, biên gốc mất và xuất hiện biên giả.
- Biên và kết cấu nhỏ bị suy giảm trước tiên; MSE vùng sát biên lớn gấp 2–3,5 lần vùng phẳng (nhiễu vòng).
- Lọc làm mượt sau giải nén giảm rõ nhiễu khối (ví dụ 3,19 → 1,39 với lọc Gauss ở quality 10).

## ✅ Kiểm thử

```bash
python kiem_thu.py
```

Chạy 56 ca kiểm thử và xuất [`KiemThu_4_MucDo.xlsx`](KiemThu_4_MucDo.xlsx):

| Mức | Số ca | Nội dung | Kết quả |
|---|:-:|---|:-:|
| Đơn vị | 24 | Từng hàm trong `jpeg_core.py` | ✅ 24/24 |
| Tích hợp | 9 | Bảng Q ↔ libjpeg, mô phỏng ↔ libjpeg, lớp `Reference` | ✅ 9/9 |
| Hệ thống | 13 | `khao_sat.py` (CLI) và `app.py` (Streamlit AppTest), hiệu năng | ✅ 13/13 |
| Chấp nhận | 10 | Yêu cầu đề tài trên 4 ảnh mẫu | ✅ 10/10 |

## 📚 Tài liệu

- 📄 [`GiaiThich_ThuatToan.docx`](GiaiThich_ThuatToan.docx) — báo cáo giải thích cấu trúc, thuật toán và cách hoạt động
- 📊 [`KiemThu_4_MucDo.xlsx`](KiemThu_4_MucDo.xlsx) — báo cáo kiểm thử 4 mức

## 📝 Ghi chú thiết lập

- Nén bằng Pillow (libjpeg), **4:4:4** (không lấy mẫu con màu), **không tối ưu Huffman** để dung lượng ổn định.
- Ngưỡng Canny tính bằng Otsu trên ảnh gốc và dùng chung cho mọi mức nén; so khớp biên với dung sai 1 điểm ảnh.
- Với cân bằng histogram, MSE / PSNR được tính so với ảnh gốc đã cân bằng cùng cách.
- Nên dùng ảnh gốc PNG / BMP; ảnh JPEG làm đầu vào sẽ thành nén hai lần.
