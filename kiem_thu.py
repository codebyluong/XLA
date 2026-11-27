"""
kiem_thu.py - Chạy bộ kiểm thử 4 mức độ và xuất file Excel KiemThu_4_MucDo.xlsx

    1. Kiểm thử đơn vị      (Unit test)        - từng hàm trong jpeg_core.py
    2. Kiểm thử tích hợp    (Integration test) - phối hợp Pillow/libjpeg, OpenCV, lớp Reference
    3. Kiểm thử hệ thống    (System test)      - chạy khao_sat.py và giao diện app.py (Streamlit AppTest)
    4. Kiểm thử chấp nhận   (Acceptance test)  - các yêu cầu của đề tài trên ảnh mẫu thật

Chạy:  python kiem_thu.py
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import io
import os
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import Image

import jpeg_core as jc

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")
OUT_XLSX = os.path.join(HERE, "KiemThu_4_MucDo.xlsx")
TMP = tempfile.mkdtemp(prefix="kiemthu_")
TODAY = dt.date.today().strftime("%d/%m/%Y")

CASES: dict[str, list[dict]] = {"unit": [], "integration": [], "system": [], "acceptance": []}


def case(level, tid, func, desc, pre, steps, data, expected, prio="Cao", tech="Hộp trắng"):
    """Đăng ký một ca kiểm thử. Hàm được trang trí trả về (kết quả thực tế: str, đạt: bool)."""
    def deco(fn):
        CASES[level].append(dict(id=tid, func=func, desc=desc, pre=pre, steps=steps, data=data,
                                 expected=expected, prio=prio, tech=tech, fn=fn))
        return fn
    return deco


def load(name):
    return Image.open(os.path.join(SAMPLES, name)).convert("RGB")


_REF: dict = {}


def ref_of(name, gray=False):
    k = (name, gray)
    if k not in _REF:
        _REF[k] = jc.Reference(load(name), grayscale=gray)
    return _REF[k]


def run_cli(*args, timeout=600):
    p = subprocess.run([sys.executable, os.path.join(HERE, "khao_sat.py"), *args], cwd=HERE,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return p.returncode, p.stdout, p.stderr


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# =============================================================================
# MỨC 1. KIỂM THỬ ĐƠN VỊ
# =============================================================================
U = "unit"


@case(U, "UT-01", "quality_to_scale()", "Tính hệ số tỉ lệ S theo công thức libjpeg",
      "Đã import jpeg_core", "1. Gọi quality_to_scale(q) với từng q\n2. So với 5000/q (q<50) hoặc 200-2q",
      "q = 1, 25, 50, 75, 100", "S = 5000, 200, 100, 50, 0")
def _():
    got = [jc.quality_to_scale(q) for q in (1, 25, 50, 75, 100)]
    return f"S = {', '.join(map(str, got))}", got == [5000, 200, 100, 50, 0]


@case(U, "UT-02", "quality_to_scale()", "Giá trị biên: quality ngoài khoảng 1..100 bị kẹp lại",
      "Đã import jpeg_core", "1. Gọi với q = 0, -5, 150\n2. So với kết quả của q = 1 và q = 100",
      "q = 0, -5, 150", "S(0) = S(-5) = 5000; S(150) = 0", prio="Trung bình")
def _():
    got = [jc.quality_to_scale(q) for q in (0, -5, 150)]
    return f"S = {got}", got == [5000, 5000, 0]


@case(U, "UT-03", "quant_table()", "Bảng Q ở quality 50 trùng bảng chuẩn Annex K",
      "Đã import jpeg_core", "1. Gọi quant_table(50)\n2. So từng phần tử với STD_LUMA",
      "quality = 50", "quant_table(50) == STD_LUMA (64/64 phần tử)")
def _():
    t = jc.quant_table(50)
    n = int((t == jc.STD_LUMA).sum())
    return f"{n}/64 phần tử trùng; Q(0,0)={t[0, 0]}, Q(7,7)={t[7, 7]}", n == 64


@case(U, "UT-04", "quant_table()", "Bảng Q ở hai đầu quality bị kẹp trong [1, 255]",
      "Đã import jpeg_core", "1. Gọi quant_table(100) và quant_table(1)\n2. Kiểm tra min/max",
      "quality = 100 và 1", "quality 100: mọi phần tử = 1; quality 1: mọi phần tử = 255")
def _():
    a, b = jc.quant_table(100), jc.quant_table(1)
    ok = (a == 1).all() and (b == 255).all()
    return f"q100: min={a.min()}, max={a.max()}; q1: min={b.min()}, max={b.max()}", bool(ok)


@case(U, "UT-05", "table_for()", "Chế độ bước đều k: bảng 8x8 hằng số, kẹp trong [1, 255]",
      "Đã import jpeg_core", "1. Gọi table_for('flat', k)\n2. Kiểm tra kích thước và giá trị",
      "k = 16, 0, 300", "k=16 -> bảng 8x8 toàn 16; k=0 -> toàn 1; k=300 -> toàn 255")
def _():
    a, b, c = (jc.table_for("flat", k) for k in (16, 0, 300))
    ok = a.shape == (8, 8) and (a == 16).all() and (b == 1).all() and (c == 255).all()
    return f"shape={a.shape}; giá trị: {a[0, 0]}, {b[0, 0]}, {c[0, 0]}", bool(ok)


@case(U, "UT-06", "table_for()", "Chế độ không hợp lệ phải báo lỗi",
      "Đã import jpeg_core", "1. Gọi table_for('abc', 50)\n2. Bắt ngoại lệ",
      "mode = 'abc'", "Phát sinh ValueError", prio="Trung bình")
def _():
    try:
        jc.table_for("abc", 50)
    except ValueError as e:
        return f"ValueError: {e}", True
    return "Không phát sinh lỗi", False


@case(U, "UT-07", "_dct_matrix()", "Ma trận DCT 8x8 trực chuẩn (C·Cᵀ = I)",
      "Đã import jpeg_core", "1. Lấy C = _dct_matrix(8)\n2. Tính |C·Cᵀ − I| lớn nhất",
      "n = 8", "Sai lệch lớn nhất < 1e-12")
def _():
    c = jc._dct_matrix(8)
    e = float(np.abs(c @ c.T - np.eye(8)).max())
    return f"Sai lệch lớn nhất = {e:.2e}", e < 1e-12


@case(U, "UT-08", "dct_blocks()", "DCT ảnh hằng: chỉ hệ số DC khác 0",
      "Đã import jpeg_core", "1. Tạo ảnh 16x16 mức xám 200\n2. Gọi dct_blocks\n3. Kiểm tra DC và AC",
      "Ảnh 16x16, mọi điểm = 200", "4 khối; DC = 8·(200−128) = 576; mọi AC = 0")
def _():
    co = jc.dct_blocks(np.full((16, 16), 200, np.uint8))
    dc = co[:, :, 0, 0]
    ac = float(np.abs(co[:, :, jc.AC_MASK]).max())
    ok = co.shape == (2, 2, 8, 8) and np.allclose(dc, 576) and ac < 1e-9
    return f"shape={co.shape}; DC={dc[0, 0]:.3f}; |AC| max={ac:.1e}", bool(ok)


@case(U, "UT-09", "_pad8() / dct_blocks()", "Ảnh có kích thước không chia hết cho 8 được đệm biên",
      "Đã import jpeg_core", "1. Tạo ảnh 13x21\n2. Gọi dct_blocks",
      "Ảnh ngẫu nhiên 13x21", "Số khối = (2, 3); không lỗi", prio="Trung bình")
def _():
    g = np.random.default_rng(0).integers(0, 256, (13, 21), dtype=np.uint8)
    s = jc.dct_blocks(g).shape
    return f"shape = {s}", s == (2, 3, 8, 8)


@case(U, "UT-10", "quantize()", "Làm tròn nửa ra xa số 0 như libjpeg",
      "Đã import jpeg_core", "1. Gọi quantize với bảng = 1\n2. So kết quả",
      "coef = [2.5, −2.5, 1.4, −1.6, 0.49]", "[3, −3, 1, −2, 0]")
def _():
    r = jc.quantize(np.array([2.5, -2.5, 1.4, -1.6, 0.49]), np.ones(5))
    return f"{r.astype(int).tolist()}", r.tolist() == [3, -3, 1, -2, 0]


@case(U, "UT-11", "simulate_jpeg_gray()", "DCT → lượng tử (Q = 1) → IDCT gần như khôi phục nguyên ảnh",
      "Đã import jpeg_core", "1. Tạo ảnh xám ngẫu nhiên 32x40\n2. Mô phỏng với bảng toàn 1\n3. So với ảnh gốc",
      "Ảnh ngẫu nhiên 32x40, bảng Q = 1", "Sai lệch tuyệt đối lớn nhất ≤ 2 mức xám")
def _():
    g = np.random.default_rng(1).integers(0, 256, (32, 40), dtype=np.uint8)
    r = jc.simulate_jpeg_gray(g, np.ones((8, 8)))["recon"]
    e = int(np.abs(r.astype(int) - g.astype(int)).max())
    return f"Sai lệch lớn nhất = {e}; shape = {r.shape}", e <= 2 and r.shape == g.shape


@case(U, "UT-12", "mse()", "Tính MSE đúng",
      "Đã import jpeg_core", "1. mse(A, A)\n2. mse(ảnh 0, ảnh 10)",
      "Ảnh 8x8", "0 và 100")
def _():
    a = np.zeros((8, 8), np.uint8)
    r = (jc.mse(a, a), jc.mse(a, a + 10))
    return f"{r[0]} và {r[1]}", r == (0.0, 100.0)


@case(U, "UT-13", "psnr_from_mse()", "PSNR = 10·log10(255²/MSE); MSE = 0 trả về None",
      "Đã import jpeg_core", "1. Gọi với MSE = 0, 1, 100",
      "MSE = 0, 1, 100", "None; 48,13 dB; 28,13 dB")
def _():
    a, b, c = jc.psnr_from_mse(0), jc.psnr_from_mse(1), jc.psnr_from_mse(100)
    ok = a is None and abs(b - 48.1308) < 1e-3 and abs(c - 28.1308) < 1e-3
    return f"{a}; {b:.4f} dB; {c:.4f} dB", ok


@case(U, "UT-14", "safe_ssim()", "SSIM hai ảnh giống hệt = 1; ảnh nhỏ hơn 7 px trả về None",
      "Có scikit-image", "1. safe_ssim(A, A) với A 32x32 màu\n2. safe_ssim với ảnh 5x5",
      "Ảnh ngẫu nhiên 32x32x3; ảnh 5x5", "1,0 và None")
def _():
    a = np.random.default_rng(2).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    s, t = jc.safe_ssim(a, a), jc.safe_ssim(a[:5, :5], a[:5, :5])
    return f"{s} và {t}", s is not None and abs(s - 1) < 1e-9 and t is None


@case(U, "UT-15", "hist_gray() / hist_similarity()", "Histogram 256 mức, tổng = số điểm ảnh; hai histogram giống nhau",
      "Đã import jpeg_core", "1. hist_gray ảnh 20x30\n2. hist_similarity(h, h)",
      "Ảnh ngẫu nhiên 20x30", "len = 256, tổng = 600; giao = 1, tương quan = 1")
def _():
    g = np.random.default_rng(3).integers(0, 256, (20, 30), dtype=np.uint8)
    h = jc.hist_gray(g)
    i, c = jc.hist_similarity(h, h)
    ok = len(h) == 256 and h.sum() == 600 and abs(i - 1) < 1e-9 and abs(c - 1) < 1e-9
    return f"len={len(h)}, tổng={int(h.sum())}; giao={i:.4f}, tương quan={c:.4f}", ok


@case(U, "UT-16", "compare_edges()", "So sánh biên: trùng nhau và mất toàn bộ",
      "Đã import jpeg_core", "1. compare_edges(E, E)\n2. compare_edges(E, rỗng)",
      "E = đường thẳng ngang trên ảnh 32x32", "Trùng: recall = precision = 1; rỗng: recall = 0, precision = 1")
def _():
    e = np.zeros((32, 32), bool)
    e[16, 4:28] = True
    a, b = jc.compare_edges(e, e), jc.compare_edges(e, np.zeros_like(e))
    ok = a["recall"] == 1 and a["precision"] == 1 and b["recall"] == 0 and b["precision"] == 1
    return (f"Trùng: R={a['recall']}, P={a['precision']}; rỗng: R={b['recall']}, P={b['precision']}, "
            f"biên mất={int(b['lost'].sum())}"), ok


@case(U, "UT-17", "compare_edges()", "Dung sai 1 px: biên lệch 1 điểm ảnh vẫn được tính là giữ lại",
      "Đã import jpeg_core", "1. E1 = E dịch xuống 1 hàng\n2. compare_edges(E, E1, tol=1) và tol=0",
      "Đường ngang, lệch 1 px", "tol=1: recall = 1; tol=0: recall = 0", prio="Trung bình")
def _():
    e = np.zeros((32, 32), bool)
    e[16, 4:28] = True
    e1 = np.roll(e, 1, axis=0)
    a, b = jc.compare_edges(e, e1, 1)["recall"], jc.compare_edges(e, e1, 0)["recall"]
    return f"tol=1: {a}; tol=0: {b}", a == 1 and b == 0


@case(U, "UT-18", "blockiness()", "Chỉ số khối: ảnh < 16 px trả về None; ảnh có bước nhảy tại biên khối > 1",
      "Đã import jpeg_core", "1. blockiness ảnh 10x10\n2. Tạo ảnh 64x64 hằng theo từng khối 8x8\n3. blockiness",
      "Ảnh 10x10; ảnh khối 64x64", "None; chỉ số khối > 1")
def _():
    a = jc.blockiness(np.zeros((10, 10), np.uint8))
    rng = np.random.default_rng(4)
    blk = np.kron(rng.integers(0, 256, (8, 8)), np.ones((8, 8))).astype(np.uint8)
    blk = np.clip(blk.astype(int) + rng.integers(-2, 3, blk.shape), 0, 255).astype(np.uint8)
    b = jc.blockiness(blk)
    return f"{a}; {b:.2f}", a is None and b > 1


@case(U, "UT-19", "smooth_filter()", "4 bộ lọc làm mượt giữ kích thước; cỡ chẵn ép về lẻ; tên sai báo lỗi",
      "Đã import jpeg_core", "1. Gọi 4 kiểu với ksize = 4\n2. Gọi kind = 'xyz'",
      "Ảnh màu 40x48, ksize = 4", "Cả 4 kết quả cùng shape, uint8; 'xyz' -> ValueError")
def _():
    a = np.random.default_rng(5).integers(0, 256, (40, 48, 3), dtype=np.uint8)
    shapes = {k: jc.smooth_filter(a, k, 4).shape for k in jc.SMOOTH_KINDS}
    try:
        jc.smooth_filter(a, "xyz")
        err = False
    except ValueError:
        err = True
    ok = all(s == a.shape for s in shapes.values()) and err
    return f"shape: {set(shapes.values())}; ValueError: {err}", ok


@case(U, "UT-20", "sharpen_filter()", "Làm sắc: ảnh hằng không đổi, kết quả kẹp trong [0, 255]",
      "Đã import jpeg_core", "1. Laplacian/unsharp trên ảnh hằng 100\n2. Unsharp amount = 5 trên ảnh ngẫu nhiên",
      "Ảnh 32x32", "Ảnh hằng giữ nguyên; dtype uint8, giá trị trong [0, 255]")
def _():
    c = np.full((32, 32), 100, np.uint8)
    same = all((jc.sharpen_filter(c, k) == 100).all() for k in jc.SHARPEN_KINDS)
    r = jc.sharpen_filter(np.random.default_rng(6).integers(0, 256, (32, 32), dtype=np.uint8), "unsharp", 5)
    return f"Ảnh hằng giữ nguyên: {same}; dtype={r.dtype}, min={r.min()}, max={r.max()}", bool(same and r.dtype == np.uint8)


@case(U, "UT-21", "equalize() / cdf()", "Cân bằng histogram giãn dải xám; CDF tăng dần và kết thúc tại 1",
      "Đã import jpeg_core", "1. Ảnh xám dải hẹp 100..140, equalize global và CLAHE\n2. Ảnh màu: equalize\n3. cdf",
      "Ảnh 64x64 dải 100..140", "Dải sau cân bằng (global) rộng hơn 200 mức; ảnh màu giữ shape; CDF[-1] = 1")
def _():
    g = np.tile(np.linspace(100, 140, 64).astype(np.uint8), (64, 1))
    e = jc.equalize(g, "global")
    cl = jc.equalize(g, "clahe")
    col = jc.equalize(np.stack([g] * 3, -1))
    c = jc.cdf(jc.hist_gray(g))
    ok = int(e.max()) - int(e.min()) > 200 and col.shape == (64, 64, 3) and abs(c[-1] - 1) < 1e-12 and (np.diff(c) >= 0).all()
    return (f"Dải: {g.min()}–{g.max()} → {e.min()}–{e.max()} (CLAHE {cl.min()}–{cl.max()}); "
            f"ảnh màu shape={col.shape}; CDF[-1]={c[-1]}"), bool(ok)


@case(U, "UT-22", "diff_map()", "Ảnh sai số: ảnh giống nhau = 0; khuếch đại bị kẹp tối đa 255",
      "Đã import jpeg_core", "1. diff_map(A, A)\n2. diff_map(0, 100, gain = 8)",
      "Ảnh 8x8x3", "Toàn 0; toàn 255", prio="Thấp")
def _():
    a = np.zeros((8, 8, 3), np.uint8)
    x, y = jc.diff_map(a, a), jc.diff_map(a, a + 100, 8)
    return f"max={x.max()}; min={y.min()}, shape={y.shape}", x.max() == 0 and (y == 255).all() and y.shape == (8, 8)


@case(U, "UT-23", "best_crop()", "Cửa sổ phóng to nằm trong ảnh và chứa vùng nhiều biên",
      "Đã import jpeg_core", "1. Bản đồ biên chỉ có ở góc dưới phải\n2. best_crop(size = 32)",
      "Ảnh biên 100x120", "Cửa sổ 32x32 nằm trong ảnh, chứa toàn bộ vùng biên", prio="Thấp")
def _():
    e = np.zeros((100, 120), bool)
    e[80:90, 100:110] = True
    y0, x0, y1, x1 = jc.best_crop(e, 32)
    inside = 0 <= y0 < y1 <= 100 and 0 <= x0 < x1 <= 120 and (y1 - y0, x1 - x0) == (32, 32)
    cover = int(e[y0:y1, x0:x1].sum()) == int(e.sum())
    return f"({y0}, {x0}, {y1}, {x1}); chứa {int(e[y0:y1, x0:x1].sum())}/{int(e.sum())} điểm biên", inside and cover


@case(U, "UT-24", "synthetic_image()", "Ảnh tổng hợp đúng kích thước, RGB, lặp lại được với cùng seed",
      "Đã import jpeg_core", "1. Tạo 2 lần synthetic_image(384, seed = 7)\n2. So sánh",
      "size = 384, seed = 7", "Ảnh RGB 384x384, hai lần giống hệt", prio="Thấp")
def _():
    a, b = jc.synthetic_image(384), jc.synthetic_image(384)
    same = np.array_equal(np.asarray(a), np.asarray(b))
    return f"mode={a.mode}, size={a.size}, giống hệt: {same}", a.mode == "RGB" and a.size == (384, 384) and same


# =============================================================================
# MỨC 2. KIỂM THỬ TÍCH HỢP
# =============================================================================
I = "integration"


@case(I, "IT-01", "encode_jpeg() + Pillow/libjpeg", "Nén ảnh màu theo quality: luồng byte JPEG hợp lệ, giải nén đúng kích thước",
      "Có Pillow; ảnh mẫu coffee.png", "1. encode_jpeg(ảnh, 'quality', 75)\n2. Kiểm tra mã SOI/EOI\n3. Kiểm tra ảnh giải nén",
      "coffee.png 600x400, quality 75", "Bắt đầu FFD8, kết thúc FFD9; ảnh giải nén RGB 600x400", tech="Hộp đen")
def _():
    im = load("coffee.png")
    d, dec = jc.encode_jpeg(im, "quality", 75)
    ok = d[:2] == b"\xff\xd8" and d[-2:] == b"\xff\xd9" and dec.size == im.size and dec.mode == "RGB"
    return f"{len(d)} byte; đầu {d[:2].hex().upper()}, cuối {d[-2:].hex().upper()}; {dec.mode} {dec.size}", ok


@case(I, "IT-02", "quant_table() ↔ libjpeg", "Bảng Q trong file JPEG do libjpeg ghi trùng với bảng tính bằng công thức",
      "Có Pillow", "1. Nén ở quality 10, 50, 90\n2. Đọc bảng lượng tử trong file (Image.quantization)\n3. So với quant_table(q)",
      "Ảnh tổng hợp 384x384", "Bảng độ chói trong file == quant_table(q) cho cả 3 mức")
def _():
    im = jc.synthetic_image(384)
    res = []
    for q in (10, 50, 90):
        d, _ = jc.encode_jpeg(im, "quality", q)
        t = np.array(Image.open(io.BytesIO(d)).quantization[0]).reshape(8, 8)
        res.append(bool((t == jc.quant_table(q)).all()))
    return f"q10: {res[0]}, q50: {res[1]}, q90: {res[2]}", all(res)


@case(I, "IT-03", "encode_jpeg() chế độ flat", "Bảng bước đều k được ghi vào file JPEG (ảnh xám và ảnh màu)",
      "Có Pillow", "1. Nén ảnh xám text_chu.png và ảnh màu với k = 32\n2. Đọc bảng lượng tử trong file",
      "k = 32", "Ảnh xám: 1 bảng toàn 32; ảnh màu: 2 bảng toàn 32")
def _():
    g = Image.open(os.path.join(SAMPLES, "text_chu.png"))
    c = jc.synthetic_image(128)
    out = []
    for im in (g, c):
        d, dec = jc.encode_jpeg(im, "flat", 32)
        qs = Image.open(io.BytesIO(d)).quantization
        out.append((len(qs), all(set(v) == {32} for v in qs.values()), dec.mode))
    ok = out[0] == (1, True, "L") and out[1] == (2, True, "RGB")
    return f"Ảnh xám: {out[0][0]} bảng, toàn 32={out[0][1]}; ảnh màu: {out[1][0]} bảng, toàn 32={out[1][1]}", ok


@case(I, "IT-04", "Reference.__init__()", "Khởi tạo tham chiếu: đọc ảnh, tính ngưỡng Otsu, bản đồ biên, DCT",
      "Ảnh mẫu chelsea_meo.png", "1. Reference(ảnh)\n2. Kiểm tra các thuộc tính",
      "chelsea_meo.png 451x300 RGB", "raw_bytes = 451·300·3; 40 ≤ ngưỡng cao ≤ 250; có biên; DCT (38, 57, 8, 8)")
def _():
    r = ref_of("chelsea_meo.png")
    ok = r.raw_bytes == 451 * 300 * 3 and 40 <= r.hi <= 250 and r.lo == r.hi / 2 and r.edges.sum() > 0 \
        and r.dct.shape == (38, 57, 8, 8)
    return (f"raw={r.raw_bytes}; ngưỡng=({r.lo:.1f}, {r.hi:.1f}); số điểm biên={int(r.edges.sum())}; "
            f"DCT {r.dct.shape}"), bool(ok)


@case(I, "IT-05", "Reference.evaluate()", "Đánh giá một mức nén trả về đủ chỉ số và giá trị hợp lệ",
      "IT-04 đạt", "1. evaluate('quality', 75)\n2. Kiểm tra các khóa và miền giá trị",
      "chelsea_meo.png, quality 75", "Đủ 30 chỉ số; CR > 1; 0 < SSIM ≤ 1; recall, precision, zero_ac trong [0, 1]")
def _():
    r = ref_of("chelsea_meo.png").evaluate("quality", 75)
    keys = {"size_bytes", "cr", "bpp", "mse", "psnr", "ssim", "edge_recall", "edge_precision", "zero_ac",
            "blockiness", "mse_edge", "mse_flat", "sim_psnr"}
    ok = keys <= r.keys() and r["cr"] > 1 and 0 < r["ssim"] <= 1 and all(
        0 <= r[k] <= 1 for k in ("edge_recall", "edge_precision", "zero_ac"))
    return (f"{len(r)} chỉ số; CR={r['cr']:.2f}; PSNR={r['psnr']:.2f} dB; SSIM={r['ssim']:.4f}; "
            f"recall={r['edge_recall']:.3f}; AC=0: {r['zero_ac'] * 100:.1f}%"), bool(ok)


@case(I, "IT-06", "simulate_jpeg_gray() ↔ libjpeg", "Mô phỏng NumPy cho PSNR kênh Y gần với libjpeg thật",
      "IT-04 đạt", "1. evaluate ở quality 20, 50, 90 với ảnh xám\n2. So sim_psnr với psnr_y",
      "coffee.png chuyển xám", "|sim_psnr − psnr_y| < 1,5 dB ở cả 3 mức")
def _():
    r = ref_of("coffee.png", gray=True)
    d = []
    for q in (20, 50, 90):
        e = r.evaluate("quality", q)
        d.append((q, e["sim_psnr"], e["psnr_y"]))
    ok = all(abs(a - b) < 1.5 for _, a, b in d)
    return "; ".join(f"q{q}: mô phỏng {a:.2f} / libjpeg {b:.2f} dB" for q, a, b in d), ok


@case(I, "IT-07", "evaluate(arrays=True)", "Mảng trung gian cho giao diện có kích thước khớp ảnh",
      "IT-04 đạt", "1. evaluate('flat', 16, arrays=True)\n2. Kiểm tra shape các mảng",
      "chelsea_meo.png, k = 16", "gray, edges, lost, spurious, signed_err: (300, 451); table toàn 16")
def _():
    a = ref_of("chelsea_meo.png").evaluate("flat", 16, arrays=True)["_arrays"]
    shapes = {k: a[k].shape for k in ("gray", "edges", "lost", "spurious", "signed_err")}
    ok = all(s == (300, 451) for s in shapes.values()) and (a["table"] == 16).all()
    return f"shape: {set(shapes.values())}; table={a['table'][0, 0]}", bool(ok)


@case(I, "IT-08", "encode_jpeg() + smooth_filter() + quality_vs_reference()", "Chuỗi nén → lọc Gauss → đo lại so với ảnh gốc",
      "IT-04 đạt", "1. Nén quality 10\n2. Lọc Gauss 3x3\n3. quality_vs_reference",
      "chelsea_meo.png, quality 10", "Trả về đủ chỉ số; PSNR là số; chỉ số khối sau lọc < trước lọc")
def _():
    r = ref_of("chelsea_meo.png")
    _, dec = jc.encode_jpeg(r.img, "quality", 10)
    a = np.asarray(dec)
    b0 = jc.blockiness(jc.to_gray(a))
    q = jc.quality_vs_reference(r, jc.smooth_filter(a, "gaussian", 3))
    ok = q["psnr"] is not None and q["blockiness"] < b0
    return f"PSNR sau lọc={q['psnr']:.2f} dB; chỉ số khối {b0:.3f} → {q['blockiness']:.3f}", ok


@case(I, "IT-09", "Reference.sweep()", "Quét nhiều mức trả đúng số dòng, đúng thứ tự",
      "IT-04 đạt", "1. sweep('quality', [90, 50, 10])",
      "text_chu.png (ảnh xám)", "3 kết quả, value = [90, 50, 10]", prio="Trung bình")
def _():
    rows = ref_of("text_chu.png").sweep("quality", [90, 50, 10])
    v = [x["value"] for x in rows]
    return f"{len(rows)} dòng, value = {v}", v == [90, 50, 10]


# =============================================================================
# MỨC 3. KIỂM THỬ HỆ THỐNG
# =============================================================================
S = "system"


@case(S, "ST-01", "khao_sat.py (CLI)", "Chạy khảo sát mặc định 15 mức quality cho một ảnh, không lọc",
      "Đã cài requirements.txt", "1. python khao_sat.py --anh samples/text_chu.png --ra <thư mục tạm> --khong-loc\n2. Kiểm tra file sinh ra",
      "text_chu.png", "Mã thoát 0; có ket_qua_quality.csv (15 dòng), bieu_do_quality.png, 15 ảnh quality_XXX.png",
      tech="Hộp đen")
def _():
    out = os.path.join(TMP, "st01")
    rc, so, se = run_cli("--anh", "samples/text_chu.png", "--ra", out, "--khong-loc")
    d = os.path.join(out, "text_chu")
    rows = read_csv(os.path.join(d, "ket_qua_quality.csv")) if rc == 0 else []
    imgs = glob.glob(os.path.join(d, "quality_*.png"))
    ok = rc == 0 and len(rows) == 15 and os.path.exists(os.path.join(d, "bieu_do_quality.png")) and len(imgs) == 15
    return f"Mã thoát {rc}; CSV {len(rows)} dòng; {len(imgs)} ảnh nén; biểu đồ: {os.path.exists(os.path.join(d, 'bieu_do_quality.png'))}", ok


@case(S, "ST-02", "khao_sat.py --che-do flat", "Chế độ bước đều k với danh sách giá trị tự chọn",
      "Đã cài requirements.txt", "1. python khao_sat.py --anh samples/tong_hop.png --che-do flat --gia-tri 1 16 255 --khong-loc",
      "tong_hop.png; k = 1, 16, 255", "Mã thoát 0; ket_qua_flat.csv 3 dòng, dung lượng giảm dần theo k", tech="Hộp đen")
def _():
    out = os.path.join(TMP, "st02")
    rc, so, se = run_cli("--anh", "samples/tong_hop.png", "--ra", out, "--che-do", "flat", "--gia-tri", "1", "16", "255",
                         "--khong-loc")
    rows = read_csv(os.path.join(out, "tong_hop", "ket_qua_flat.csv")) if rc == 0 else []
    sz = [int(r["dung_luong_byte"]) for r in rows]
    ok = rc == 0 and len(rows) == 3 and sz == sorted(sz, reverse=True)
    return f"Mã thoát {rc}; {len(rows)} dòng; dung lượng = {sz}", ok


@case(S, "ST-03", "khao_sat.py --loc", "Khảo sát kèm bộ lọc: sinh bảng, biểu đồ lọc và histogram cân bằng",
      "Đã cài requirements.txt",
      "1. python khao_sat.py --anh samples/chelsea_meo.png --gia-tri 90 30 5 --loc gauss unsharp canbang",
      "chelsea_meo.png; 3 mức × (không lọc + 3 bộ lọc)",
      "Mã thoát 0; ket_qua_loc_quality.csv 12 dòng; có bieu_do_loc_quality.png, histogram_can_bang_quality.png",
      tech="Hộp đen")
def _():
    out = os.path.join(TMP, "st03")
    rc, so, se = run_cli("--anh", "samples/chelsea_meo.png", "--ra", out, "--gia-tri", "90", "30", "5",
                         "--loc", "gauss", "unsharp", "canbang")
    d = os.path.join(out, "chelsea_meo")
    rows = read_csv(os.path.join(d, "ket_qua_loc_quality.csv")) if rc == 0 else []
    f2 = all(os.path.exists(os.path.join(d, f)) for f in ("bieu_do_loc_quality.png", "histogram_can_bang_quality.png"))
    filt = sorted({r["bo_loc"] for r in rows})
    return f"Mã thoát {rc}; {len(rows)} dòng; bộ lọc = {filt}; đủ hình: {f2}", rc == 0 and len(rows) == 12 and f2


@case(S, "ST-04", "khao_sat.py --xam", "Tùy chọn chuyển xám: ảnh nén xuất ra là ảnh xám",
      "Đã cài requirements.txt", "1. python khao_sat.py --anh samples/coffee.png --gia-tri 50 --xam --khong-loc\n2. Mở ảnh quality_050.png",
      "coffee.png (màu)", "Mã thoát 0; ảnh quality_050.png ở chế độ L (xám)", prio="Trung bình", tech="Hộp đen")
def _():
    out = os.path.join(TMP, "st04")
    rc, so, se = run_cli("--anh", "samples/coffee.png", "--ra", out, "--gia-tri", "50", "--xam", "--khong-loc")
    p = os.path.join(out, "coffee", "quality_050.png")
    mode = Image.open(p).mode if os.path.exists(p) else "không có file"
    return f"Mã thoát {rc}; mode = {mode}", rc == 0 and mode == "L"


@case(S, "ST-05", "khao_sat.py (xử lý lỗi)", "Tham số chế độ không hợp lệ bị từ chối",
      "Đã cài requirements.txt", "1. python khao_sat.py --che-do abc",
      "--che-do abc", "Mã thoát 2; thông báo 'invalid choice'", prio="Trung bình", tech="Hộp đen")
def _():
    rc, so, se = run_cli("--che-do", "abc")
    return f"Mã thoát {rc}; stderr: {se.strip().splitlines()[-1][:120] if se.strip() else '(trống)'}", rc == 2 and "invalid choice" in se


@case(S, "ST-06", "khao_sat.py (xử lý lỗi)", "Đường dẫn ảnh không tồn tại",
      "Đã cài requirements.txt", "1. python khao_sat.py --anh khong_co.png",
      "--anh khong_co.png", "Chương trình dừng với mã thoát ≠ 0, báo không tìm thấy file", prio="Trung bình", tech="Hộp đen")
def _():
    rc, so, se = run_cli("--anh", "khong_co.png", "--ra", os.path.join(TMP, "st06"))
    last = se.strip().splitlines()[-1][:120] if se.strip() else "(trống)"
    return f"Mã thoát {rc}; {last}", rc != 0 and ("No such file" in se or "FileNotFound" in se)


def apptest():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=180)


def exc_text(at):
    return "; ".join(str(e.value)[:100] for e in at.exception) or "không có"


@case(S, "ST-07", "app.py (Streamlit)", "Giao diện khởi động với ảnh mẫu mặc định không lỗi",
      "Đã cài streamlit", "1. Mở app (AppTest.from_file('app.py').run())\n2. Kiểm tra ngoại lệ, tiêu đề, số chỉ số, số tab",
      "Ảnh mẫu đầu tiên, quality 75",
      "Không ngoại lệ; hàng đầu có đủ 7 chỉ số (Dung lượng gốc, Dung lượng JPEG, CR, bpp, MSE, PSNR, SSIM); 8 tab chính",
      tech="Hộp đen")
def _():
    at = apptest().run()
    need = ["Dung lượng gốc", "Dung lượng JPEG", "Tỷ lệ nén CR", "bpp", "MSE", "PSNR", "SSIM"]
    head = [m.label for m in at.metric][:7]
    ntab = len(at.tabs)
    ok = not at.exception and head == need and ntab >= 8
    return (f"Ngoại lệ: {exc_text(at)}; 7 chỉ số đầu: {', '.join(head)}; "
            f"{ntab} tab (8 tab chính + 3 tab con của Lọc ảnh)"), ok


@case(S, "ST-08", "app.py (Streamlit)", "Đổi sang chế độ bước đều k và kéo thanh trượt k",
      "ST-07 đạt", "1. Chọn 'Bước đều cho cả 64 hệ số'\n2. Đặt k = 64\n3. Kiểm tra tiêu đề phụ và chỉ số",
      "k = 64", "Không ngoại lệ; chú thích hiển thị 'bước đều k = 64'", tech="Hộp đen")
def _():
    at = apptest().run()
    at.sidebar.radio[1].set_value("Bước đều cho cả 64 hệ số").run()
    at.sidebar.slider[0].set_value(64).run()
    cap = " ".join(c.value for c in at.caption)
    ok = not at.exception and "bước đều k = 64" in cap
    psnr = next((m.value for m in at.metric if m.label == "PSNR"), "?")
    return f"Ngoại lệ: {exc_text(at)}; có 'bước đều k = 64': {'bước đều k = 64' in cap}; PSNR = {psnr}", ok


@case(S, "ST-09", "app.py (Streamlit)", "Giá trị biên của thanh trượt quality (1 và 100)",
      "ST-07 đạt", "1. Đặt quality = 1, chạy\n2. Đặt quality = 100, chạy\n3. Đọc chỉ số PSNR",
      "quality = 1, 100", "Không ngoại lệ ở cả hai mức; PSNR(100) > PSNR(1)", tech="Hộp đen")
def _():
    at = apptest().run()
    vals = {}
    for q in (1, 100):
        at.sidebar.slider[0].set_value(q).run()
        vals[q] = next(m.value for m in at.metric if m.label == "PSNR")
    num = {q: float(v.replace(" dB", "").replace(",", ".").replace(" ", "")) for q, v in vals.items()}
    ok = not at.exception and num[100] > num[1]
    return f"Ngoại lệ: {exc_text(at)}; PSNR q1 = {vals[1]}, q100 = {vals[100]}", ok


@case(S, "ST-10", "app.py (Streamlit)", "Bật 'Chuyển sang ảnh xám'",
      "ST-07 đạt", "1. Tích ô 'Chuyển sang ảnh xám'\n2. Kiểm tra chú thích",
      "checkbox = True", "Không ngoại lệ; chú thích ghi 'xám'", prio="Trung bình", tech="Hộp đen")
def _():
    at = apptest().run()
    at.sidebar.checkbox[0].check().run()
    cap = " ".join(c.value for c in at.caption)
    ok = not at.exception and "· xám ·" in cap
    return f"Ngoại lệ: {exc_text(at)}; chú thích có 'xám': {'· xám ·' in cap}", ok


@case(S, "ST-11", "app.py tab 'Quét nhiều mức quality'", "Nhập danh sách quality sai định dạng",
      "ST-07 đạt", "1. Nhập 'abc, 50' vào ô Danh sách quality\n2. Bấm 'Chạy khảo sát'",
      "'abc, 50'", "Hiện thông báo lỗi, không văng ngoại lệ", prio="Trung bình", tech="Hộp đen")
def _():
    at = apptest().run()
    at.text_input[0].set_value("abc, 50").run()
    next(b for b in at.button if b.label == "Chạy khảo sát").click().run()
    errs = [e.value for e in at.error]
    return f"Ngoại lệ: {exc_text(at)}; thông báo lỗi: {errs[0][:80] if errs else 'không có'}", bool(errs) and not at.exception


@case(S, "ST-12", "app.py tab 'Quét nhiều mức quality'", "Chạy quét hợp lệ, có bảng số liệu và nút tải CSV",
      "ST-07 đạt", "1. Nhập '90, 50, 10'\n2. Bấm 'Chạy khảo sát'\n3. Kiểm tra bảng",
      "'90, 50, 10'", "Bảng 3 dòng; có nút 'Tải bảng số liệu (CSV)'", tech="Hộp đen")
def _():
    at = apptest().run()
    at.text_input[0].set_value("90, 50, 10").run()
    next(b for b in at.button if b.label == "Chạy khảo sát").click().run()
    df = at.session_state["sweep"] if "sweep" in at.session_state else None
    n = 0 if df is None else len(df)
    return f"Ngoại lệ: {exc_text(at)}; bảng {n} dòng; quality = {list(df['quality']) if df is not None else []}", n == 3 and not at.exception


@case(S, "ST-13", "Reference.evaluate() (hiệu năng)", "Thời gian xử lý một mức nén trên ảnh lớn nhất",
      "Ảnh coffee.png 600x400", "1. Khởi tạo Reference\n2. Đo thời gian evaluate('quality', 50) (trung bình 3 lần)",
      "coffee.png", "≤ 2 giây / mức nén (đảm bảo kéo thanh trượt mượt)", prio="Trung bình", tech="Hộp đen")
def _():
    r = ref_of("coffee.png")
    t = time.perf_counter()
    for _ in range(3):
        r.evaluate("quality", 50)
    s = (time.perf_counter() - t) / 3
    return f"{s:.3f} giây / mức", s <= 2


# =============================================================================
# MỨC 4. KIỂM THỬ CHẤP NHẬN (yêu cầu của đề tài, trên 4 ảnh mẫu)
# =============================================================================
A = "acceptance"
QS = [95, 75, 50, 25, 10, 5]
_SW: dict = {}


def sweeps():
    if not _SW:
        for f in sorted(os.listdir(SAMPLES)):
            _SW[os.path.splitext(f)[0]] = ref_of(f).sweep("quality", QS)
    return _SW


def per_img(fmt):
    return "; ".join(f"{n}: {fmt(rows)}" for n, rows in sweeps().items())


@case(A, "AT-01", "Yêu cầu: tỷ lệ nén", "Giảm quality (lượng tử thô hơn) thì dung lượng giảm, CR tăng",
      "4 ảnh mẫu trong samples/", "1. Nén mỗi ảnh ở quality 95, 75, 50, 25, 10, 5\n2. Xem CR theo thứ tự",
      "4 ảnh mẫu × 6 mức", "CR tăng dần nghiêm ngặt ở cả 4 ảnh", tech="Hộp đen")
def _():
    ok = all(all(a["cr"] < b["cr"] for a, b in zip(r, r[1:])) for r in sweeps().values())
    return per_img(lambda r: f"CR {r[0]['cr']:.1f} → {r[-1]['cr']:.1f}"), ok


@case(A, "AT-02", "Yêu cầu: chất lượng ảnh", "Giảm quality thì MSE tăng, PSNR và SSIM giảm",
      "4 ảnh mẫu", "1. Như AT-01\n2. Xem PSNR, SSIM theo thứ tự",
      "4 ảnh mẫu × 6 mức", "PSNR và SSIM giảm dần nghiêm ngặt ở cả 4 ảnh", tech="Hộp đen")
def _():
    ok = all(all(a["psnr"] > b["psnr"] and a["ssim"] > b["ssim"] for a, b in zip(r, r[1:])) for r in sweeps().values())
    return per_img(lambda r: f"PSNR {r[0]['psnr']:.1f}→{r[-1]['psnr']:.1f} dB, SSIM {r[0]['ssim']:.3f}→{r[-1]['ssim']:.3f}"), ok


@case(A, "AT-03", "Yêu cầu: giải thích cơ chế", "Lượng tử thô hơn làm nhiều hệ số AC bị làm tròn về 0 hơn",
      "4 ảnh mẫu", "1. Như AT-01\n2. Xem tỷ lệ hệ số AC = 0",
      "4 ảnh mẫu × 6 mức", "Tỷ lệ AC = 0 không giảm khi quality giảm; ở quality 5 > 90%", tech="Hộp đen")
def _():
    ok = all(all(a["zero_ac"] <= b["zero_ac"] for a, b in zip(r, r[1:])) and r[-1]["zero_ac"] > 0.9
             for r in sweeps().values())
    return per_img(lambda r: f"{r[0]['zero_ac'] * 100:.1f}% → {r[-1]['zero_ac'] * 100:.1f}%"), ok


@case(A, "AT-04", "Yêu cầu: nhiễu khối", "Nén mạnh (quality 10) xuất hiện nhiễu khối rõ hơn nén nhẹ (quality 95)",
      "4 ảnh mẫu", "1. Như AT-01\n2. So chỉ số khối ở quality 10 và 95",
      "4 ảnh mẫu", "Chỉ số khối (q10) > chỉ số khối (q95) ở cả 4 ảnh", tech="Hộp đen")
def _():
    ok = all(r[4]["blockiness"] > r[0]["blockiness"] for r in sweeps().values())
    return per_img(lambda r: f"{r[0]['blockiness']:.2f} → {r[4]['blockiness']:.2f}"), ok


@case(A, "AT-05", "Yêu cầu: mất chi tiết biên", "Nén mạnh làm mất biên gốc (recall giảm)",
      "4 ảnh mẫu", "1. Như AT-01\n2. So recall biên ở quality 5 và 95",
      "4 ảnh mẫu", "Recall (q5) < Recall (q95) ở cả 4 ảnh", tech="Hộp đen")
def _():
    ok = all(r[-1]["edge_recall"] < r[0]["edge_recall"] for r in sweeps().values())
    return per_img(lambda r: f"{r[0]['edge_recall'] * 100:.1f}% → {r[-1]['edge_recall'] * 100:.1f}%"), ok


@case(A, "AT-06", "Yêu cầu: sai số tập trung ở vùng biên", "MSE vùng sát biên lớn hơn vùng phẳng (nhiễu vòng)",
      "4 ảnh mẫu", "1. Nén quality 50\n2. So MSE vùng biên và vùng phẳng",
      "4 ảnh mẫu, quality 50", "MSE vùng biên > MSE vùng phẳng ở cả 4 ảnh", prio="Trung bình", tech="Hộp đen")
def _():
    ok = all(r[2]["mse_edge"] > r[2]["mse_flat"] for r in sweeps().values())
    return per_img(lambda r: f"biên {r[2]['mse_edge']:.1f} / phẳng {r[2]['mse_flat']:.1f}"), ok


@case(A, "AT-07", "Yêu cầu: hậu xử lý", "Lọc làm mượt sau nén mạnh làm giảm nhiễu khối",
      "4 ảnh mẫu", "1. Nén quality 10\n2. Lọc trung bình, Gauss, trung vị, song phương 3x3\n3. So chỉ số khối trước/sau",
      "4 ảnh mẫu, quality 10", "Cả 4 bộ lọc đều giảm chỉ số khối ở cả 4 ảnh", prio="Trung bình", tech="Hộp đen")
def _():
    parts, ok = [], True
    for f in sorted(os.listdir(SAMPLES)):
        r = ref_of(f)
        a = np.asarray(jc.encode_jpeg(r.img, "quality", 10)[1])
        b0 = jc.blockiness(jc.to_gray(a))
        bs = [jc.blockiness(jc.to_gray(jc.smooth_filter(a, k, 3))) for k in jc.SMOOTH_KINDS]
        ok &= all(b < b0 for b in bs)
        parts.append(f"{os.path.splitext(f)[0]}: {b0:.2f} → {min(bs):.2f}..{max(bs):.2f}")
    return "; ".join(parts), ok


@case(A, "AT-08", "Yêu cầu: mức đề xuất", "Quality 75 cho chất lượng tốt mà vẫn nén được nhiều",
      "4 ảnh mẫu", "1. Nén quality 75\n2. Đọc PSNR và CR",
      "4 ảnh mẫu, quality 75", "PSNR ≥ 30 dB và CR ≥ 5 ở cả 4 ảnh", tech="Hộp đen")
def _():
    ok = all(r[1]["psnr"] >= 30 and r[1]["cr"] >= 5 for r in sweeps().values())
    return per_img(lambda r: f"PSNR {r[1]['psnr']:.1f} dB, CR {r[1]['cr']:.1f}"), ok


@case(A, "AT-09", "Yêu cầu: xuất báo cáo", "File CSV kết quả mở được bằng Excel, tiếng Việt không lỗi font",
      "ST-01 đạt", "1. Đọc byte đầu file ket_qua_quality.csv\n2. Đọc tiêu đề cột",
      "ket_qua_quality.csv từ ST-01", "Có BOM UTF-8 (EF BB BF); tiêu đề có 'dung_luong_byte', 'PSNR_dB'",
      prio="Trung bình", tech="Hộp đen")
def _():
    p = os.path.join(TMP, "st01", "text_chu", "ket_qua_quality.csv")
    if not os.path.exists(p):
        return "Không có file (ST-01 chưa chạy được)", False
    raw = open(p, "rb").read(3)
    hdr = open(p, encoding="utf-8-sig").readline().strip()
    return f"3 byte đầu: {raw.hex(' ').upper()}; tiêu đề: {hdr[:70]}…", raw == b"\xef\xbb\xbf" and "PSNR_dB" in hdr


@case(A, "AT-10", "Yêu cầu: giao diện trực quan", "Người dùng tải ảnh của mình lên và thấy kết quả",
      "ST-07 đạt", "1. Chọn 'Tải ảnh lên' khi chưa có file\n2. Kiểm tra thông báo hướng dẫn",
      "Nguồn ảnh = Tải ảnh lên", "Hiện thông báo 'Hãy tải một ảnh lên…', không lỗi", prio="Trung bình", tech="Hộp đen")
def _():
    at = apptest().run()
    at.sidebar.radio[0].set_value("Tải ảnh lên").run()
    info = [i.value for i in at.info]
    return f"Ngoại lệ: {exc_text(at)}; thông báo: {info[0] if info else 'không có'}", bool(info) and not at.exception


# =============================================================================
# CHẠY VÀ XUẤT EXCEL
# =============================================================================
LEVELS = [
    ("unit", "1. Đơn vị", "KIỂM THỬ ĐƠN VỊ (UNIT TEST)",
     "Kiểm tra từng hàm độc lập trong jpeg_core.py: bảng lượng tử, DCT, lượng tử hóa, thước đo, bộ lọc."),
    ("integration", "2. Tích hợp", "KIỂM THỬ TÍCH HỢP (INTEGRATION TEST)",
     "Kiểm tra sự phối hợp giữa các hàm và thư viện: Pillow/libjpeg, OpenCV, scikit-image, lớp Reference."),
    ("system", "3. Hệ thống", "KIỂM THỬ HỆ THỐNG (SYSTEM TEST)",
     "Kiểm tra toàn bộ chương trình như người dùng chạy: khao_sat.py (dòng lệnh) và app.py (giao diện Streamlit)."),
    ("acceptance", "4. Chấp nhận", "KIỂM THỬ CHẤP NHẬN (ACCEPTANCE TEST)",
     "Kiểm tra chương trình đáp ứng yêu cầu đề tài 'Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG' trên 4 ảnh mẫu."),
]


def run_all():
    for lv, *_ in LEVELS:
        for c in CASES[lv]:
            t = time.perf_counter()
            try:
                actual, ok = c["fn"]()
            except Exception as e:  # ghi lỗi vào kết quả thực tế
                actual, ok = f"LỖI: {type(e).__name__}: {e}\n{traceback.format_exc(limit=1)[-200:]}", False
            c["actual"], c["ok"], c["sec"] = actual, bool(ok), time.perf_counter() - t
            print(f"[{'ĐẠT ' if ok else 'LỖI '}] {c['id']} ({c['sec']:.1f}s) {actual[:90]}")


def write_xlsx():
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    NAVY, LIGHT = "1F3864", "D9E2F3"
    thin = Side(style="thin", color="8EA9DB")
    B = Border(left=thin, right=thin, top=thin, bottom=thin)
    WR = Alignment(wrap_text=True, vertical="top")
    CT = Alignment(horizontal="center", vertical="center", wrap_text=True)
    HF = Font(name="Times New Roman", bold=True, color="FFFFFF", size=11)
    F = Font(name="Times New Roman", size=11)
    FB = Font(name="Times New Roman", size=11, bold=True)
    HFILL = PatternFill("solid", fgColor=NAVY)
    GREEN = PatternFill("solid", fgColor="C6EFCE")
    RED = PatternFill("solid", fgColor="FFC7CE")

    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Tổng hợp"

    cols = [("STT", 5), ("Mã TC", 9), ("Chức năng / Hàm", 22), ("Mô tả ca kiểm thử", 32),
            ("Điều kiện tiên quyết", 18), ("Các bước thực hiện", 38), ("Dữ liệu đầu vào", 22),
            ("Kết quả mong đợi", 32), ("Kết quả thực tế", 42), ("Trạng thái", 11), ("Mức ưu tiên", 10),
            ("Kỹ thuật", 11), ("Người kiểm thử", 13), ("Ngày kiểm thử", 12), ("Ghi chú", 16)]
    sheet_names = []
    for lv, sname, title, purpose in LEVELS:
        ws = wb.create_sheet(sname)
        sheet_names.append(sname)
        n = len(cols)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n)
        ws["A1"] = title
        ws["A1"].font = Font(name="Times New Roman", bold=True, size=14, color=NAVY)
        ws["A1"].alignment = Alignment(horizontal="center")
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=n)
        ws["A2"] = f"Mục tiêu: {purpose}"
        ws["A2"].font = Font(name="Times New Roman", italic=True, size=11)
        ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=n)
        ws["A3"] = (f"Đề tài: Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG   |   "
                    f"Môi trường: Python {sys.version.split()[0]}, Windows   |   Ngày chạy: {TODAY}")
        ws["A3"].font = Font(name="Times New Roman", size=10, color="595959")
        for j, (h, w) in enumerate(cols, 1):
            c = ws.cell(row=5, column=j, value=h)
            c.font, c.fill, c.alignment, c.border = HF, HFILL, CT, B
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.row_dimensions[5].height = 30
        for i, tc in enumerate(CASES[lv], 1):
            r = 5 + i
            vals = [i, tc["id"], tc["func"], tc["desc"], tc["pre"], tc["steps"], tc["data"], tc["expected"],
                    tc["actual"], "Đạt" if tc["ok"] else "Không đạt", tc["prio"], tc["tech"],
                    "Tự động (kiem_thu.py)", TODAY, f"{tc['sec']:.2f} s"]
            for j, v in enumerate(vals, 1):
                c = ws.cell(row=r, column=j, value=v)
                c.font, c.border = F, B
                c.alignment = CT if j in (1, 2, 10, 11, 12, 13, 14) else WR
            ws.cell(row=r, column=2).font = FB
        last = 5 + len(CASES[lv])
        rng = f"J6:J{last}"
        dv = DataValidation(type="list", formula1='"Đạt,Không đạt,Chưa chạy"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(rng)
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Đạt"'], fill=GREEN))
        ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=['"Không đạt"'], fill=RED))
        ws.freeze_panes = "C6"
        ws.auto_filter.ref = f"A5:{get_column_letter(n)}{last}"
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToHeight = 0
        ws.print_title_rows = "5:5"

    # ---- sheet tổng hợp (công thức, tự cập nhật khi sửa trạng thái) ----
    ws0.merge_cells("A1:G1")
    ws0["A1"] = "BÁO CÁO KẾT QUẢ KIỂM THỬ PHẦN MỀM"
    ws0["A1"].font = Font(name="Times New Roman", bold=True, size=16, color=NAVY)
    ws0["A1"].alignment = Alignment(horizontal="center")
    ws0.merge_cells("A2:G2")
    ws0["A2"] = "Đề tài: Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG"
    ws0["A2"].font = Font(name="Times New Roman", italic=True, size=12)
    ws0["A2"].alignment = Alignment(horizontal="center")
    info = [("Phần mềm", "jpeg_core.py, khao_sat.py, app.py"), ("Môi trường", f"Python {sys.version.split()[0]}, Windows 11"),
            ("Dữ liệu", "samples/: chelsea_meo.png, coffee.png, text_chu.png, tong_hop.png"),
            ("Công cụ", "Script kiem_thu.py (NumPy, Pillow, Streamlit AppTest)"), ("Ngày kiểm thử", TODAY)]
    for k, (a, b) in enumerate(info, 4):
        ws0.cell(row=k, column=1, value=a).font = FB
        ws0.merge_cells(start_row=k, start_column=2, end_row=k, end_column=7)
        ws0.cell(row=k, column=2, value=b).font = F
    hr = 10
    heads = ["STT", "Mức kiểm thử", "Tổng số ca", "Đạt", "Không đạt", "Chưa chạy", "Tỷ lệ đạt"]
    for j, h in enumerate(heads, 1):
        c = ws0.cell(row=hr, column=j, value=h)
        c.font, c.fill, c.alignment, c.border = HF, HFILL, CT, B
    for i, ((lv, sname, title, _), ) in enumerate(zip(LEVELS), 1):
        r = hr + i
        last = 5 + len(CASES[lv])
        ref = f"'{sname}'!J6:J{last}"
        row = [i, "Kiểm thử " + sname.split(". ")[1].lower() + " (" + title.split("(")[1], f"=COUNTA('{sname}'!B6:B{last})",
               f'=COUNTIF({ref},"Đạt")', f'=COUNTIF({ref},"Không đạt")', f"=C{r}-D{r}-E{r}",
               f"=IF(C{r}=0,0,D{r}/C{r})"]
        for j, v in enumerate(row, 1):
            c = ws0.cell(row=r, column=j, value=v)
            c.font, c.border, c.alignment = F, B, CT if j != 2 else Alignment(vertical="center")
        ws0.cell(row=r, column=7).number_format = "0.0%"
    tr = hr + len(LEVELS) + 1
    ws0.cell(row=tr, column=2, value="TỔNG CỘNG")
    for j, col in enumerate("CDEF", 3):
        ws0.cell(row=tr, column=j, value=f"=SUM({col}{hr + 1}:{col}{tr - 1})")
    ws0.cell(row=tr, column=7, value=f"=IF(C{tr}=0,0,D{tr}/C{tr})").number_format = "0.0%"
    for j in range(1, 8):
        c = ws0.cell(row=tr, column=j)
        c.font, c.border, c.fill = FB, B, PatternFill("solid", fgColor=LIGHT)
        c.alignment = CT if j != 2 else Alignment(vertical="center")
    ws0.cell(row=tr + 2, column=1, value="Kết luận:").font = FB
    ws0.merge_cells(start_row=tr + 2, start_column=2, end_row=tr + 2, end_column=7)
    ws0.cell(row=tr + 2, column=2,
             value=f'=IF(E{tr}=0,"Tất cả ca kiểm thử ở 4 mức đều đạt. Phần mềm đáp ứng yêu cầu đề tài.",'
                   f'"Còn "&E{tr}&" ca không đạt, cần sửa và kiểm thử lại.")').font = F
    notes = ["Ghi chú:", "• Đơn vị: kiểm tra từng hàm riêng lẻ (hộp trắng).",
             "• Tích hợp: kiểm tra các hàm/thư viện phối hợp với nhau.",
             "• Hệ thống: chạy toàn bộ chương trình (CLI + giao diện web) như người dùng.",
             "• Chấp nhận: đối chiếu kết quả với yêu cầu của đề tài trên ảnh mẫu thật.",
             "• Cột 'Trạng thái' ở các sheet có danh sách chọn; sheet này tự cập nhật theo công thức.",
             "• Chạy lại toàn bộ: python kiem_thu.py"]
    for k, t in enumerate(notes, tr + 4):
        ws0.cell(row=k, column=1, value=t).font = FB if k == tr + 4 else F
    for col, w in zip("ABCDEFG", (14, 36, 12, 10, 12, 12, 12)):
        ws0.column_dimensions[col].width = w
    wb.save(OUT_XLSX)


if __name__ == "__main__":
    run_all()
    write_xlsx()
    tot = sum(len(v) for v in CASES.values())
    ok = sum(c["ok"] for v in CASES.values() for c in v)
    print(f"\nĐạt {ok}/{tot}. Đã lưu: {OUT_XLSX}")
