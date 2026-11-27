"""
jpeg_core.py - Lõi tính toán cho đề tài
"Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG".

Nội dung chính
--------------
1. Bảng lượng tử hóa chuẩn JPEG (Annex K) và công thức quality -> bảng của libjpeg.
2. Nén/giải nén JPEG thật bằng Pillow (libjpeg) với chất lượng hoặc bảng tùy chọn.
3. Mô phỏng JPEG bằng numpy (DCT 8x8 -> chia bảng -> làm tròn) để xem hệ số DCT.
4. Các thước đo: tỷ lệ nén, bpp, MSE, PSNR, SSIM (tùy chọn).
5. Phân tích histogram và biên (Canny/Sobel) để biết chi tiết nào bị suy giảm.

Chỉ cần: numpy, Pillow, opencv-python. scikit-image là tùy chọn (chỉ để tính SSIM).
"""
from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:  # SSIM là tùy chọn
    from skimage.metrics import structural_similarity as _ssim
except Exception:  # pragma: no cover
    _ssim = None

# --------------------------------------------------------------------------
# 1. BẢNG LƯỢNG TỬ HÓA
# --------------------------------------------------------------------------
# Bảng độ chói chuẩn trong Annex K của ITU-T T.81 (ứng với quality = 50).
STD_LUMA = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.int32,
)


def quality_to_scale(quality: int) -> int:
    """Công thức libjpeg (jpeg_quality_scaling): quality 1..100 -> hệ số phần trăm."""
    q = int(min(max(quality, 1), 100))
    return 5000 // q if q < 50 else 200 - 2 * q


def quant_table(quality: int) -> np.ndarray:
    """Bảng độ chói 8x8 ứng với 'quality' (giống libjpeg, baseline: giá trị 1..255)."""
    s = quality_to_scale(quality)
    return np.clip((STD_LUMA * s + 50) // 100, 1, 255).astype(np.int32)


def table_for(mode: str, value: int) -> np.ndarray:
    """Bảng độ chói được dùng cho một cấu hình khảo sát.

    mode = 'quality': value là quality 1..100 (bảng chuẩn nhân hệ số).
    mode = 'flat'   : value là bước lượng tử hóa đồng đều 1..255 cho cả 64 hệ số.
    """
    if mode == "quality":
        return quant_table(value)
    if mode == "flat":
        return np.full((8, 8), int(min(max(value, 1), 255)), dtype=np.int32)
    raise ValueError(f"mode không hợp lệ: {mode}")


# --------------------------------------------------------------------------
# 2. NÉN / GIẢI NÉN JPEG THẬT (libjpeg qua Pillow)
# --------------------------------------------------------------------------
def encode_jpeg(img: Image.Image, mode: str, value: int) -> tuple[bytes, Image.Image]:
    """Nén ảnh thành JPEG trong bộ nhớ rồi giải nén lại.

    - Tắt chroma subsampling (4:4:4) để chỉ còn ảnh hưởng của lượng tử hóa.
    - Không dùng optimize để kích thước file ổn định, dễ so sánh.
    """
    buf = io.BytesIO()
    kw: dict[str, Any] = dict(format="JPEG", subsampling=0, optimize=False)
    if mode == "quality":
        kw["quality"] = int(min(max(value, 1), 100))
    else:
        t = [int(v) for v in table_for("flat", value).flatten()]
        kw["qtables"] = [t] if img.mode == "L" else [t, t]
    img.save(buf, **kw)
    data = buf.getvalue()
    dec = Image.open(io.BytesIO(data))
    dec.load()
    return data, dec.convert(img.mode)


# --------------------------------------------------------------------------
# 3. MÔ PHỎNG JPEG BẰNG NUMPY (kênh xám / kênh Y)
# --------------------------------------------------------------------------
def _dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos((2 * i + 1) * k * np.pi / (2 * n))
    c[0, :] *= np.sqrt(1.0 / n)
    c[1:, :] *= np.sqrt(2.0 / n)
    return c


_C = _dct_matrix()
AC_MASK = np.ones((8, 8), dtype=bool)
AC_MASK[0, 0] = False


def _pad8(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    return np.pad(g, ((0, (-h) % 8), (0, (-w) % 8)), mode="edge")


def _to_blocks(x: np.ndarray) -> np.ndarray:
    h, w = x.shape
    return x.reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2)


def _from_blocks(b: np.ndarray) -> np.ndarray:
    bh, bw = b.shape[:2]
    return b.swapaxes(1, 2).reshape(bh * 8, bw * 8)


def dct_blocks(gray: np.ndarray) -> np.ndarray:
    """DCT 2D 8x8 cho từng khối. Trả về mảng (số khối dọc, số khối ngang, 8, 8)."""
    x = _pad8(gray).astype(np.float64) - 128.0
    return _C @ _to_blocks(x) @ _C.T


def quantize(coef: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Lượng tử hóa: chia cho bảng rồi làm tròn (nửa ra xa số 0 như libjpeg)."""
    return np.sign(coef) * np.floor(np.abs(coef) / table + 0.5)


def idct_blocks(coef: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    x = _from_blocks(_C.T @ coef @ _C) + 128.0
    h, w = shape
    return np.clip(np.floor(x + 0.5), 0, 255)[:h, :w].astype(np.uint8)


def simulate_jpeg_gray(gray: np.ndarray, table: np.ndarray) -> dict[str, Any]:
    """Mô phỏng 'DCT -> lượng tử hóa -> khử lượng tử -> IDCT' cho ảnh xám."""
    coef = dct_blocks(gray)
    q = quantize(coef, table)
    recon = idct_blocks(q * table, gray.shape)
    return dict(coef=coef, q=q, recon=recon)


# --------------------------------------------------------------------------
# 4. THƯỚC ĐO CHẤT LƯỢNG
# --------------------------------------------------------------------------
def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr_from_mse(m: float, peak: float = 255.0) -> float | None:
    """PSNR = 10*log10(peak^2 / MSE). Trả về None khi MSE = 0 (hai ảnh giống hệt)."""
    return None if m <= 0 else float(10.0 * np.log10(peak * peak / m))


def safe_ssim(a: np.ndarray, b: np.ndarray) -> float | None:
    if _ssim is None or min(a.shape[:2]) < 7:
        return None
    if a.ndim == 3:
        return float(_ssim(a, b, data_range=255, channel_axis=2))
    return float(_ssim(a, b, data_range=255))


# --------------------------------------------------------------------------
# 5. HISTOGRAM VÀ BIÊN
# --------------------------------------------------------------------------
def hist_gray(g: np.ndarray) -> np.ndarray:
    return np.bincount(g.ravel(), minlength=256).astype(np.float64)


def hist_similarity(h0: np.ndarray, h1: np.ndarray) -> tuple[float, float | None]:
    """(giao histogram, hệ số tương quan) giữa hai histogram đã chuẩn hóa."""
    p0, p1 = h0 / h0.sum(), h1 / h1.sum()
    inter = float(np.minimum(p0, p1).sum())
    if p0.std() == 0 or p1.std() == 0:
        return inter, None
    return inter, float(np.corrcoef(p0, p1)[0, 1])


def canny_thresholds(g: np.ndarray) -> tuple[float, float]:
    """Ngưỡng Canny tự động từ ảnh GỐC (Otsu), dùng lại cho ảnh nén để so sánh công bằng."""
    hi, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi = float(np.clip(hi, 40.0, 250.0))
    return 0.5 * hi, hi


def canny(g: np.ndarray, lo: float, hi: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(g, (5, 5), 1.4)
    return cv2.Canny(blurred, lo, hi) > 0


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def compare_edges(e0: np.ndarray, e1: np.ndarray, tol: int = 1) -> dict[str, Any]:
    """So sánh bản đồ biên gốc e0 và biên sau nén e1 với dung sai 'tol' điểm ảnh.

    recall    = tỷ lệ biên gốc còn được giữ lại (1 - recall = chi tiết biên bị mất)
    precision = tỷ lệ biên sau nén có thật trong ảnh gốc (1 - precision = biên giả:
                nhiễu khối, nhiễu vòng)
    """
    d0, d1 = _dilate(e0, tol), _dilate(e1, tol)
    n0, n1 = int(e0.sum()), int(e1.sum())
    kept = e0 & d1
    good = e1 & d0
    recall = kept.sum() / n0 if n0 else 1.0
    precision = good.sum() / n1 if n1 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return dict(
        recall=float(recall),
        precision=float(precision),
        f1=float(f1),
        n_orig=n0,
        n_comp=n1,
        lost=e0 & ~d1,  # biên gốc đã mất
        spurious=e1 & ~d0,  # biên giả xuất hiện sau nén
        survived=kept,
    )


def mean_gradient(g: np.ndarray) -> float:
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy)))


def laplacian_var(g: np.ndarray) -> float:
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def blockiness(g: np.ndarray) -> float | None:
    """Tỷ số độ chênh lệch trung bình tại ranh giới khối 8x8 so với bên trong khối.

    Ảnh tự nhiên chưa nén mạnh có giá trị gần 1; nén mạnh làm giá trị tăng vì xuất hiện
    các bước nhảy nhân tạo tại ranh giới khối (nhiễu khối).
    """
    if min(g.shape) < 16:
        return None
    f = g.astype(np.float32)
    out = []
    for axis in (1, 0):
        d = np.abs(np.diff(f, axis=axis))
        idx = np.arange(d.shape[axis])
        on = (idx % 8) == 7  # chênh lệch giữa cột/hàng 8k+7 và 8k+8
        sel_on = d[:, on] if axis == 1 else d[on, :]
        sel_off = d[:, ~on] if axis == 1 else d[~on, :]
        out.append(float(sel_on.mean()) / max(float(sel_off.mean()), 1e-6))
    return float(np.mean(out))


# --------------------------------------------------------------------------
# 6. LỚP THAM CHIẾU: tính một lần cho ảnh gốc, đánh giá nhiều mức nén
# --------------------------------------------------------------------------
class Reference:
    """Giữ các đại lượng của ảnh gốc để đánh giá nhanh nhiều cấu hình lượng tử hóa."""

    def __init__(self, src: Image.Image, grayscale: bool = False, edge_tol: int = 1):
        self.img = src.convert("L" if grayscale else "RGB")
        self.arr = np.asarray(self.img)
        self.gray = np.asarray(self.img.convert("L"))
        self.h, self.w = self.gray.shape
        self.raw_bytes = int(self.arr.size)  # W*H*số kênh, mỗi mẫu 1 byte
        self.edge_tol = edge_tol
        self.lo, self.hi = canny_thresholds(self.gray)
        self.edges = canny(self.gray, self.lo, self.hi)
        self.edge_zone = _dilate(self.edges, 2)  # vùng lân cận biên (±2 px)
        self.grad = mean_gradient(self.gray)
        self.lap = laplacian_var(self.gray)
        self.block = blockiness(self.gray)
        self.hist = hist_gray(self.gray)
        self.dct = dct_blocks(self.gray)

    # ---- đánh giá một cấu hình ------------------------------------------------
    def evaluate(self, mode: str, value: int, arrays: bool = False) -> dict[str, Any]:
        data, dec = encode_jpeg(self.img, mode, value)
        a1 = np.asarray(dec)
        g1 = np.asarray(dec.convert("L"))
        size = len(data)
        table = table_for(mode, value)

        m = mse(self.arr, a1)
        m_y = mse(self.gray, g1)
        e1 = canny(g1, self.lo, self.hi)
        ec = compare_edges(self.edges, e1, self.edge_tol)

        err2 = (self.gray.astype(np.float64) - g1.astype(np.float64)) ** 2
        z = self.edge_zone
        mse_edge = float(err2[z].mean()) if z.any() else None
        mse_flat = float(err2[~z].mean()) if (~z).any() else None

        h1 = hist_gray(g1)
        h_inter, h_corr = hist_similarity(self.hist, h1)

        q = quantize(self.dct, table)
        sim_recon = idct_blocks(q * table, self.gray.shape)

        res: dict[str, Any] = dict(
            mode=mode,
            value=int(value),
            size_bytes=size,
            raw_bytes=self.raw_bytes,
            cr=self.raw_bytes / size,
            bpp=8.0 * size / (self.w * self.h),
            mse=m,
            psnr=psnr_from_mse(m),
            mse_y=m_y,
            psnr_y=psnr_from_mse(m_y),
            ssim=safe_ssim(self.arr, a1),
            edge_recall=ec["recall"],
            edge_precision=ec["precision"],
            edge_f1=ec["f1"],
            edges_orig=ec["n_orig"],
            edges_comp=ec["n_comp"],
            sharp_ratio=mean_gradient(g1) / self.grad if self.grad else None,
            lap_ratio=laplacian_var(g1) / self.lap if self.lap else None,
            blockiness=blockiness(g1),
            blockiness_orig=self.block,
            mse_edge=mse_edge,
            mse_flat=mse_flat,
            edge_zone_frac=float(z.mean()),
            hist_inter=h_inter,
            hist_corr=h_corr,
            levels_orig=int((self.hist > 0).sum()),
            levels_comp=int((h1 > 0).sum()),
            zero_ac=float((q[:, :, AC_MASK] == 0).mean()),
            nonzero_per_block=float((q[:, :, AC_MASK] != 0).sum(axis=-1).mean()),
            sim_psnr=psnr_from_mse(mse(self.gray, sim_recon)),
            psnr_y_libjpeg=psnr_from_mse(m_y),
        )
        if arrays:
            res["_arrays"] = dict(
                dec=dec,
                gray=g1,
                edges=e1,
                lost=ec["lost"],
                spurious=ec["spurious"],
                survived=ec["survived"],
                q=q,
                table=table,
                hist=h1,
                signed_err=(g1.astype(np.int16) - self.gray.astype(np.int16)),
            )
        return res

    def sweep(self, mode: str, values: list[int]) -> list[dict[str, Any]]:
        return [self.evaluate(mode, v) for v in values]


# --------------------------------------------------------------------------
# 6b. LỌC ẢNH SAU GIẢI NÉN (hậu xử lý)
# --------------------------------------------------------------------------
SMOOTH_KINDS = {
    "mean": "Lọc trung bình",
    "gaussian": "Lọc Gauss",
    "median": "Lọc trung vị",
    "bilateral": "Lọc song phương",
}
SHARPEN_KINDS = {
    "laplacian": "Laplacian",
    "unsharp": "Unsharp mask",
}


def smooth_filter(arr: np.ndarray, kind: str, ksize: int = 3, sigma: float = 1.0,
                  sigma_color: float = 30.0) -> np.ndarray:
    """Lọc làm mượt (thông thấp) để giảm nhiễu khối / nhiễu vòng sau nén JPEG.

    kind: 'mean' | 'gaussian' | 'median' | 'bilateral'; ksize là cỡ cửa sổ lẻ (3, 5, 7...).
    """
    k = int(ksize) | 1  # ép về số lẻ
    a = np.ascontiguousarray(arr)
    if kind == "mean":
        return cv2.blur(a, (k, k))
    if kind == "gaussian":
        return cv2.GaussianBlur(a, (k, k), sigma)
    if kind == "median":
        return cv2.medianBlur(a, k)
    if kind == "bilateral":
        # sigma_color nhỏ: chỉ làm mượt chênh lệch nhỏ (nhiễu khối), giữ lại biên mạnh
        return cv2.bilateralFilter(a, k, sigma_color, max(k, 3))
    raise ValueError(f"Bộ lọc không hợp lệ: {kind}")


def sharpen_filter(arr: np.ndarray, kind: str, amount: float = 1.0, sigma: float = 1.0) -> np.ndarray:
    """Lọc làm sắc nét (tăng cường tần số cao).

    - 'laplacian': g = f − amount · ∇²f
    - 'unsharp'  : g = f + amount · (f − Gauss_sigma(f))
    """
    f = arr.astype(np.float32)
    if kind == "laplacian":
        lap = cv2.Laplacian(f, cv2.CV_32F, ksize=1)
        out = f - amount * lap
    elif kind == "unsharp":
        blur = cv2.GaussianBlur(f, (0, 0), sigma)
        out = f + amount * (f - blur)
    else:
        raise ValueError(f"Bộ lọc không hợp lệ: {kind}")
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def equalize(arr: np.ndarray, method: str = "global", clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Cân bằng histogram. Ảnh màu: chỉ cân bằng kênh độ chói Y (YCrCb) để không lệch màu.

    method = 'global' (cân bằng toàn cục) | 'clahe' (cân bằng thích nghi có giới hạn tương phản)
    """
    def _eq(g):
        if method == "clahe":
            return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)
        return cv2.equalizeHist(g)

    if arr.ndim == 2:
        return _eq(np.ascontiguousarray(arr))
    ycc = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = _eq(np.ascontiguousarray(ycc[:, :, 0]))
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def cdf(hist: np.ndarray) -> np.ndarray:
    c = np.cumsum(hist)
    return c / c[-1] if c[-1] else c


def to_gray(arr: np.ndarray) -> np.ndarray:
    return arr if arr.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2GRAY)


def quality_vs_reference(ref: "Reference", arr: np.ndarray) -> dict[str, Any]:
    """Đo một ảnh bất kỳ (vd. ảnh nén đã lọc) so với ảnh gốc: MSE, PSNR, SSIM, biên, khối, sắc nét."""
    g = to_gray(arr)
    m = mse(ref.arr, arr)
    ec = compare_edges(ref.edges, canny(g, ref.lo, ref.hi), ref.edge_tol)
    return dict(
        mse=m,
        psnr=psnr_from_mse(m),
        ssim=safe_ssim(ref.arr, arr),
        edge_recall=ec["recall"],
        edge_precision=ec["precision"],
        blockiness=blockiness(g),
        sharp_ratio=mean_gradient(g) / ref.grad if ref.grad else None,
        lost=ec["lost"],
        spurious=ec["spurious"],
        survived=ec["survived"],
    )


# --------------------------------------------------------------------------
# 7. HÌNH ẢNH PHỤC VỤ HIỂN THỊ
# --------------------------------------------------------------------------
def diff_map(a0: np.ndarray, a1: np.ndarray, gain: float = 8.0) -> np.ndarray:
    """Ảnh sai số tuyệt đối |gốc - nén| khuếch đại 'gain' lần (xám, 0 = tối)."""
    d = np.abs(a0.astype(np.int16) - a1.astype(np.int16))
    if d.ndim == 3:
        d = d.max(axis=2)
    return np.clip(d * gain, 0, 255).astype(np.uint8)


def edge_overlay(gray0: np.ndarray, survived: np.ndarray, lost: np.ndarray,
                 spurious: np.ndarray) -> np.ndarray:
    """Ảnh chồng biên: trắng = biên còn giữ, cam = biên gốc bị mất, xanh = biên giả mới."""
    base = (gray0.astype(np.float32) * 0.30).astype(np.uint8)
    out = np.stack([base] * 3, axis=-1)
    for mask, color in (
        (survived, (235, 235, 235)),
        (lost, (235, 104, 52)),
        (spurious, (85, 152, 231)),
    ):
        out[_dilate(mask, 1)] = color  # nở 1 px để dễ nhìn trên màn hình
    return out


def best_crop(edges: np.ndarray, size: int = 96) -> tuple[int, int, int, int]:
    """Cửa sổ size x size có nhiều biên nhất (để phóng to xem nhiễu vòng, mất chi tiết)."""
    h, w = edges.shape
    size = int(min(size, h, w))
    ii = cv2.integral(edges.astype(np.uint8))
    best, pos = -1, (0, 0)
    step = max(size // 4, 1)
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            s = ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x]
            if s > best:
                best, pos = int(s), (y, x)
    y, x = pos
    return y, x, y + size, x + size


# --------------------------------------------------------------------------
# 8. ẢNH TỔNG HỢP (không cần ảnh ngoài): gradient mượt, cạnh sắc, chữ, nhiễu hạt
# --------------------------------------------------------------------------
def synthetic_image(size: int = 384, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    h = size // 2
    # góc trên trái: dải màu mượt (dễ thấy hiện tượng phân dải khi nén mạnh)
    ramp = np.tile(np.linspace(40, 215, h, dtype=np.float32), (h, 1))
    img[:h, :h] = np.stack([ramp, ramp * 0.8 + 20, 255 - ramp], axis=-1).astype(np.uint8)
    # góc trên phải: hình học cạnh sắc
    tr = np.full((h, size - h, 3), 235, np.uint8)
    cv2.rectangle(tr, (20, 20), (110, 110), (30, 30, 30), -1)
    cv2.circle(tr, (150, 70), 45, (200, 40, 40), -1)
    cv2.line(tr, (10, 170), (180, 130), (20, 20, 120), 3)
    cv2.putText(tr, "JPEG", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    img[:h, h:] = tr
    # góc dưới trái: họa tiết nhiễu hạt (chi tiết tần số cao)
    tex = rng.normal(128, 38, (size - h, h)).astype(np.float32)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.8)
    img[h:, :h] = np.clip(np.stack([tex] * 3, axis=-1), 0, 255).astype(np.uint8)
    # góc dưới phải: sọc mảnh
    st = np.zeros((size - h, size - h, 3), np.uint8) + 220
    for x in range(0, size - h, 6):
        st[:, x : x + 2] = 40
    img[h:, h:] = st
    return Image.fromarray(img)
