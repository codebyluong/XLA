"""
app.py - Giao diện web khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG.

Chạy:   streamlit run app.py
Lõi tính toán nằm trong jpeg_core.py (NumPy, Pillow, OpenCV).
"""
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

import jpeg_core as jc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(HERE, "samples")
INK, ORANGE, TEAL, BLUE, GREY = "#1B2A41", "#E8833A", "#2A9D8F", "#3D6FB6", "#8A94A6"
QCMAP = LinearSegmentedColormap.from_list("q", ["#FFFFFF", "#F6C8A4", ORANGE, "#9C3D10"])
SWEEP_Q = [100, 95, 90, 80, 75, 70, 60, 50, 40, 30, 25, 20, 10, 5, 3]

st.set_page_config(page_title="Lượng tử hóa JPEG", layout="wide")


# ----------------------------------------------------------------------------
# Hàm tiện ích
# ----------------------------------------------------------------------------
def fmt(x, nd=2, unit=""):
    if x is None:
        return "∞" if unit == " dB" else "—"
    return f"{x:,.{nd}f}{unit}".replace(",", " ").replace(".", ",")


def kb(n):
    return fmt(n / 1024, 1, " KB")


@st.cache_resource(show_spinner="Đang phân tích ảnh gốc…")
def load_reference(image_bytes: bytes, grayscale: bool) -> jc.Reference:
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return jc.Reference(img, grayscale=grayscale)


@st.cache_data(show_spinner="Đang nén thử nhiều mức quality…")
def run_sweep(image_bytes: bytes, grayscale: bool, qualities: tuple) -> pd.DataFrame:
    ref = load_reference(image_bytes, grayscale)
    rows = []
    for q in qualities:
        r = ref.evaluate("quality", q)
        rows.append({
            "quality": q,
            "dung_luong_KB": round(r["size_bytes"] / 1024, 2),
            "CR": round(r["cr"], 2),
            "bpp": round(r["bpp"], 3),
            "MSE": round(r["mse"], 2),
            "PSNR_dB": None if r["psnr"] is None else round(r["psnr"], 2),
            "SSIM": None if r["ssim"] is None else round(r["ssim"], 4),
            "he_so_AC_bang_0_%": round(r["zero_ac"] * 100, 1),
            "bien_giu_lai_%": round(r["edge_recall"] * 100, 1),
            "bien_gia_%": round((1 - r["edge_precision"]) * 100, 1),
            "MSE_vung_bien": None if r["mse_edge"] is None else round(r["mse_edge"], 2),
            "MSE_vung_phang": None if r["mse_flat"] is None else round(r["mse_flat"], 2),
            "chi_so_khoi": None if r["blockiness"] is None else round(r["blockiness"], 3),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Đang nén và lọc ở nhiều mức quality…")
def run_filter_sweep(image_bytes: bytes, grayscale: bool, qualities: tuple, kind: str, ksize: int,
                     sigma: float, sigma_color: float) -> pd.DataFrame:
    """Với mỗi quality: đo PSNR, SSIM, chỉ số khối trước và sau khi lọc làm mượt."""
    ref = load_reference(image_bytes, grayscale)
    rows = []
    for q in qualities:
        _, dec = jc.encode_jpeg(ref.img, "quality", q)
        a = np.asarray(dec)
        b = jc.quality_vs_reference(ref, a)
        f = jc.quality_vs_reference(ref, jc.smooth_filter(a, kind, ksize, sigma, sigma_color))
        rows.append({
            "quality": q,
            "PSNR_nen": None if b["psnr"] is None else round(b["psnr"], 2),
            "PSNR_sau_loc": None if f["psnr"] is None else round(f["psnr"], 2),
            "SSIM_nen": None if b["ssim"] is None else round(b["ssim"], 4),
            "SSIM_sau_loc": None if f["ssim"] is None else round(f["ssim"], 4),
            "chi_so_khoi_nen": None if b["blockiness"] is None else round(b["blockiness"], 3),
            "chi_so_khoi_sau_loc": None if f["blockiness"] is None else round(f["blockiness"], 3),
        })
    return pd.DataFrame(rows)


def zoom(arr: np.ndarray, box, size: int = 384) -> Image.Image:
    y0, x0, y1, x1 = box
    return Image.fromarray(np.ascontiguousarray(arr[y0:y1, x0:x1])).resize((size, size), Image.NEAREST)


def compare_metrics(base: dict, filt: dict) -> pd.DataFrame:
    """Bảng so sánh ảnh nén và ảnh nén đã lọc (đều so với ảnh gốc)."""
    spec = [
        ("MSE (thấp hơn = tốt hơn)", "mse", 1, 2),
        ("PSNR, dB (cao hơn = tốt hơn)", "psnr", 1, 2),
        ("SSIM (cao hơn = tốt hơn)", "ssim", 1, 4),
        ("Chỉ số khối (gần 1 = ít nhiễu khối)", "blockiness", 1, 3),
        ("Biên gốc còn giữ, %", "edge_recall", 100, 1),
        ("Biên giả, %", "edge_precision", -100, 1),
        ("Độ sắc nét (gradient / gốc)", "sharp_ratio", 1, 3),
    ]
    rows = []
    for name, key, mul, nd in spec:
        def val(d):
            x = d[key]
            if x is None:
                return None
            return (1 - x) * 100 if mul < 0 else x * mul
        b, f = val(base), val(filt)
        delta = "—" if b is None or f is None else ("+" if f - b >= 0 else "−") + fmt(abs(f - b), nd)
        rows.append({"Chỉ số": name, "Ảnh nén": fmt(b, nd), "Nén + lọc": fmt(f, nd), "Thay đổi": delta})
    return pd.DataFrame(rows).set_index("Chỉ số")


def sample_images():
    files = []
    if os.path.isdir(SAMPLE_DIR):
        files = sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".png", ".bmp", ".tif", ".tiff")))
    return files


def to_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def table_figure(t: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(t, cmap=QCMAP, vmin=0, vmax=255)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, int(t[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if t[i, j] > 150 else INK)
    ax.set_xticks(range(8)); ax.set_yticks(range(8))
    ax.set_xlabel("v (tần số ngang)"); ax.set_ylabel("u (tần số dọc)")
    ax.set_title(title, color=INK)
    fig.tight_layout()
    return fig


def line_fig(df, col, ylabel, color, title):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = df["quality"].astype(str)
    ax.plot(x, df[col], marker="o", color=color, lw=2)
    for xi, yi in zip(x, df[col]):
        if yi is not None and not pd.isna(yi):
            ax.annotate(f"{yi:g}", (xi, yi), textcoords="offset points", xytext=(0, 6),
                        ha="center", fontsize=8, color=INK)
    ax.set_xlabel("quality (trái: nén nhẹ → phải: nén mạnh)")
    ax.set_ylabel(ylabel); ax.set_title(title, color=INK)
    ax.grid(axis="y", color="#E2E6EC"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# THANH BÊN: đầu vào
# ----------------------------------------------------------------------------
st.sidebar.title("Đầu vào")
src_kind = st.sidebar.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True)
image_bytes = None
image_name = ""
if src_kind == "Tải ảnh lên":
    up = st.sidebar.file_uploader("Chọn ảnh (nên dùng PNG/BMP chưa nén)", type=["png", "bmp", "tif", "tiff", "jpg", "jpeg"])
    if up is not None:
        image_bytes = up.getvalue()
        image_name = up.name
        if up.name.lower().endswith((".jpg", ".jpeg")):
            st.sidebar.warning("Ảnh JPEG đã bị nén một lần; kết quả sẽ là nén hai lần.")
else:
    files = sample_images()
    if files:
        name = st.sidebar.selectbox("Ảnh mẫu", files)
        with open(os.path.join(SAMPLE_DIR, name), "rb") as f:
            image_bytes = f.read()
        image_name = name
    else:
        image_bytes = to_bytes(jc.synthetic_image(384))
        image_name = "anh_tong_hop.png"

grayscale = st.sidebar.checkbox("Chuyển sang ảnh xám", value=False,
                                help="Chỉ khảo sát kênh độ chói, bỏ ảnh hưởng của màu.")

st.sidebar.markdown("---")
st.sidebar.subheader("Tham số lượng tử hóa")
mode_label = st.sidebar.radio("Cách đặt bảng Q", ["Theo quality (bảng chuẩn)", "Bước đều cho cả 64 hệ số"])
mode = "quality" if mode_label.startswith("Theo") else "flat"
if mode == "quality":
    value = st.sidebar.slider("Quality", 1, 100, 75)
    S = jc.quality_to_scale(value)
    st.sidebar.caption(f"Hệ số tỉ lệ S = {S}  ⇒  Q(0,0) = {jc.quant_table(value)[0, 0]}, Q(7,7) = {jc.quant_table(value)[7, 7]}")
else:
    value = st.sidebar.slider("Bước lượng tử k", 1, 255, 16)
    st.sidebar.caption("Mọi phần tử của bảng Q đều bằng k.")

st.sidebar.markdown("---")
gain = st.sidebar.slider("Khuếch đại ảnh sai số", 1, 20, 6)
st.sidebar.caption("Chế độ cố định: 4:4:4 (không lấy mẫu con màu), không tối ưu Huffman.")

if image_bytes is None:
    st.title("Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG")
    st.info("Hãy tải một ảnh lên ở thanh bên trái.")
    st.stop()

# ----------------------------------------------------------------------------
# TÍNH TOÁN
# ----------------------------------------------------------------------------
ref = load_reference(image_bytes, grayscale)
res = ref.evaluate(mode, value, arrays=True)
A = res["_arrays"]
dec_img = A["dec"]
table = A["table"]

jpeg_buf = io.BytesIO()
data_bytes, _ = jc.encode_jpeg(ref.img, mode, value)
jpeg_buf.write(data_bytes)

# ----------------------------------------------------------------------------
# GIAO DIỆN CHÍNH
# ----------------------------------------------------------------------------
st.title("Khảo sát ảnh hưởng của lượng tử hóa đến chất lượng nén JPEG")
label = f"quality = {value}" if mode == "quality" else f"bước đều k = {value}"
st.caption(f"Ảnh: **{image_name}** · {ref.w}×{ref.h} · {'xám' if grayscale else 'màu RGB'} · {label}")

m = st.columns(7)
m[0].metric("Dung lượng gốc", kb(res["raw_bytes"]))
m[1].metric("Dung lượng JPEG", kb(res["size_bytes"]))
m[2].metric("Tỷ lệ nén CR", fmt(res["cr"], 2, " : 1"))
m[3].metric("bpp", fmt(res["bpp"], 3))
m[4].metric("MSE", fmt(res["mse"], 2))
m[5].metric("PSNR", fmt(res["psnr"], 2, " dB"))
m[6].metric("SSIM", fmt(res["ssim"], 4))

tabs = st.tabs(["Ảnh gốc và ảnh nén", "Bảng lượng tử hóa", "Ảnh sai số", "Histogram",
                "Phát hiện biên", "Lọc ảnh", "Quét nhiều mức quality", "Công thức"])

# --- Tab 1 -------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns(2)
    c1.image(ref.img, caption=f"Ảnh gốc · {kb(res['raw_bytes'])}")
    c2.image(dec_img, caption=f"Ảnh JPEG giải nén · {kb(res['size_bytes'])}")
    st.subheader("Phóng to vùng nhiều biên")
    y0, x0, y1, x1 = jc.best_crop(ref.edges, 96)
    z0 = np.asarray(ref.img)[y0:y1, x0:x1]
    z1 = np.asarray(dec_img)[y0:y1, x0:x1]
    big = lambda a: Image.fromarray(a).resize((384, 384), Image.NEAREST)  # noqa: E731
    d1, d2 = st.columns(2)
    d1.image(big(z0), caption="Gốc (phóng to 4 lần)")
    d2.image(big(z1), caption="Nén (phóng to 4 lần)")
    ext = "jpg"
    st.download_button("Tải ảnh JPEG đã nén", data=jpeg_buf.getvalue(),
                       file_name=f"nen_{mode}_{value}.{ext}", mime="image/jpeg")

# --- Tab 2 -------------------------------------------------------------------
with tabs[1]:
    c1, c2 = st.columns([1, 1])
    c1.pyplot(table_figure(table, f"Bảng Q độ chói ({label})"))
    with c2:
        st.markdown(
            f"""
**Bảng lượng tử hóa** là ma trận 8×8: mỗi ô Q(u,v) là bước lượng tử của hệ số DCT cùng vị trí.

- Hệ số được nén bằng: **Fq = round(F / Q)**; giải nén: **F' = Fq × Q**.
- Hệ số có |F| < Q/2 bị làm tròn về 0 (bị loại bỏ).
- Sai số trên mỗi hệ số không vượt quá Q/2.

**Số liệu với ảnh hiện tại (kênh độ chói):**
- Tỷ lệ hệ số AC bị làm tròn về 0: **{fmt(res['zero_ac'] * 100, 1)} %**
- Số hệ số AC khác 0 trung bình mỗi khối: **{fmt(res['nonzero_per_block'], 2)} / 63**
"""
        )
        if mode == "quality":
            st.markdown(
                f"""
**Ánh xạ quality → bảng Q (thư viện libjpeg):**
S = 5000 / q khi q < 50; S = 200 − 2q khi q ≥ 50.
Q(u,v) = ⌊(Q₅₀(u,v)·S + 50) / 100⌋, kẹp trong 1…255.
Với q = {value}: **S = {jc.quality_to_scale(value)}**.
"""
            )

# --- Tab 3 -------------------------------------------------------------------
with tabs[2]:
    c1, c2 = st.columns(2)
    d = jc.diff_map(ref.arr, np.asarray(dec_img), gain=gain)
    rgb = (plt.get_cmap("inferno")(d / 255.0)[:, :, :3] * 255).astype(np.uint8)
    c1.image(rgb, caption=f"|gốc − nén| × {gain} (sáng = sai nhiều)")
    with c2:
        st.markdown("**Sai số tách theo vùng (kênh độ chói)**")
        st.write(pd.DataFrame({
            "Vùng": ["Sát biên (±2 điểm ảnh)", "Vùng phẳng", "Toàn ảnh"],
            "MSE": [fmt(res["mse_edge"]), fmt(res["mse_flat"]), fmt(res["mse_y"])],
            "Tỉ lệ diện tích": [fmt(res["edge_zone_frac"] * 100, 1, " %"),
                                fmt((1 - res["edge_zone_frac"]) * 100, 1, " %"), "100 %"],
        }))
        if res["mse_edge"] and res["mse_flat"]:
            st.info(f"MSE ở vùng sát biên gấp **{fmt(res['mse_edge'] / res['mse_flat'], 1)} lần** vùng phẳng.")
        se = A["signed_err"].ravel()
        fig, ax = plt.subplots(figsize=(5, 2.8))
        lim = int(max(5, np.percentile(np.abs(se), 99.5)))
        ax.hist(se, bins=np.arange(-lim, lim + 2) - 0.5, color=ORANGE)
        ax.set_xlabel("Sai số điểm ảnh (nén − gốc)"); ax.set_ylabel("Số điểm ảnh")
        ax.set_title("Histogram sai số", color=INK); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig)
        st.caption(f"Chỉ số khối: gốc {fmt(res['blockiness_orig'], 3)} → nén {fmt(res['blockiness'], 3)} "
                   "(>1 và tăng dần ⇒ nhiễu khối rõ hơn).")

# --- Tab 4 -------------------------------------------------------------------
with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Histogram mức xám**")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(np.arange(256), ref.hist, color=GREY, lw=1.5, label="Ảnh gốc")
        ax.plot(np.arange(256), A["hist"], color=ORANGE, lw=1.5, label="Ảnh nén")
        ax.set_xlabel("Mức xám"); ax.set_ylabel("Số điểm ảnh"); ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); st.pyplot(fig)
        st.write(pd.DataFrame({
            "Chỉ số": ["Giao histogram (1 = giống hệt)", "Hệ số tương quan", "Số mức xám xuất hiện"],
            "Giá trị": [fmt(res["hist_inter"], 4), fmt(res["hist_corr"], 4),
                        f"{res['levels_orig']} → {res['levels_comp']}"],
        }))
    with c2:
        st.markdown("**Histogram hệ số DCT tại một vị trí (u,v)**")
        u = st.number_input("u (hàng)", 0, 7, 0)
        v = st.number_input("v (cột)", 0, 7, 1)
        coef = ref.dct[:, :, u, v].ravel()
        qv = int(table[u, v])
        deq = A["q"][:, :, u, v].ravel() * qv
        fig, ax = plt.subplots(figsize=(6, 3.4))
        lim = float(max(np.percentile(np.abs(coef), 99), qv * 2, 10))
        ax.hist(coef, bins=np.linspace(-lim, lim, 121), color=GREY, alpha=0.6, label="Trước lượng tử hóa")
        vals, cnt = np.unique(deq, return_counts=True)
        keep = np.abs(vals) <= lim
        ax.bar(vals[keep], cnt[keep], width=max(qv * 0.4, lim / 80), color=ORANGE, alpha=0.9,
               label=f"Sau lượng tử hóa (bước {qv})")
        ax.set_xlim(-lim, lim); ax.set_xlabel(f"Giá trị hệ số F({u},{v})"); ax.set_ylabel("Số khối")
        ax.legend(frameon=False, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig)
        st.caption(f"Tỷ lệ khối có hệ số ({u},{v}) bị làm tròn về 0: "
                   f"{fmt((A['q'][:, :, u, v] == 0).mean() * 100, 1)} %. "
                   "Sau lượng tử hóa hệ số chỉ còn nhận bội số của Q.")

# --- Tab 5 -------------------------------------------------------------------
with tabs[4]:
    c = st.columns(3)
    c[0].metric("Biên gốc còn giữ (Recall)", fmt(res["edge_recall"] * 100, 1, " %"))
    c[1].metric("Biên giả (1 − Precision)", fmt((1 - res["edge_precision"]) * 100, 1, " %"))
    c[2].metric("Độ sắc nét (gradient nén / gốc)", fmt(res["sharp_ratio"], 3))
    ov = jc.edge_overlay(ref.gray, A["survived"], A["lost"], A["spurious"])
    c1, c2 = st.columns(2)
    c1.image(ov, caption="Trắng: biên còn giữ · Cam: biên gốc bị mất · Xanh: biên giả mới xuất hiện")
    with c2:
        e0 = (ref.edges * 255).astype(np.uint8)
        e1 = (A["edges"] * 255).astype(np.uint8)
        st.image(np.hstack([e0, np.full((e0.shape[0], 6), 128, np.uint8), e1]),
                 caption="Bản đồ biên Canny: ảnh gốc (trái) và ảnh nén (phải)")
        st.caption(f"Ngưỡng Canny (Otsu trên ảnh gốc): thấp = {ref.lo:.0f}, cao = {ref.hi:.0f}; "
                   "dùng chung cho mọi mức nén. So khớp biên với dung sai 1 điểm ảnh.")

# --- Tab 6: Lọc ảnh ------------------------------------------------------------
with tabs[5]:
    dec_arr = np.asarray(dec_img)
    base = jc.quality_vs_reference(ref, dec_arr)
    box = jc.best_crop(ref.edges, 96)
    st.caption(f"Bộ lọc áp lên **ảnh JPEG đã giải nén** ({label}); mọi chỉ số đều so với **ảnh gốc**.")
    ftabs = st.tabs(["1. Làm mượt (giảm nhiễu khối)", "2. Làm sắc nét", "3. Cân bằng histogram"])

    # ---- 1. Làm mượt ------------------------------------------------------------
    with ftabs[0]:
        c = st.columns(4)
        s_kind = c[0].selectbox("Bộ lọc", list(jc.SMOOTH_KINDS), format_func=jc.SMOOTH_KINDS.get, key="s_kind")
        s_k = c[1].select_slider("Cỡ cửa sổ", [3, 5, 7, 9], 3, key="s_k")
        s_sigma = c[2].slider("σ (Gauss)", 0.3, 3.0, 1.0, 0.1, key="s_sigma",
                              disabled=s_kind != "gaussian")
        s_sc = c[3].slider("σ màu (song phương)", 5, 100, 30, 5, key="s_sc",
                           disabled=s_kind != "bilateral")
        sm = jc.smooth_filter(dec_arr, s_kind, s_k, s_sigma, s_sc)
        fm = jc.quality_vs_reference(ref, sm)
        i1, i2 = st.columns(2)
        i1.image(dec_img, caption="Ảnh nén")
        i2.image(sm, caption=f"Ảnh nén + {jc.SMOOTH_KINDS[s_kind].lower()} {s_k}×{s_k}")
        z = st.columns(3)
        z[0].image(zoom(ref.arr, box), caption="Gốc (phóng to)")
        z[1].image(zoom(dec_arr, box), caption="Nén (phóng to)")
        z[2].image(zoom(sm, box), caption="Nén + lọc (phóng to)")
        st.dataframe(compare_metrics(base, fm), width="stretch")
        if base["psnr"] is not None and fm["psnr"] is not None:
            dp = fm["psnr"] - base["psnr"]
            (st.success if dp > 0 else st.warning)(
                f"PSNR {'tăng' if dp > 0 else 'giảm'} {fmt(abs(dp), 2)} dB sau khi lọc. "
                + ("Lọc đã khử bớt nhiễu khối/nhiễu vòng nhiều hơn phần chi tiết bị làm mờ."
                   if dp > 0 else
                   "Ở mức nén này sai số do lọc làm mờ chi tiết lớn hơn phần nhiễu được khử."))

        st.markdown("**Lọc có giúp ích ở mọi mức nén không?** Quét PSNR trước và sau lọc theo quality.")
        if st.button("Chạy quét với bộ lọc đang chọn", key="fsweep_btn"):
            st.session_state["fsweep"] = run_filter_sweep(
                image_bytes, grayscale, tuple(SWEEP_Q), s_kind, s_k, s_sigma, float(s_sc))
        fdf = st.session_state.get("fsweep")
        if fdf is not None:
            g = st.columns(2)
            for col, (a, b, yl, t) in zip(g, [
                ("PSNR_nen", "PSNR_sau_loc", "PSNR (dB)", "PSNR trước / sau lọc"),
                ("chi_so_khoi_nen", "chi_so_khoi_sau_loc", "Chỉ số khối", "Nhiễu khối trước / sau lọc"),
            ]):
                fig, ax = plt.subplots(figsize=(6, 3.4))
                x = fdf["quality"].astype(str)
                ax.plot(x, fdf[a], marker="o", color=GREY, lw=2, label="Ảnh nén")
                ax.plot(x, fdf[b], marker="o", color=TEAL, lw=2, label="Nén + lọc")
                ax.set_xlabel("quality (trái: nén nhẹ → phải: nén mạnh)"); ax.set_ylabel(yl)
                ax.set_title(t, color=INK); ax.legend(frameon=False)
                ax.grid(axis="y", color="#E2E6EC"); ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout(); col.pyplot(fig)
            st.dataframe(fdf, width="stretch")
            st.download_button("Tải bảng (CSV)", fdf.to_csv(index=False).encode("utf-8-sig"),
                               file_name="loc_lam_muot_theo_quality.csv", mime="text/csv")

    # ---- 2. Làm sắc nét -----------------------------------------------------------
    with ftabs[1]:
        c = st.columns(3)
        h_kind = c[0].selectbox("Bộ lọc", list(jc.SHARPEN_KINDS), format_func=jc.SHARPEN_KINDS.get, key="h_kind")
        h_amt = c[1].slider("Cường độ", 0.1, 3.0, 1.0, 0.1, key="h_amt")
        h_sigma = c[2].slider("σ (unsharp)", 0.5, 3.0, 1.0, 0.1, key="h_sigma", disabled=h_kind != "unsharp")
        sh = jc.sharpen_filter(dec_arr, h_kind, h_amt, h_sigma)
        fh = jc.quality_vs_reference(ref, sh)
        i1, i2 = st.columns(2)
        i1.image(dec_img, caption="Ảnh nén")
        i2.image(sh, caption=f"Ảnh nén + {jc.SHARPEN_KINDS[h_kind]} (cường độ {h_amt:g})")
        z = st.columns(3)
        z[0].image(zoom(ref.arr, box), caption="Gốc (phóng to)")
        z[1].image(zoom(dec_arr, box), caption="Nén (phóng to)")
        z[2].image(zoom(sh, box), caption="Nén + làm sắc (phóng to)")
        st.dataframe(compare_metrics(base, fh), width="stretch")
        st.image(jc.edge_overlay(ref.gray, fh["survived"], fh["lost"], fh["spurious"]),
                 caption="Biên sau làm sắc nét · Trắng: còn giữ · Cam: vẫn bị mất · Xanh: biên giả")
        st.caption("Làm sắc nét khuếch đại tần số cao: biên mờ rõ lại, nhưng nhiễu khối và nhiễu vòng "
                   "cũng bị khuếch đại (biên giả và chỉ số khối tăng). Chi tiết đã bị lượng tử hóa về 0 "
                   "thì không khôi phục được.")

    # ---- 3. Cân bằng histogram ----------------------------------------------------
    with ftabs[2]:
        c = st.columns(3)
        e_method = c[0].radio("Phương pháp", ["global", "clahe"], horizontal=True, key="e_m",
                              format_func=lambda m: "Toàn cục" if m == "global" else "CLAHE (thích nghi)")
        e_clip = c[1].slider("Giới hạn tương phản (CLAHE)", 1.0, 8.0, 2.0, 0.5, key="e_clip",
                             disabled=e_method != "clahe")
        e_tile = c[2].select_slider("Số ô lưới (CLAHE)", [4, 8, 16], 8, key="e_tile",
                                    disabled=e_method != "clahe")
        eq0 = jc.equalize(ref.arr, e_method, e_clip, e_tile)
        eq1 = jc.equalize(dec_arr, e_method, e_clip, e_tile)
        i = st.columns(2)
        i[0].image(dec_img, caption="Ảnh nén (trước cân bằng)")
        i[1].image(eq1, caption="Ảnh nén sau cân bằng histogram")

        g_dec, g_eq = jc.to_gray(dec_arr), jc.to_gray(eq1)
        h_dec, h_eq = jc.hist_gray(g_dec), jc.hist_gray(g_eq)
        g = st.columns(2)
        for col, h, t, colr in [(g[0], h_dec, "Trước cân bằng", GREY), (g[1], h_eq, "Sau cân bằng", TEAL)]:
            fig, ax = plt.subplots(figsize=(6, 3.4))
            ax.bar(np.arange(256), h, width=1.0, color=colr)
            ax.set_xlabel("Mức xám"); ax.set_ylabel("Số điểm ảnh"); ax.set_xlim(0, 255)
            ax2 = ax.twinx()
            ax2.plot(np.arange(256), jc.cdf(h), color=ORANGE, lw=2)
            ax2.set_ylim(0, 1.02); ax2.set_ylabel("Hàm phân phối tích lũy (CDF)", color=ORANGE)
            ax.set_title(f"Histogram ảnh nén – {t}", color=INK)
            ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
            fig.tight_layout(); col.pyplot(fig)

        st.markdown("**Cân bằng histogram làm lộ rõ nhiễu nén** (phóng to vùng nhiều biên):")
        z = st.columns(4)
        z[0].image(zoom(ref.arr, box, 288), caption="Gốc")
        z[1].image(zoom(dec_arr, box, 288), caption="Nén")
        z[2].image(zoom(eq0, box, 288), caption="Gốc + cân bằng")
        z[3].image(zoom(eq1, box, 288), caption="Nén + cân bằng")
        m_before = jc.mse(ref.arr, dec_arr)
        m_after = jc.mse(eq0, eq1)
        st.dataframe(pd.DataFrame({
            "Chỉ số": ["Số mức xám xuất hiện", "Độ lệch chuẩn mức xám (độ tương phản)",
                       "Chỉ số khối", "MSE giữa ảnh gốc và ảnh nén"],
            "Trước cân bằng": [str(int((h_dec > 0).sum())), fmt(float(g_dec.std()), 2),
                               fmt(jc.blockiness(g_dec), 3), fmt(m_before, 2)],
            "Sau cân bằng": [str(int((h_eq > 0).sum())), fmt(float(g_eq.std()), 2),
                             fmt(jc.blockiness(g_eq), 3), fmt(m_after, 2) + " (cùng cân bằng cả hai)"],
        }).set_index("Chỉ số"), width="stretch")
        st.caption("Cân bằng histogram giãn các mức xám ra toàn dải 0–255 nên tăng tương phản; "
                   "vì vậy sai số do lượng tử hóa (nhiễu khối, phân dải ở vùng mượt) cũng bị kéo giãn "
                   "và dễ thấy hơn. Histogram sau cân bằng có nhiều 'răng lược' do số mức xám không tăng.")

# --- Tab 7 -------------------------------------------------------------------
with tabs[6]:
    st.markdown("Nén cùng ảnh ở nhiều mức quality để vẽ đường cong. Bấm nút để chạy (mất vài giây).")
    qs_txt = st.text_input("Danh sách quality", ", ".join(map(str, SWEEP_Q)))
    if st.button("Chạy khảo sát", type="primary"):
        try:
            qs = tuple(sorted({int(t) for t in qs_txt.replace(";", ",").split(",") if t.strip()}, reverse=True))
            qs = tuple(q for q in qs if 1 <= q <= 100)
        except ValueError:
            st.error("Danh sách quality phải là các số nguyên 1–100, cách nhau bằng dấu phẩy.")
            qs = ()
        if qs:
            st.session_state["sweep"] = run_sweep(image_bytes, grayscale, qs)
    df = st.session_state.get("sweep")
    if df is not None:
        st.dataframe(df)
        st.download_button("Tải bảng số liệu (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="ket_qua_khao_sat.csv", mime="text/csv")
        g = st.columns(2)
        g[0].pyplot(line_fig(df, "CR", "CR (lần)", TEAL, "Tỷ lệ nén theo quality"))
        g[1].pyplot(line_fig(df, "PSNR_dB", "PSNR (dB)", ORANGE, "PSNR theo quality"))
        g = st.columns(2)
        g[0].pyplot(line_fig(df, "he_so_AC_bang_0_%", "%", BLUE, "Tỷ lệ hệ số AC bị làm tròn về 0"))
        g[1].pyplot(line_fig(df, "bien_giu_lai_%", "%", INK, "Tỷ lệ biên gốc còn giữ"))
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(df["bpp"], df["PSNR_dB"], marker="o", color=ORANGE)
        for b, p, q in zip(df["bpp"], df["PSNR_dB"], df["quality"]):
            ax.annotate(str(q), (b, p), textcoords="offset points", xytext=(4, -10), fontsize=8)
        ax.set_xlabel("bpp (bit / điểm ảnh)"); ax.set_ylabel("PSNR (dB)")
        ax.set_title("Đường tốc độ – méo (số trên điểm = quality)", color=INK)
        ax.grid(color="#E2E6EC"); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
        g = st.columns(2)
        g[0].pyplot(fig)

# --- Tab 8 -------------------------------------------------------------------
with tabs[7]:
    st.latex(r"F(u,v)=\tfrac14 C(u)C(v)\sum_{x=0}^{7}\sum_{y=0}^{7}f(x,y)\cos\tfrac{(2x+1)u\pi}{16}\cos\tfrac{(2y+1)v\pi}{16}")
    st.latex(r"F_q(u,v)=\mathrm{round}\!\left(\frac{F(u,v)}{Q(u,v)}\right),\qquad F'(u,v)=F_q(u,v)\,Q(u,v)")
    st.latex(r"S=\begin{cases}5000/q & q<50\\ 200-2q & q\ge 50\end{cases},\qquad Q_q=\left\lfloor\frac{Q_{50}\,S+50}{100}\right\rfloor")
    st.latex(r"CR=\frac{B_{raw}}{B_{JPEG}},\qquad bpp=\frac{8\,B_{JPEG}}{W\,H}")
    st.latex(r"MSE=\frac{1}{MN}\sum_{i,j}\left[I(i,j)-K(i,j)\right]^2,\qquad PSNR=10\log_{10}\frac{255^2}{MSE}")
    st.latex(r"Recall=\frac{|E_0\cap E_1|}{|E_0|},\qquad Precision=\frac{|E_0\cap E_1|}{|E_1|}")
