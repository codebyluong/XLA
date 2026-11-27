"""
khao_sat.py - Quét nhiều mức quality, xuất bảng số liệu và biểu đồ (không cần giao diện).

Ví dụ:
    python khao_sat.py                          # dùng mọi ảnh trong thư mục samples/
    python khao_sat.py --anh samples/coffee.png --ra ketqua
    python khao_sat.py --che-do flat --gia-tri 1 4 8 16 32 64 128   # bước đều k
    python khao_sat.py --loc gauss trungvi unsharp canbang          # chỉ chạy vài bộ lọc
    python khao_sat.py --khong-loc                                  # bỏ phần lọc ảnh
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import jpeg_core as jc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_Q = [100, 95, 90, 80, 75, 70, 60, 50, 40, 30, 25, 20, 10, 5, 3]
COLS = [
    ("value", "gia_tri"), ("size_bytes", "dung_luong_byte"), ("cr", "CR"), ("bpp", "bpp"),
    ("mse", "MSE"), ("psnr", "PSNR_dB"), ("ssim", "SSIM"), ("zero_ac", "ty_le_AC_bang_0"),
    ("edge_recall", "recall_bien"), ("edge_precision", "precision_bien"),
    ("mse_edge", "MSE_vung_bien"), ("mse_flat", "MSE_vung_phang"), ("blockiness", "chi_so_khoi"),
    ("sharp_ratio", "ty_so_do_sac_net"),
]

# Bộ lọc áp lên ảnh đã giải nén: tên -> (mô tả, loại, hàm(arr, cỡ cửa sổ))
FILTERS = {
    "trungbinh": ("Trung bình", "muot", lambda a, k: jc.smooth_filter(a, "mean", k)),
    "gauss": ("Gauss", "muot", lambda a, k: jc.smooth_filter(a, "gaussian", k, 1.0)),
    "trungvi": ("Trung vị", "muot", lambda a, k: jc.smooth_filter(a, "median", k)),
    "songphuong": ("Song phương", "muot", lambda a, k: jc.smooth_filter(a, "bilateral", max(k, 5), 1.0, 30)),
    "laplacian": ("Laplacian", "sac", lambda a, k: jc.sharpen_filter(a, "laplacian", 1.0)),
    "unsharp": ("Unsharp mask", "sac", lambda a, k: jc.sharpen_filter(a, "unsharp", 1.0, 1.0)),
    "canbang": ("Cân bằng HE", "hist", lambda a, k: jc.equalize(a, "global")),
    "clahe": ("CLAHE", "hist", lambda a, k: jc.equalize(a, "clahe", 2.0, 8)),
}
FILTER_COLORS = ["#2A9D8F", "#3D6FB6", "#E8833A", "#9B5DE5", "#C0392B", "#D4A017", "#1B2A41", "#5C946E"]
FILTER_COLS = ["gia_tri", "bo_loc", "loai", "tham_chieu", "MSE", "PSNR_dB", "SSIM", "chi_so_khoi",
               "recall_bien", "bien_gia", "ty_so_do_sac_net", "so_muc_xam", "do_lech_chuan_xam"]
TEXT_COLS = ("gia_tri", "bo_loc", "loai", "tham_chieu", "so_muc_xam")


def _r(x, nd=4):
    return "" if x is None else round(float(x), nd)


def survey_filters(ref, mode, values, out, name, filters, ksize):
    """Lọc ảnh nén ở từng mức, đo lại chất lượng; xuất CSV + biểu đồ + histogram cân bằng."""
    rows, decs = [], {}
    eq_ref = {f: jc.equalize(ref.arr, "global" if f == "canbang" else "clahe", 2.0, 8)
              for f in filters if FILTERS[f][1] == "hist"}
    for v in values:
        _, dec = jc.encode_jpeg(ref.img, mode, v)
        a = np.asarray(dec)
        decs[v] = a
        for f in ["khong_loc"] + filters:
            out_arr = a if f == "khong_loc" else FILTERS[f][2](a, ksize)
            kind = "-" if f == "khong_loc" else FILTERS[f][1]
            g = jc.to_gray(out_arr)
            h = jc.hist_gray(g)
            if kind == "hist":
                # so với ảnh gốc được cân bằng cùng cách -> chỉ còn sai số do nén (đã bị khuếch đại)
                m = jc.mse(eq_ref[f], out_arr)
                row = dict(MSE=m, PSNR_dB=jc.psnr_from_mse(m), SSIM=jc.safe_ssim(eq_ref[f], out_arr),
                           tham_chieu="goc_cung_can_bang", chi_so_khoi=jc.blockiness(g))
            else:
                q = jc.quality_vs_reference(ref, out_arr)
                row = dict(MSE=q["mse"], PSNR_dB=q["psnr"], SSIM=q["ssim"], tham_chieu="goc",
                           chi_so_khoi=q["blockiness"], recall_bien=q["edge_recall"],
                           bien_gia=1 - q["edge_precision"], ty_so_do_sac_net=q["sharp_ratio"])
            row.update(gia_tri=v, bo_loc=f, loai=kind, so_muc_xam=int((h > 0).sum()),
                       do_lech_chuan_xam=float(g.std()))
            rows.append(row)

    # ---- bảng CSV ----
    with open(os.path.join(out, f"ket_qua_loc_{mode}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(FILTER_COLS)
        for r in rows:
            w.writerow([r.get(c, "") if c in TEXT_COLS else _r(r.get(c)) for c in FILTER_COLS])

    def get(f, v, k):
        return next(r.get(k) for r in rows if r["bo_loc"] == f and r["gia_tri"] == v)

    # ---- in PSNR ra màn hình ----
    print(f"\n  PSNR (dB) sau lọc, cỡ cửa sổ {ksize} (cân bằng histogram: so với gốc cùng cân bằng)")
    hdr = ["Không lọc"] + [FILTERS[f][0] for f in filters]
    print(f"  {'giá trị':>8} " + " ".join(f"{h[:12]:>12}" for h in hdr))
    for v in values:
        cells = []
        for f in ["khong_loc"] + filters:
            p = get(f, v, "PSNR_dB")
            cells.append(f"{'inf' if p is None else format(p, '.2f'):>12}")
        print(f"  {v:>8} " + " ".join(cells))

    xl = "quality" if mode == "quality" else "bước đều k"
    x = [str(v) for v in values]

    # ---- biểu đồ so sánh bộ lọc làm mượt + làm sắc ----
    sp = [f for f in filters if FILTERS[f][1] != "hist"]
    if sp:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
        specs = [(axes[0, 0], "PSNR_dB", 1, "PSNR (dB)", "PSNR so với ảnh gốc"),
                 (axes[0, 1], "chi_so_khoi", 1, "chỉ số", "Chỉ số khối (gần 1 = ít nhiễu khối)"),
                 (axes[1, 0], "bien_gia", 100, "%", "Biên giả (1 − Precision)"),
                 (axes[1, 1], "ty_so_do_sac_net", 1, "lần", "Độ sắc nét (gradient / gốc)")]
        for ax, key, mul, yl, t in specs:
            for i, f in enumerate(["khong_loc"] + sp):
                y = [np.nan if get(f, v, key) is None else get(f, v, key) * mul for v in values]
                if f == "khong_loc":
                    ax.plot(x, y, marker="o", ms=4, lw=2.8, color="#8A94A6", label="Không lọc")
                else:
                    ax.plot(x, y, marker="o", ms=4, lw=1.6, color=FILTER_COLORS[(i - 1) % len(FILTER_COLORS)],
                            ls="--" if FILTERS[f][1] == "sac" else "-", label=FILTERS[f][0])
            ax.set_title(t); ax.set_xlabel(xl); ax.set_ylabel(yl)
            ax.grid(axis="y", color="#E2E6EC"); ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
        fig.suptitle(f"Ảnh {name}: lọc ảnh sau giải nén (nét liền: làm mượt, nét đứt: làm sắc)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"bieu_do_loc_{mode}.png"), dpi=150)
        plt.close(fig)

    # ---- histogram + CDF trước/sau cân bằng ở 3 mức nén (nhẹ, vừa, mạnh) ----
    he = [f for f in filters if FILTERS[f][1] == "hist"]
    if he:
        picks = [values[0], values[len(values) // 2], values[-1]]
        fig, axes = plt.subplots(1 + len(he), 3, figsize=(15, 3.3 * (1 + len(he))), squeeze=False)
        for j, v in enumerate(picks):
            for i, f in enumerate([None] + he):
                g = jc.to_gray(decs[v] if f is None else FILTERS[f][2](decs[v], ksize))
                h = jc.hist_gray(g)
                ax = axes[i, j]
                ax.bar(np.arange(256), h, width=1.0, color="#8A94A6" if f is None else "#2A9D8F")
                ax.set_xlim(0, 255); ax.spines[["top"]].set_visible(False)
                ax2 = ax.twinx()
                ax2.plot(np.arange(256), jc.cdf(h), color="#E8833A", lw=1.8)
                ax2.set_ylim(0, 1.02); ax2.spines[["top"]].set_visible(False)
                ten = "Ảnh nén" if f is None else f"Sau {FILTERS[f][0]}"
                ax.set_title(f"{xl} {v} – {ten} ({int((h > 0).sum())} mức xám)", fontsize=10)
                if j == 0:
                    ax.set_ylabel("Số điểm ảnh")
                if j == 2:
                    ax2.set_ylabel("CDF", color="#E8833A")
                if i == len(he):
                    ax.set_xlabel("Mức xám")
        fig.suptitle(f"Ảnh {name}: histogram và CDF trước/sau cân bằng (nén nhẹ → nén mạnh)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"histogram_can_bang_{mode}.png"), dpi=150)
        plt.close(fig)

    saved = [f"ket_qua_loc_{mode}.csv"] + ([f"bieu_do_loc_{mode}.png"] if sp else []) \
        + ([f"histogram_can_bang_{mode}.png"] if he else [])
    print("  Đã lưu: " + ", ".join(saved))


def survey(path, mode, values, outdir, grayscale, filters=(), ksize=3):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(outdir, name)
    os.makedirs(out, exist_ok=True)
    ref = jc.Reference(Image.open(path), grayscale=grayscale)
    rows = []
    print(f"\n== {name} ({ref.w}x{ref.h}, gốc {ref.raw_bytes / 1024:.1f} KB) ==")
    print(f"{'giá trị':>8} {'KB':>8} {'CR':>7} {'MSE':>9} {'PSNR':>7} {'SSIM':>7} {'AC=0%':>6} {'biên%':>6}")
    for v in values:
        r = ref.evaluate(mode, v, arrays=True)
        rows.append(r)
        r["_arrays"]["dec"].save(os.path.join(out, f"{mode}_{v:03d}.png"))
        ps = "inf" if r["psnr"] is None else f"{r['psnr']:.2f}"
        ss = "-" if r["ssim"] is None else f"{r['ssim']:.4f}"
        print(f"{v:>8} {r['size_bytes'] / 1024:>8.1f} {r['cr']:>7.2f} {r['mse']:>9.2f} {ps:>7} {ss:>7} "
              f"{r['zero_ac'] * 100:>6.1f} {r['edge_recall'] * 100:>6.1f}")
        r.pop("_arrays")

    csv_path = os.path.join(out, f"ket_qua_{mode}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([c for _, c in COLS])
        for r in rows:
            w.writerow(["" if r[k] is None else (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k, _ in COLS])

    xl = "quality" if mode == "quality" else "bước đều k"
    x = [str(r["value"]) for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    specs = [
        (axes[0, 0], [r["cr"] for r in rows], "CR (lần)", "Tỷ lệ nén", "#2A9D8F"),
        (axes[0, 1], [r["psnr"] if r["psnr"] is not None else np.nan for r in rows], "PSNR (dB)", "PSNR", "#E8833A"),
        (axes[1, 0], [r["zero_ac"] * 100 for r in rows], "%", "Hệ số AC bị làm tròn về 0", "#3D6FB6"),
        (axes[1, 1], [r["edge_recall"] * 100 for r in rows], "%", "Biên gốc còn giữ (Recall)", "#1B2A41"),
    ]
    for ax, y, yl, t, col in specs:
        ax.plot(x, y, marker="o", color=col, lw=2)
        ax.set_title(t); ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.grid(axis="y", color="#E2E6EC"); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Ảnh {name}: ảnh hưởng của lượng tử hóa")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"bieu_do_{mode}.png"), dpi=150)
    plt.close(fig)
    print(f"Đã lưu: {csv_path}, bieu_do_{mode}.png và ảnh nén trong {out}")
    if filters:
        survey_filters(ref, mode, values, out, name, list(filters), ksize)


def main():
    p = argparse.ArgumentParser(description="Khảo sát ảnh hưởng của lượng tử hóa đến nén JPEG")
    p.add_argument("--anh", nargs="*", help="Đường dẫn ảnh; bỏ trống = mọi ảnh trong samples/")
    p.add_argument("--che-do", choices=["quality", "flat"], default="quality")
    p.add_argument("--gia-tri", nargs="*", type=int, help="Các mức quality (hoặc bước k)")
    p.add_argument("--ra", default=os.path.join(HERE, "ketqua"), help="Thư mục kết quả")
    p.add_argument("--xam", action="store_true", help="Chuyển ảnh sang xám")
    p.add_argument("--loc", nargs="*", choices=list(FILTERS), default=list(FILTERS),
                   help="Bộ lọc áp lên ảnh nén (mặc định: tất cả)")
    p.add_argument("--co-loc", type=int, default=3, help="Cỡ cửa sổ lọc làm mượt (số lẻ, mặc định 3)")
    p.add_argument("--khong-loc", action="store_true", help="Bỏ qua phần lọc ảnh")
    a = p.parse_args()
    paths = a.anh or [os.path.join(HERE, "samples", f) for f in sorted(os.listdir(os.path.join(HERE, "samples")))
                      if f.lower().endswith((".png", ".bmp", ".tif", ".tiff"))]
    values = a.gia_tri or (DEFAULT_Q if a.che_do == "quality" else [1, 2, 4, 8, 16, 32, 64, 128, 255])
    for path in paths:
        survey(path, a.che_do, values, a.ra, a.xam, [] if a.khong_loc else a.loc, a.co_loc)


if __name__ == "__main__":
    main()
