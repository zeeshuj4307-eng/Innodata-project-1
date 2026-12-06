"""
FinAudit-VTF :: renderer
========================
Two-stage raster pipeline.

1. matplotlib lays the document out in absolute pixel coordinates (1 pt unit == DPI/72 px)
   so dense multi-column tables and thermal receipts both stay legible.
2. Pillow degrades the clean page into a *scan*: sub-degree tilt + corner loss, paper
   mottle, sensor grain, optical blur, contrast crush, thermal fade and vignette.

The degradation is seeded, recorded in `task["render"]`, and reproducible.
"""

from __future__ import annotations

import io
import math
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image, ImageEnhance, ImageFilter  # noqa: E402

from core import Document, fmt_money, fmt_pct  # noqa: E402

DPI = 150
PT = DPI / 72.0          # px per point
SANS = "DejaVu Sans"
MONO = "DejaVu Sans Mono"
INK = "#16181c"
MUTED = "#5d6470"
RULE = "#9aa1ad"
BAND = "#f2f3ef"
PAPER = (252, 251, 247)
THERMAL_PAPER = (247, 244, 236)


def _fs(size_px: float) -> float:
    return size_px / PT


def _canvas(w: int, h: int, paper) -> Tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)          # y grows downwards, like a page
    ax.set_facecolor(tuple(c / 255 for c in paper))
    ax.axis("off")
    fig.patch.set_facecolor(tuple(c / 255 for c in paper))
    return fig, ax


def _t(ax, x, y, s, size=15, color=INK, weight="normal", ha="left", family=SANS,
       va="center", alpha=1.0, style="normal"):
    ax.text(x, y, str(s), fontsize=_fs(size), color=color, fontweight=weight,
            ha=ha, va=va, family=family, alpha=alpha, style=style)


def _rule(ax, x0, x1, y, color=RULE, lw=1.1, style="-"):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, linestyle=style,
            solid_capstyle="butt", zorder=3)


# --------------------------------------------------------------------------- #
# business invoice
# --------------------------------------------------------------------------- #

INV_W = 1000
COLS = {  # right edge of each numeric column
    "idx": 74, "desc": 96, "qty": 616, "rate": 706, "disc": 784,
    "gross": 866, "net": 936,
}


def _draw_invoice(doc: Document, H: int) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = _canvas(INV_W, H, PAPER)
    cur = doc.currency
    M = lambda c: fmt_money(c, cur)
    m = doc.merchant
    L, R = 62, 938

    # ---- masthead -----------------------------------------------------------
    _t(ax, L, 66, m["name"], 21, INK, "bold")
    _t(ax, L, 96, m["addr"][0], 14, MUTED)
    _t(ax, L, 116, m["addr"][1], 14, MUTED)
    _t(ax, L, 136, m["taxid"], 13.5, MUTED, family=MONO)
    _t(ax, R, 62, "TAX INVOICE" if cur != "EUR" else "FACTURE", 22, INK, "bold", ha="right")
    _t(ax, R, 94, f"No. {doc.invoice_no}", 14, INK, family=MONO, ha="right")
    _t(ax, R, 114, f"Date  {doc.date}", 13.5, MUTED, family=MONO, ha="right")
    _t(ax, R, 134, f"Time  {doc.time}", 13.5, MUTED, family=MONO, ha="right")
    _rule(ax, L, R, 158, INK, 2.0)
    _rule(ax, L, R, 162, INK, 0.6)

    # ---- parties ------------------------------------------------------------
    _t(ax, L, 186, "BILL TO", 12, MUTED, "bold")
    _t(ax, L, 208, "Cascade Retail Group Ltd.", 15, INK, "bold")
    _t(ax, L, 228, "Unit 14, Brookfield Estate", 13.5, MUTED)
    _t(ax, L, 246, "Leeds LS11 5QR", 13.5, MUTED)

    _t(ax, 560, 186, "PAYMENT TERMS", 12, MUTED, "bold")
    _t(ax, 560, 208, "Net 30 from invoice date", 13.5, INK)
    _t(ax, 560, 228, "Bank transfer / ACH", 13.5, MUTED)
    _t(ax, 560, 246, f"Currency {cur}", 13.5, MUTED, family=MONO)

    # ---- table header -------------------------------------------------------
    hy = 282
    ax.add_patch(Rectangle((L, hy - 16), R - L, 32, color=BAND, lw=0))
    _t(ax, COLS["idx"], hy, "#", 12.5, MUTED, "bold", ha="right")
    _t(ax, COLS["desc"], hy, "DESCRIPTION", 12.5, MUTED, "bold")
    _t(ax, COLS["qty"], hy, "QTY", 12.5, MUTED, "bold", ha="right")
    _t(ax, COLS["rate"], hy, "RATE", 12.5, MUTED, "bold", ha="right")
    _t(ax, COLS["disc"], hy, "DISC", 12.5, MUTED, "bold", ha="right")
    _t(ax, COLS["gross"], hy, "GROSS", 12.5, MUTED, "bold", ha="right")
    _t(ax, COLS["net"], hy, "NET", 12.5, MUTED, "bold", ha="right")
    _rule(ax, L, R, hy + 17, INK, 1.0)

    # ---- rows ---------------------------------------------------------------
    y = hy + 38
    step = 27 if len(doc.items) > 11 else 30
    for it in doc.items:
        if it.idx % 2 == 1:
            ax.add_patch(Rectangle((L, y - step / 2 + 1), R - L, step - 2,
                                   color="#f7f7f3", lw=0))
        _t(ax, COLS["idx"], y, f"{it.idx:02d}", 13, MUTED, family=MONO, ha="right")
        _t(ax, COLS["desc"], y, it.desc[:44], 13.5, INK)
        _t(ax, COLS["qty"], y, it.qty, 13, INK, family=MONO, ha="right")
        _t(ax, COLS["rate"], y, f"{it.unit_cents / 100:,.2f}", 13, INK, family=MONO, ha="right")
        _t(ax, COLS["disc"], y, fmt_pct(it.disc_bp) if it.disc_bp else "-", 12.5,
           MUTED if not it.disc_bp else INK, family=MONO, ha="right")
        _t(ax, COLS["gross"], y, f"{it.gross_cents / 100:,.2f}", 13, MUTED, family=MONO, ha="right")
        _t(ax, COLS["net"], y, f"{it.net_cents / 100:,.2f}", 13, INK, family=MONO, ha="right")
        y += step
    _rule(ax, L, R, y - step / 2 + 12, RULE, 0.9)

    # ---- totals -------------------------------------------------------------
    ty = y + 22
    lx, vx = 812, R
    _t(ax, 96, ty, "Subtotal, discounts and tax are computed on net line amounts.",
       12.5, MUTED, style="italic")
    rows = [
        ("SUBTOTAL", M(doc.subtotal_cents), False),
        ("LESS DISCOUNT", f"-{M(doc.discount_cents)}", False),
        ("TAXABLE VALUE", M(doc.taxable_cents), False),
    ]
    if doc.currency == "INR":
        rows.append((f"CGST {fmt_pct(doc.tax_bp // 2)}", M(doc.cgst_cents), False))
        rows.append((f"SGST {fmt_pct(doc.tax_bp - doc.tax_bp // 2)}", M(doc.sgst_cents), False))
    else:
        rows.append((f"{doc.tax_label} {fmt_pct(doc.tax_bp)}", M(doc.tax_cents), False))
    for label, value, bold in rows:
        _t(ax, lx, ty, label, 12.5, MUTED, ha="right")
        _t(ax, vx, ty, value, 13.5, INK, family=MONO, ha="right", weight="bold" if bold else "normal")
        ty += 23

    ty += 6
    _rule(ax, 640, R, ty - 16, INK, 1.2)
    _t(ax, lx, ty, "TOTAL PAYABLE", 13, INK, "bold", ha="right")
    _t(ax, vx, ty, M(doc.total_cents), 17, INK, "bold", family=MONO, ha="right")
    ty += 16
    _rule(ax, 640, R, ty, INK, 2.2)

    # ---- footer -------------------------------------------------------------
    fy = max(ty + 40, H - 132)
    _t(ax, L, fy, "Authorised signature", 12, MUTED)
    _rule(ax, L, 300, fy + 34, RULE, 1.0)
    _t(ax, L, fy + 54, "For " + doc.merchant["name"].title(), 12, MUTED, style="italic")
    _t(ax, 470, fy + 54, "Computer generated document. No signature physically required.",
       11.5, MUTED, style="italic")
    _barcode(ax, R - 210, fy - 22, 210, 44, doc.seed)
    _t(ax, R, fy + 34, f"REF {doc.invoice_no}|{doc.seed:05d}", 10.5, MUTED,
       family=MONO, ha="right")
    return fig, ax


def _barcode(ax, x0, y0, w, h, seed):
    rs = np.random.default_rng(seed + 7)
    x = x0
    while x < x0 + w - 2:
        bw = float(rs.choice([1.0, 1.5, 2.5, 3.5]))
        if rs.random() > 0.32:
            ax.add_patch(Rectangle((x, y0), bw, h, color="#1b1d21", lw=0))
        x += bw + float(rs.choice([1.0, 2.0, 3.0]))


# --------------------------------------------------------------------------- #
# thermal receipt
# --------------------------------------------------------------------------- #

RC_W = 440


def _draw_receipt(doc: Document, H: int) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = _canvas(RC_W, H, THERMAL_PAPER)
    cur = doc.currency
    M = lambda c: fmt_money(c, cur)
    L, R = 34, 406
    ink = "#2b2b2f"
    soft = "#55555c"

    _t(ax, RC_W / 2, 46, doc.merchant["name"], 17, ink, "bold", ha="center", family=MONO)
    _t(ax, RC_W / 2, 66, doc.merchant["addr"][0], 12, soft, ha="center", family=MONO)
    _t(ax, RC_W / 2, 84, doc.merchant["addr"][1], 12, soft, ha="center", family=MONO)
    _t(ax, RC_W / 2, 102, doc.merchant["taxid"], 11, soft, ha="center", family=MONO)
    _rule(ax, L, R, 118, soft, 0.9, "dashed")

    _t(ax, L, 136, f"{doc.date}  {doc.time}", 11.5, soft, family=MONO)
    _t(ax, R, 136, f"#{doc.invoice_no}", 11.5, soft, family=MONO, ha="right")
    _rule(ax, L, R, 150, soft, 0.9, "dashed")

    _t(ax, L, 168, "ITEM", 11.5, soft, "bold", family=MONO)
    _t(ax, 268, 168, "QTY", 11.5, soft, "bold", family=MONO, ha="right")
    _t(ax, R, 168, "AMOUNT", 11.5, soft, "bold", family=MONO, ha="right")

    y = 192
    for it in doc.items:
        name = it.desc if len(it.desc) <= 26 else it.desc[:25] + "."
        _t(ax, L, y, name, 12, ink, family=MONO)
        _t(ax, 268, y, it.qty, 12, ink, family=MONO, ha="right")
        _t(ax, R, y, f"{it.net_cents / 100:,.2f}", 12, ink, family=MONO, ha="right")
        y += 17
        unit = f"  @ {it.unit_cents / 100:,.2f}"
        if it.disc_bp:
            unit += f"  -{fmt_pct(it.disc_bp)}"
        _t(ax, L, y, unit, 10.5, soft, family=MONO)
        y += 22

    _rule(ax, L, R, y - 4, soft, 0.9, "dashed")
    y += 18

    def line(label, value, bold=False, size=12.5):
        nonlocal y
        _t(ax, L, y, label, size, ink if bold else soft, "bold" if bold else "normal", family=MONO)
        _t(ax, R, y, value, size, ink, "bold" if bold else "normal", family=MONO, ha="right")
        y += 21

    line("SUBTOTAL", f"{doc.subtotal_cents / 100:,.2f}")
    if doc.discount_cents:
        line(f"DISCOUNT", f"-{doc.discount_cents / 100:,.2f}")
        line("NET", f"{doc.taxable_cents / 100:,.2f}")
    if doc.currency == "INR":
        line(f"CGST {fmt_pct(doc.tax_bp // 2)}", f"{doc.cgst_cents / 100:,.2f}")
        line(f"SGST {fmt_pct(doc.tax_bp - doc.tax_bp // 2)}", f"{doc.sgst_cents / 100:,.2f}")
    else:
        line(f"{doc.tax_label} {fmt_pct(doc.tax_bp)}", f"{doc.tax_cents / 100:,.2f}")
    _rule(ax, L, R, y - 8, soft, 1.2)
    y += 8
    line("TOTAL", M(doc.total_cents), bold=True, size=15)
    line("CASH TENDERED", f"{doc.tendered_cents / 100:,.2f}")
    line("CHANGE", f"{doc.change_cents / 100:,.2f}", bold=True)

    y += 10
    _rule(ax, L, R, y, soft, 0.9, "dashed")
    y += 20
    _t(ax, RC_W / 2, y, "THANK YOU FOR YOUR VISIT", 11.5, soft, ha="center", family=MONO)
    y += 18
    _t(ax, RC_W / 2, y, f"VISA ****{4200 + doc.seed % 800:04d}  APPROVED", 11, soft,
       ha="center", family=MONO)
    y += 26
    _barcode(ax, 96, y, 248, 48, doc.seed)
    y += 58
    _t(ax, RC_W / 2, y, f"{doc.invoice_no}-{doc.seed}", 10.5, soft, ha="center", family=MONO)
    return fig, ax


# --------------------------------------------------------------------------- #
# scan degradation
# --------------------------------------------------------------------------- #

def _post_process(img: Image.Image, doc: Document, rng) -> Image.Image:
    r = doc.render
    W, H = img.size
    paper = THERMAL_PAPER if doc.doc_type == "receipt" else PAPER

    # 1. tilt the sheet, then centre-crop back to page size (corner ink loss)
    angle = float(r.get("tilt_deg", 0.0))
    if abs(angle) > 1e-6:
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=paper)
        left = (img.width - W) // 2
        top = (img.height - H) // 2
        img = img.crop((left, top, left + W, top + H))

    arr = np.asarray(img).astype(np.float32)

    # 2. paper mottle: low-frequency multiplicative texture
    gh, gw = max(2, H // 34), max(2, W // 34)
    low = rng.normal(0, 1, (gh, gw))
    low = (low - low.min()) / (np.ptp(low) + 1e-6) * 255.0
    tex = np.asarray(Image.fromarray(low.astype(np.uint8)).resize((W, H), Image.BICUBIC))
    tex = (tex.astype(np.float32) - 127.5) / 127.5
    arr *= (1.0 + float(r.get("texture", 0.03)) * tex)[:, :, None]

    # 3. thermal fade: ink density drops towards the bottom of the roll
    fade = float(r.get("fade", 0.0))
    if fade > 0:
        grad = np.linspace(1.0, 1.0 - fade, H, dtype=np.float32)[:, None, None]
        arr = arr * grad + np.array(paper, dtype=np.float32)[None, None, :] * (1.0 - grad)

    # 4. sensor grain
    grain = float(r.get("grain", 0.02)) * 255.0
    if grain > 0:
        arr += rng.normal(0, grain, arr.shape)

    # 5. vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2.0, H / 2.0
    rad = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vig = 1.0 - float(r.get("vignette", 0.12)) * np.clip(rad - 0.55, 0, None) ** 1.5
    arr *= vig[:, :, None]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # 6. optics
    blur = float(r.get("blur_px", 0.4))
    if blur > 0.05:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    contrast = float(r.get("contrast", 1.0))
    if contrast < 0.999:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    brightness = float(r.get("brightness", 1.0))
    if abs(brightness - 1.0) > 1e-3:
        img = ImageEnhance.Brightness(img).enhance(brightness)

    # 7. dust specks -- the small stuff that breaks naive OCR
    specks = int(r.get("specks", 24))
    if specks:
        px = img.load()
        for _ in range(specks):
            sx = int(rng.integers(0, W))
            sy = int(rng.integers(0, H))
            shade = int(rng.integers(120, 205))
            px[sx, sy] = (shade, shade, shade - 4)
    return img


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def render_to_png(doc: Document) -> Image.Image:
    rng = np.random.default_rng(doc.seed * 31 + 11)
    if doc.doc_type == "invoice":
        H = int(min(1440, max(800, 660 + len(doc.items) * 32)))
        fig, ax = _draw_invoice(doc, H)
    else:
        H = int(min(1320, max(780, 470 + len(doc.items) * 55)))
        fig, ax = _draw_receipt(doc, H)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return _post_process(img, doc, rng)
