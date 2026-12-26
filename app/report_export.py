"""Exports: PDF and HTML report, NIfTI mask, JSON.

The PDF pages are painted in A4 units of 794 x 1123, so the PDF and the preview in the app come from
the same code and always match. The HTML report uses the same wording and numbers.
"""
import base64
import datetime as _dt
import html
import json

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen

import branding as B

LOBE_ORDER = ["frontal", "temporal", "parietal", "occipital", "insula", "deep", "peritrigonal"]
TITLE = "MRI Brain Report"
SUBTITLE = "Automated tumor analysis"
STATUS = "Automated result, not reviewed"
NOT_GIVEN = "Not provided"
METHOD = [
    ("Preprocessing", "The scan is resampled to 1 mm, corrected for uneven brightness, skull-stripped and standardized in intensity. "
                      "Scans supplied already prepared skip this step."),
    ("Alignment", "The brain is fitted to a common 192 × 224 × 192 grid with the midline at the center."),
    ("Detection", "A CUDA engine compares each voxel with healthy reference scans and with the mirrored side of the same "
                  "brain, then grows the tumor region from the strongest difference."),
    ("Measurement", "Volume, size, shape and location are calculated from the segmented region."),
]
LIMITS = [
    "The confidence score is a heuristic from image features. It is not a calibrated probability.",
    "Lobe results come from a coarse regional model and are estimates.",
    "A strong midline shift or image artifacts can place the region in the wrong hemisphere.",
    "Volumes are less reliable for small or low-contrast tumors.",
    "This is a research prototype, not a medical device. Do not use it for diagnosis or treatment decisions.",
]


# ----------------------------------------------------------------------------
# Content shared by the PDF and HTML reports
# ----------------------------------------------------------------------------
def now_text():
    return _dt.datetime.now().strftime("%d %b %Y, %H:%M")


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def study_info(rep, figs, when):
    """Patient and study details in reading order, two columns."""
    who = figs.get("patient", {})
    return [("Patient name", who.get("name") or NOT_GIVEN), ("Patient ID", rep["rs_number"]),
            ("Age / sex", who.get("age_sex") or NOT_GIVEN), ("Scan date", who.get("scan_date") or NOT_GIVEN),
            ("Referred by", who.get("referred") or NOT_GIVEN), ("Report date", when),
            ("Examination", "MRI brain, T1-weighted"), ("Report status", STATUS)]


def technique():
    return ("Single T1-weighted series. The scan was standardized, aligned to a common grid and compared with healthy "
            "reference scans and with the mirrored side of the same brain.")


def narrative(rep):
    """Findings as short labelled statements, the way a radiology report lists them."""
    m = rep.get("metrics", {})
    skipped = ("Not assessed", "Midline shift, edema, hemorrhage, contrast enhancement and any other abnormality. "
                               "This tool only looks for one tumor region.")
    if not rep["tumor_detected"]:
        return [("Lesion", "No tumor region was segmented. This does not rule out a tumor, because small or low-contrast "
                           "tumors can be missed."), skipped]
    side, lobes = rep.get("detected_hemisphere"), rep.get("estimated_lobes", [])
    out = [("Lesion", "One suspected tumor region was segmented.")]
    where = "%s hemisphere" % side if side in ("Left", "Right") else "Hemisphere not determined"
    if lobes:
        where += ", mainly the %s region%s (estimated)" % (_join(lobes), "s" if len(lobes) > 1 else "")
    out.append(("Location", where + "."))
    size = "Volume %.2f mL" % rep["observed_volume_ml"]
    if "pct_brain" in m:
        size += ", which is %.2f%% of brain volume" % m["pct_brain"]
    if "max_diameter_mm" in m:
        size += ". Maximum diameter %.1f mm, extent %s" % (m["max_diameter_mm"], "%.0f\u00a0×\u00a0%.0f\u00a0×\u00a0%.0f\u00a0mm" % tuple(m["extent_mm"]))
    out.append(("Size", size + "."))
    if "sphericity" in m:
        out.append(("Shape", "Sphericity %.2f, where 1.0 is a perfect sphere. The inner core makes up %.0f%% of the region."
                    % (m["sphericity"], m["core_pct"])))
    if "mirror_ratio" in m:
        out.append(("Signal", "Mean T1 signal is %.2f times that of the mirrored area on the opposite side." % m["mirror_ratio"]))
    return out + [skipped]


def impression(rep):
    m = rep.get("metrics", {})
    if not rep["tumor_detected"]:
        out = ["No tumor region detected by the automated analysis."]
    else:
        side, lobes = rep.get("detected_hemisphere"), rep.get("estimated_lobes", [])
        s = "Suspected tumor region"
        if side in ("Left", "Right"):
            s += " in the %s hemisphere" % side.lower()
        if lobes:
            s += ", mainly %s" % _join(lobes)
        s += ", measuring %.1f\u00a0mL" % rep["observed_volume_ml"]
        if "max_diameter_mm" in m:
            s += " with a maximum diameter of %.1f\u00a0mm" % m["max_diameter_mm"]
        out = [s + "."]
        if m.get("confidence") is not None:
            out.append("Confidence score %d out of 100. This is a heuristic, not a probability." % round(100 * m["confidence"]))
    return out + ["This result needs review by a qualified radiologist."]


def findings(rep):
    m = rep.get("metrics", {})
    found = rep["tumor_detected"]
    rows = [("Tumor region detected", "Yes" if found else "No"), ("Volume", "%.2f mL" % rep["observed_volume_ml"])]
    if found:
        if "pct_brain" in m:
            rows.append(("Share of brain volume", "%.2f%%" % m["pct_brain"]))
        rows += [("Hemisphere", rep.get("detected_hemisphere", "N/A")),
                 ("Estimated lobes", ", ".join(rep.get("estimated_lobes", [])).capitalize() or "N/A")]
        if "max_diameter_mm" in m:
            rows += [("Maximum diameter", "%.1f mm" % m["max_diameter_mm"]),
                     ("Extent", "%.0f\u00a0×\u00a0%.0f\u00a0×\u00a0%.0f\u00a0mm" % tuple(m["extent_mm"])),
                     ("Surface area", "%.1f cm²" % m["surface_cm2"]),
                     ("Sphericity", "%.2f" % m["sphericity"]),
                     ("Inner core share", "%.0f%%" % m["core_pct"])]
        if m.get("confidence") is not None:
            rows.append(("Confidence (heuristic)", "%d / 100" % round(100 * m["confidence"])))
    return rows


def clinical(rep):
    c = rep.get("clinical_reference")
    if not c:
        return []
    rows = [("Clinical location", str(c.get("clinical_location", "N/A"))), ("Pathology", str(c.get("pathology", "N/A"))),
            ("Volume, detected and clinical", "%.1f mL and %.1f mL" % (rep["observed_volume_ml"], c.get("actual_volume_ml", 0)))]
    if "hemisphere_match" in c:
        yn = {True: "Yes", False: "No"}
        rows += [("Hemisphere match", yn[bool(c["hemisphere_match"])]), ("Lobe match", yn[bool(c["lobe_region_match"])])]
    if "accuracy" in c:
        rows.append(("Accuracy (volume × location)", "%.0f%%" % (100 * c["accuracy"])))
    return rows


def technical(rep, figs):
    rows = [("Source file", figs.get("scan_name", "N/A")), ("Run", figs.get("run_id", "N/A")),
            ("Method", "Classical CUDA pipeline, v5")]
    for key, name, fmt in (("observed_tumor_centroid_voxel_zyx", "Tumor center (z, y, x voxel)", "%.0f, %.0f, %.0f"),
                           ("observed_peak_seed_voxel_zyx", "Strongest point (z, y, x voxel)", "%d, %d, %d"),
                           ("voxel_spacing_mm", "Voxel size", "%.3f × %.3f × %.3f mm")):
        if isinstance(rep.get(key), (list, tuple)):
            rows.append((name, fmt % tuple(rep[key])))
    m = rep.get("metrics", {})
    if "brain_ml" in m:
        rows.append(("Brain volume", "%.0f mL" % m["brain_ml"]))
    if "mirror_ratio" in m:
        rows.append(("Brightness compared with the mirrored side", "%.2f×" % m["mirror_ratio"]))
    parts = m.get("confidence_parts", {}) if rep["tumor_detected"] else {}
    if parts:
        rows.append(("Confidence parts (0 to 100)", ", ".join("%s %d" % (k.lower(), round(100 * v)) for k, v in parts.items()).capitalize().replace("lateralised", "one-sided")))
    return rows


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
PW, PH, MX = 794.0, 1123.0, 56.0
CW = PW - 2 * MX
INK, SOFT, RULE, WASH, AMBER, DEEP, RED = "#1b1a17", "#57534a", "#d9d5cc", "#f5f3ee", "#f5b93e", "#8a5a00", "#b83218"
PAGES = 3
SIDES = {"axial": "RLAP", "coronal": "RLSI", "sagittal": "APSI"}      # left, right, top, bottom of the picture
FIG_PX_PER_MM = 4.0                                                   # scale of the slice pictures from the viewer


class _Page:
    def __init__(self, p):
        self.p = p

    def font(self, px, weight=QFont.Normal):
        f = QFont()
        f.setFamilies(["Segoe UI", "Inter", "Helvetica Neue", "Arial"])
        f.setPixelSize(px)
        f.setWeight(weight)
        self.p.setFont(f)

    def text(self, x, y, w, s, px=13, color=INK, weight=QFont.Normal, align=Qt.AlignLeft):
        """Wrapped text with its top at y. Returns the height used."""
        self.font(px, weight)
        self.p.setPen(QColor(color))
        flags = int(align | Qt.AlignTop | Qt.TextWordWrap)
        box = self.p.boundingRect(QRectF(x, y, w, 2000), flags, s)
        self.p.drawText(QRectF(x, y, w, box.height() + 4), flags, s)
        return box.height()

    def line(self, x, y, w, s, px=13, color=INK, weight=QFont.Normal, align=Qt.AlignLeft):
        """One line. Long text gets smaller first, and is cut only if it still does not fit."""
        self.font(px, weight)
        while px > 9 and self.p.fontMetrics().horizontalAdvance(s) > w:
            px -= 1
            self.font(px, weight)
        self.p.setPen(QColor(color))
        self.p.drawText(QRectF(x, y, w, px * 1.6), int(align | Qt.AlignTop),
                        self.p.fontMetrics().elidedText(s, Qt.ElideRight, int(w)))

    def rule(self, x, y, w, color=RULE, h=1.0):
        self.p.fillRect(QRectF(x, y, w, h), QColor(color))

    def heading(self, x, y, w, s):
        self.p.fillRect(QRectF(x, y, w, 25), QColor(WASH))
        self.p.fillRect(QRectF(x, y, 4, 25), QColor(AMBER))
        self.text(x + 14, y + 4, w - 20, s.upper(), 13, INK, QFont.Bold)
        return y + 25

    def table(self, x, y, w, rows, key_share=0.55):
        for k, v in rows:
            kw = w * key_share
            h1 = self.text(x, y + 6, kw - 8, k, 13, SOFT)
            h2 = self.text(x + kw, y + 6, w - kw, v, 13, INK, QFont.DemiBold)
            y += max(h1, h2) + 12
            self.rule(x, y - 1, w)
        return y

    def plate(self, img, r, name):
        """A picture on black, shown whole, with orientation letters and a 5 cm scale bar on slices."""
        self.p.fillRect(r, QColor("#000000"))
        if img is None or img.isNull():
            self.text(r.x(), r.center().y() - 8, r.width(), "Not available", 12, "#b8b2a4", align=Qt.AlignHCenter)
            return
        if name == "3d":                                   # fill the frame: the edges are only background
            s = max(r.width() / img.width(), r.height() / img.height())
            w, h = r.width() / s, r.height() / s
            self.p.drawImage(r, img, QRectF((img.width() - w) / 2, (img.height() - h) / 2, w, h))
            return
        s = min(r.width() / img.width(), r.height() / img.height())
        w, h = img.width() * s, img.height() * s
        self.p.drawImage(QRectF(r.center().x() - w / 2, r.center().y() - h / 2, w, h).adjusted(1, 1, -1, -1), img)
        a, b, c, d = SIDES[name]
        mid = r.center().y() - 9
        for ch, x, y in ((a, r.x() + 8, mid), (b, r.right() - 28, mid), (c, r.center().x() - 10, r.y() + 5),
                         (d, r.center().x() - 10, r.bottom() - 23)):
            self.text(x, y, 20, ch, 13, "#ffffff", QFont.Bold, Qt.AlignHCenter)
        bar = 50 * FIG_PX_PER_MM * s
        x, y = r.right() - 12 - bar, r.bottom() - 12
        self.rule(x, y, bar, "#ffffff", 2)
        self.rule(x, y - 4, 1.5, "#ffffff", 6)
        self.rule(x + bar - 1.5, y - 4, 1.5, "#ffffff", 6)
        self.text(x, y - 20, bar, "5 cm", 11, "#ffffff", align=Qt.AlignRight)

    def band(self, h):
        """Dark letterhead background with the logo's grid."""
        self.p.fillRect(QRectF(0, 0, PW, h), QColor(B.DARK))
        grid = B.image("logo_grid")
        if not grid.isNull():
            gh = grid.width() * h / PW
            self.p.drawImage(QRectF(0, 0, PW, h), grid, QRectF(0, max(0, (grid.height() - gh) / 2), grid.width(), min(gh, grid.height())))
        self.rule(0, h, PW, AMBER, 3)

    def footer(self, n):
        self.rule(MX, 1072, CW, RULE)
        self.text(MX, 1081, CW, "%s by %s" % (B.APP_NAME, B.GROUP), 11, INK, QFont.DemiBold)
        self.text(MX, 1081, CW, "Research prototype. Not for clinical use.", 11, SOFT, align=Qt.AlignHCenter)
        self.text(MX, 1081, CW, "Page %d of %d" % (n, PAGES), 11, SOFT, align=Qt.AlignRight)


def _strip(g, rep, figs, n):
    """Slim header for pages 2 and 3, so a loose page can still be matched to its patient."""
    g.band(50)
    B.draw(g.p, "logo_brain", QRectF(MX, 6, 57, 38))
    B.draw(g.p, "logo_word", QRectF(MX + 68, 17, 126, 16))
    name = figs.get("patient", {}).get("name")
    g.line(MX + 220, 16, CW - 220, "%s, patient %s%s" % (TITLE, rep["rs_number"], ", " + name if name else ""), 13, "#ffffff",
           align=Qt.AlignRight)
    g.footer(n)


def _page1(g, rep, figs, when):
    p = g.p
    g.band(134)
    B.draw(p, "logo_brain", QRectF(MX, 15, 156, 104))
    B.draw(p, "logo_word", QRectF(MX + 176, 40, 220, 28))
    g.text(MX + 177, 78, 230, "by " + B.GROUP, 14, "#e9e2d3")
    g.text(MX + 400, 40, CW - 400, TITLE, 23, "#ffffff", QFont.Bold, Qt.AlignRight)
    g.text(MX + 400, 77, CW - 400, SUBTITLE, 14, "#e9e2d3", align=Qt.AlignRight)
    # patient block
    y, rows, half = 156, study_info(rep, figs, when), CW / 2
    for i, (k, v) in enumerate(rows):
        x, yy = MX + (i % 2) * half, y + (i // 2) * 27
        g.text(x + 12, yy + 5, 92, k, 12, SOFT)
        g.line(x + 106, yy + 4, half - 114, v, 13, SOFT if v == NOT_GIVEN else INK, QFont.Normal if v == NOT_GIVEN else QFont.DemiBold)
        if i % 2 == 0 and i:
            g.rule(MX, yy, CW)
    h = 27 * ((len(rows) + 1) // 2)
    g.rule(MX + half, y, 1, RULE, h)
    p.setPen(QPen(QColor("#8d877a"), 1))
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(MX, y, CW, h))
    y += h + 18
    y = g.heading(MX, y, CW, "Technique") + 9
    y += g.text(MX + 14, y, CW - 14, technique(), 13) + 16
    y = g.heading(MX, y, CW, "Findings") + 9
    for k, v in narrative(rep):
        g.text(MX + 14, y, 96, k, 13, INK, QFont.Bold)
        y += g.text(MX + 114, y, CW - 114, v, 13) + 8
    if rep.get("warning"):
        y += g.text(MX + 14, y, CW - 14, "Note: " + rep["warning"], 13, DEEP) + 8
    y = g.heading(MX, y + 8, CW, "Key images") + 10
    w = (CW - 16) / 3
    for i, name in enumerate(("axial", "coronal", "sagittal")):
        x = MX + i * (w + 8)
        g.plate(figs.get(name), QRectF(x, y, w, 206), name)
        g.text(x, y + 210, w, figs.get(name + "_caption", name.capitalize()), 12, SOFT)
    y += 210 + 32
    # impression: the part a doctor reads first, so it is boxed
    items = impression(rep)
    top = y
    y = g.heading(MX, y, CW, "Impression") + 9
    for i, s in enumerate(items, 1):
        g.text(MX + 14, y, 20, "%d." % i, 14, INK, QFont.Bold)
        y += g.text(MX + 36, y, CW - 50, s, 14, INK, QFont.DemiBold if i == 1 else QFont.Normal) + 5
    p.setPen(QPen(QColor("#8d877a"), 1))
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(MX, top, CW, y + 5 - top))
    # left blank on purpose: a person signs here, the app never does
    y = max(y + 48, 1036)
    for x, w, s in ((MX, 270, "Reviewed by (name and signature)"), (MX + CW - 180, 180, "Date")):
        g.rule(x, y, w, INK)
        g.text(x, y + 4, w, s, 11, SOFT)
    g.footer(1)


def _page2(g, rep, figs, when):
    _strip(g, rep, figs, 2)
    y = g.heading(MX, 76, CW, "Images") + 10
    w, h = (CW - 10) / 2, 248
    for i, name in enumerate(("axial", "coronal", "sagittal", "3d")):
        x, yy = MX + (i % 2) * (w + 10), y + (i // 2) * (h + 28)
        g.plate(figs.get(name), QRectF(x, yy, w, h), name)
        g.text(x, yy + h + 4, w, figs.get(name + "_caption", "3D view"), 12, SOFT)
    y += 2 * (h + 28)
    y += g.text(MX, y, CW, "R right, L left, A front, P back, S top, I bottom. The patient's right is on the left of the axial "
                           "and coronal pictures. Colored areas and outlines mark the segmented region.", 12, SOFT) + 18
    cw = (CW - 28) / 2
    lf = {k: v for k, v in rep.get("lobe_overlap_fraction", {}).items() if k in LOBE_ORDER}
    g.table(MX, g.heading(MX, y, cw if lf else CW, "Measurements"), cw if lf else CW, findings(rep), 0.56)
    if lf:
        x = MX + cw + 28
        y = g.heading(x, y, cw, "Region affected") + 10
        y += g.text(x, y, cw, "Share of the tumor inside each region. Regions overlap, so shares can add up to more than 100%.", 12, SOFT) + 10
        for k in LOBE_ORDER:
            if k in lf:
                v = lf[k]
                g.text(x, y, 90, k.capitalize(), 13)
                g.text(x, y, cw, "%.0f%%" % (100 * v), 13, INK, QFont.DemiBold, Qt.AlignRight)
                bw = cw - 136
                g.rule(x + 90, y + 6, bw, "#e6e2d8", 7)
                g.rule(x + 90, y + 6, bw * min(v, 1.0), RED if v >= 0.15 else "#8d8678", 7)
                y += 24


def _page3(g, rep, figs, when):
    _strip(g, rep, figs, 3)
    y = 76
    rows = clinical(rep)
    if rows:
        y = g.table(MX, g.heading(MX, y, CW, "Comparison with clinical record"), CW, rows, 0.42) + 22
    y = g.heading(MX, y, CW, "Method") + 10
    for i, (name, body) in enumerate(METHOD, 1):
        g.text(MX + 14, y, 126, "%d. %s" % (i, name), 13, INK, QFont.DemiBold)
        y += g.text(MX + 146, y, CW - 146, body, 13) + 9
    y = g.heading(MX, y + 13, CW, "Limitations") + 10
    for s in LIMITS:
        g.p.fillRect(QRectF(MX + 14, y + 7, 4, 4), QColor(INK))
        y += g.text(MX + 28, y, CW - 28, s, 13) + 7
    g.table(MX, g.heading(MX, y + 15, CW, "Technical details"), CW, technical(rep, figs), 0.42)


def paint_page(painter, n, rep, figs, when):
    """Paint page n (0-based) in 794 x 1123 units."""
    painter.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    painter.fillRect(QRectF(0, 0, PW, PH), QColor("#ffffff"))
    (_page1, _page2, _page3)[n](_Page(painter), rep, figs, when)


def page_image(n, rep, figs, when, scale=2.0):
    img = QImage(int(PW * scale), int(PH * scale), QImage.Format_RGB32)
    p = QPainter(img)
    p.scale(scale, scale)
    paint_page(p, n, rep, figs, when)
    p.end()
    return img


def export_pdf(rep, figs, when, path):
    w = QPdfWriter(path)
    w.setPageSize(QPageSize(QPageSize.A4))
    w.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Millimeter)
    w.setResolution(300)
    w.setTitle("%s, %s" % (TITLE, rep["rs_number"]))
    w.setCreator("%s by %s" % (B.APP_NAME, B.GROUP))
    p = QPainter()
    if not p.begin(w):
        raise OSError("Cannot write %s. If the PDF is open in another program, close it and try again." % path)
    p.scale(w.width() / PW, w.height() / PH)
    for n in range(PAGES):
        if n:
            w.newPage()
        paint_page(p, n, rep, figs, when)
    p.end()


# ----------------------------------------------------------------------------
# HTML (one self-contained file, pictures included)
# ----------------------------------------------------------------------------
def _uri(img):
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(bytes(buf.data())).decode("ascii")


def _render(w, h, paint, scale=2):
    img = QImage(int(w * scale), int(h * scale), QImage.Format_RGB32)
    p = QPainter(img)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    p.scale(scale, scale)
    paint(_Page(p))
    p.end()
    return img


def _logo_tile(g):
    g.p.fillRect(QRectF(0, 0, 400, 110), QColor(B.DARK))
    B.draw(g.p, "logo_brain", QRectF(0, 3, 156, 104))
    B.draw(g.p, "logo_word", QRectF(176, 41, 220, 28))


def build_html(rep, figs, when):
    e = html.escape

    def table(rows):
        return "<table>%s</table>" % "".join("<tr><th scope='row'>%s</th><td>%s</td></tr>" % (e(k), e(v)) for k, v in rows)
    h = ["""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>%s, %s</title><style>
body{font:15px/1.5 'Segoe UI',Inter,Arial,sans-serif;color:#1b1a17;max-width:900px;margin:0 auto;padding:0 0 32px}main{padding:0 24px}
header{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;justify-content:space-between;background:#0f0e0c;color:#fff;border-bottom:3px solid #f5b93e;padding:14px 24px;print-color-adjust:exact;-webkit-print-color-adjust:exact}
header img{width:min(400px,100%%);display:block}header p{margin:0;color:#e9e2d3}h1{font-size:24px;line-height:1.2;margin:0}
.soft,th,figcaption,dt{color:#57534a}dl.info{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));border:1px solid #8d877a;margin:20px 0}
dl.info div{display:flex;padding:5px 12px;border-bottom:1px solid #d9d5cc}dl.info dt{width:110px;flex:none}dl.info dd{margin:0;font-weight:600;overflow-wrap:anywhere}
h2{font-size:14px;text-transform:uppercase;background:#f5f3ee;border-left:4px solid #f5b93e;padding:4px 10px;margin:26px 0 10px}
.find{display:grid;grid-template-columns:120px 1fr;gap:6px 12px;margin:0}.find dt{font-weight:700;color:#1b1a17}.find dd{margin:0}
.imp{border:1px solid #8d877a;margin:26px 0;padding:0 0 4px}.imp h2{margin:0}.imp li:first-child{font-weight:600}
table{border-collapse:collapse;width:100%%}th,td{padding:6px 0;border-bottom:1px solid #d9d5cc;text-align:left;vertical-align:top}th{font-weight:400;width:45%%}td{font-weight:600;overflow-wrap:anywhere}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}figure{margin:0}figure img{width:100%%;display:block}figcaption{font-size:13px}
footer{border-top:1px solid #d9d5cc;margin-top:32px;padding-top:10px;font-size:13px}</style></head><body>""" % (e(TITLE), e(rep["rs_number"]))]
    h.append("<header><div><img alt='%s logo' src='%s'><p>by %s</p></div><div><h1>%s</h1><p>%s</p></div></header><main>"
             % (e(B.APP_NAME), _uri(_render(400, 110, _logo_tile)), e(B.GROUP), TITLE, SUBTITLE))
    h.append("<dl class='info'>%s</dl>" % "".join("<div><dt>%s</dt><dd>%s</dd></div>" % (e(k), e(v)) for k, v in study_info(rep, figs, when)))
    h.append("<h2>Technique</h2><p>%s</p>" % e(technique()))
    h.append("<h2>Findings</h2><dl class='find'>%s</dl>" % "".join("<dt>%s</dt><dd>%s</dd>" % (e(k), e(v)) for k, v in narrative(rep)))
    if rep.get("warning"):
        h.append("<p>Note: %s</p>" % e(rep["warning"]))
    h.append("<section class='imp'><h2>Impression</h2><ol>%s</ol></section>" % "".join("<li>%s</li>" % e(s) for s in impression(rep)))
    h.append("<h2>Images</h2><div class='figs'>")
    for name in ("axial", "coronal", "sagittal", "3d"):
        if figs.get(name) is not None:
            cap = figs.get(name + "_caption", "3D view")
            pic = _render(420, 330, lambda g, n=name: g.plate(figs[n], QRectF(0, 0, 420, 330), n))
            h.append("<figure><img alt='%s' src='%s'><figcaption>%s</figcaption></figure>" % (e(cap), _uri(pic), e(cap)))
    h.append("</div><p class='soft'>The patient's right is on the left of the axial and coronal pictures.</p>")
    h.append("<h2>Measurements</h2>" + table(findings(rep)))
    lf = rep.get("lobe_overlap_fraction", {})
    if lf:
        h.append("<h2>Region affected</h2>" + table([(k.capitalize(), "%.0f%%" % (100 * lf[k])) for k in LOBE_ORDER if k in lf]))
    if clinical(rep):
        h.append("<h2>Comparison with clinical record</h2>" + table(clinical(rep)))
    h.append("<h2>Method</h2><ol>%s</ol>" % "".join("<li><b>%s.</b> %s</li>" % (e(a), e(b)) for a, b in METHOD))
    h.append("<h2>Limitations</h2><ul>%s</ul>" % "".join("<li>%s</li>" % e(s) for s in LIMITS))
    h.append("<h2>Technical details</h2>" + table(technical(rep, figs)))
    h.append("<footer>%s by %s. Research prototype. Not for clinical use.</footer></main></body></html>" % (e(B.APP_NAME), e(B.GROUP)))
    return "".join(h)


def export_html(html_text, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_text)


def export_nifti(run, path):
    import nibabel as nib
    vz, vy, vx = run.spacing
    aff = np.diag([vx, vy, vz, 1.0])
    nib.save(nib.Nifti1Image(np.transpose(run.mask.astype(np.uint8), (2, 1, 0)), aff), path)


def export_json(rep, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
