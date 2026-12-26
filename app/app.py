"""HemiSight by The Medics: desktop front end for the CUDA T1w brain tumor pipeline.

The window is four steps: Scan, Detect, Review, Report.

Run:  python app.py [run_folder]
"""
import datetime as _dt
import glob
import json
import os
import sys
import traceback

import numpy as np
from PySide6.QtCore import QObject, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (QDesktopServices, QFont, QColor, QImage, QKeySequence, QPainter, QPixmap, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

import analysis
import branding
import pipeline
import report_export
from slice_view import IMAGE_LUTS, TUMOR_STYLES, SliceView, _lut, make_heat, make_overlay
from theme import C, QSS
from view3d import View3D
from widgets import BarList, DropZone, StageStepper, label

APP_NAME = branding.APP_NAME
LOBE_ORDER = ["frontal", "temporal", "parietal", "occipital", "insula", "deep", "peritrigonal"]


# ----------------------------------------------------------------------------
# Background worker
# ----------------------------------------------------------------------------
class Worker(QObject):
    log = Signal(str)
    stage = Signal(str, str)
    finished = Signal(str)
    failed = Signal(str, bool)

    def __init__(self, cfg, input_path, pid):
        super().__init__()
        self.cfg, self.input_path, self.pid = cfg, input_path, pid
        self.pipe = pipeline.Pipeline(cfg, log=self.log.emit, stage=self.stage.emit)

    def run(self):
        try:
            self.finished.emit(self.pipe.run(self.input_path, self.pid))
        except pipeline.PipelineCancelled as exc:
            self.failed.emit(str(exc), True)
        except Exception as exc:  # noqa: BLE001
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(exc), False)


# ----------------------------------------------------------------------------
# Settings dialog
# ----------------------------------------------------------------------------
class SettingsDialog(QDialog):
    FIELDS = [
        ("src_dir", "Project code/src folder", "dir"),
        ("engine_path", "CUDA engine (detect_tumor_cuda_v5.exe)", "file"),
        ("baseline_dir", "Baseline volumes (aligned or exported)", "dir"),
        ("demographics_csv", "patient_demographics.csv (optional)", "file"),
        ("work_dir", "Run output folder", "dir"),
    ]

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(760)
        self.cfg = dict(cfg)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.addWidget(label("Pipeline settings", "h1"))
        lay.addWidget(label("The engine and the healthy-brain baseline are installed with the app. Results are saved "
                            "in the run output folder." if pipeline.BUNDLED else
                            "The GUI never edits these folders. It reads your scripts and runs the engine "
                            "in its own workspace inside the run output folder.", "muted", wrap=True))
        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.edits = {}
        for key, text, kind in self.FIELDS:
            if pipeline.BUNDLED and key in pipeline.BUNDLED_KEYS:
                continue
            le = QLineEdit(self.cfg.get(key, ""))
            btn = QPushButton("Browse")
            btn.clicked.connect(lambda _=False, k=key, kd=kind: self.browse(k, kd))
            row = QHBoxLayout()
            row.addWidget(le, 1)
            row.addWidget(btn)
            form.addRow(label(text, "muted"), row)
            self.edits[key] = le
            le.textChanged.connect(self.refresh_status)
        self.n4 = QCheckBox("N4 bias-field correction (needs SimpleITK)")
        self.n4.setChecked(bool(self.cfg.get("use_n4", True)))
        form.addRow("", self.n4)
        lay.addLayout(form)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.refresh_status()

    def browse(self, key, kind):
        cur = self.edits[key].text()
        if kind == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose folder", cur)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose file", os.path.dirname(cur) if cur else "")
        if p:
            self.edits[key].setText(os.path.normpath(p))
            if key == "src_dir":
                for k, sub in (("baseline_dir", ("new_code_v5", "aligned_baseline_u16")),
                               ("demographics_csv", ("dataset", "patient_demographics.csv")),
                               ("engine_path", ("detect_tumor_cuda_v5.exe" if os.name == "nt" else "detect_tumor_cuda_v5",))):
                    if not self.edits[k].text():
                        self.edits[k].setText(os.path.join(p, *sub))

    def values(self):
        out = dict(self.cfg)
        for k, le in self.edits.items():
            out[k] = le.text().strip()
        out["use_n4"] = self.n4.isChecked()
        return out

    def refresh_status(self):
        probs = pipeline.check_config(self.values())
        self.status.setText("<span style='color:%s'>✓ Ready to run.</span>" % C["ok"] if not probs else
                            "<span style='color:%s'>" % C["warn"] + "<br>".join("• " + p for p in probs) + "</span>")


# ----------------------------------------------------------------------------
# Viewer area: three slice views + 3D, switchable layouts
# ----------------------------------------------------------------------------
class ViewerArea(QWidget):
    position = Signal(str)
    wl_changed = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.run = None
        self.idx = [0, 0, 0]
        self.views = [SliceView(a) for a in range(3)]
        self.v3d = View3D()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        for v in self.views:
            v.clicked.connect(self.on_click)
            v.step.connect(self.on_step)
            v.wl_drag.connect(self.on_wl_drag)
            v.maximise.connect(self.toggle_max)
            v.hover.connect(self.on_hover)
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setText("<div style='font-size:40pt; color:%s'>◎</div>"
                           "<div style='font-size:15pt; font-weight:600'>No study loaded</div>"
                           "<div style='color:%s'>Choose a scan in step 1, or open a previous run.</div>"
                           % (C["accent"], C["muted"]))
        self.empty.setStyleSheet("background:%s; border-radius:10px" % C["viewer"])
        self.lut_name = "Gray"
        self.lut = _lut("Gray")
        self.window = self.level = 1.0
        self.tumor_style = "Coral"
        self.opacity = 0.45
        self.fill = self.contour = self.core = self.cross = True
        self.heat = False
        self.heat_thr = 0.35
        self.layout_mode = "all"
        self._prev_mode = "all"
        self.apply_layout("all")

    # layout -----------------------------------------------------------------
    def apply_layout(self, mode):
        for w in self.views + [self.v3d, self.empty]:
            self.grid.removeWidget(w)
            w.hide()
        for r in range(2):
            self.grid.setRowStretch(r, 0)
        for c in range(3):
            self.grid.setColumnStretch(c, 0)
        self.layout_mode = mode
        if self.run is None:
            self.grid.addWidget(self.empty, 0, 0)
            self.grid.setRowStretch(0, 1)
            self.grid.setColumnStretch(0, 1)
            self.empty.show()
            return
        if mode == "all":
            place = [(self.views[0], 0, 0), (self.views[1], 0, 1), (self.views[2], 0, 2), (self.v3d, 1, 0)]
        elif mode == "row":
            place = [(self.views[0], 0, 0), (self.views[1], 0, 1), (self.views[2], 0, 2)]
        elif mode == "3d":
            place = [(self.v3d, 0, 0)]
        else:
            place = [(self.views[int(mode)], 0, 0)]
        for w, r, c in place:
            self.grid.addWidget(w, r, c, 1, 3 if mode == "all" and w is self.v3d else 1)
            self.grid.setRowStretch(r, 9 if r else 5)
            self.grid.setColumnStretch(c, 1)
            w.show()
        QTimer.singleShot(0, lambda: [v.reset_zoom() for v in self.views])

    def toggle_max(self, axis):
        if self.layout_mode == str(axis):
            self.apply_layout(self._prev_mode)
        else:
            self._prev_mode = self.layout_mode
            self.apply_layout(str(axis))

    # data -------------------------------------------------------------------
    def set_run(self, run):
        self.run = run
        z, y, x = run.vol.shape
        vz, vy, vx = run.spacing
        self.views[0].set_geometry((y, x), (vy, vx))
        self.views[1].set_geometry((z, x), (vz, vx))
        self.views[2].set_geometry((z, y), (vz, vy))
        self.apply_layout(self.layout_mode)
        self.idx = list(run.tumor_center())
        self.set_preset("Auto")
        self.v3d.set_run(run, tuple(c / 255 for c in TUMOR_STYLES.get(self.tumor_style, TUMOR_STYLES["Coral"])))
        self.refresh()

    def presets(self):
        r = self.run
        nz = r.vol[r.brain] if r.brain.any() else r.vol[r.vol > 0]
        p = lambda q: float(np.percentile(nz, q))  # noqa: E731
        return {
            "Auto": (p(1), p(99.5)),
            "Brain tissue": (p(15), p(99)),
            "High contrast": (p(40), p(97)),
            "Full range": (float(r.vol.min()), float(r.vol.max())),
        }

    def set_preset(self, name):
        if self.run is None:
            return
        lo, hi = self.presets()[name]
        self.window, self.level = max(hi - lo, 1.0), (hi + lo) / 2
        self.wl_changed.emit(self.window, self.level)
        self.refresh()

    def set_wl(self, window, level):
        self.window, self.level = max(1.0, window), level
        self.refresh()

    def on_wl_drag(self, dx, dy):
        k = max(self.window, 200.0) * 0.004
        self.window = max(50.0, self.window + dx * k)
        self.level = self.level + dy * k
        self.wl_changed.emit(self.window, self.level)
        self.refresh()

    def jump_to_tumor(self):
        if self.run:
            self.idx = list(self.run.tumor_center())
            self.refresh()

    def on_step(self, axis, d):
        if self.run is None:
            return
        self.idx[axis] = int(np.clip(self.idx[axis] + d, 0, self.run.vol.shape[axis] - 1))
        self.refresh()

    def _merge(self, axis, r, c, base):
        p = list(base)
        r, c = int(round(r)), int(round(c))
        if axis == 0:
            p[1], p[2] = r, c
        elif axis == 1:
            p[0], p[2] = r, c
        else:
            p[0], p[1] = r, c
        return [int(np.clip(i, 0, s - 1)) for i, s in zip(p, self.run.vol.shape)]

    def on_click(self, axis, r, c):
        if self.run is not None:
            self.idx = self._merge(axis, r, c, self.idx)
            self.refresh()

    def on_hover(self, axis, r, c):
        run = self.run
        if run is None:
            return
        z, y, x = self._merge(axis, r, c, self.idx)
        vz, vy, vx = run.spacing
        where = "TUMOR" if run.mask[z, y, x] else ("brain" if run.brain[z, y, x] else "background")
        side = "L" if x < (run.vol.shape[2] - 1) / 2 else "R"
        self.position.emit("voxel (z,y,x) %3d %3d %3d   ·   mm %6.1f %6.1f %6.1f   ·   I = %5d   ·   anomaly %.2f   ·   %s  %s"
                           % (z, y, x, z * vz, y * vy, x * vx, int(run.vol[z, y, x]),
                              float(run.anomaly[z, y, x]), side, where))

    def refresh(self):
        run = self.run
        if run is None:
            return
        z, y, x = self.idx
        lv = (self.level - self.window / 2, self.level + self.window / 2)
        planes = [
            (run.vol[z], run.mask[z], run.core[z], run.anomaly[z], run.brain[z], (y, x), z),
            (run.vol[:, y], run.mask[:, y], run.core[:, y], run.anomaly[:, y], run.brain[:, y], (z, x), y),
            (run.vol[:, :, x], run.mask[:, :, x], run.core[:, :, x], run.anomaly[:, :, x], run.brain[:, :, x], (z, y), x),
        ]
        wl = "W %d  L %d" % (self.window, self.level)
        for a, (sl, m, core, an, br, rc, i) in enumerate(planes):
            ovl = make_overlay(m, core, self.tumor_style, self.opacity, self.fill, self.contour, self.core, sl) \
                if (self.fill or self.contour) else None
            heat = make_heat(an, br, self.heat_thr, 0.85) if self.heat else None
            info = "%d / %d" % (i + 1, run.vol.shape[a])
            self.views[a].render_slice(sl, lv, self.lut, heat, ovl, rc, self.cross, info, wl)
        self.v3d.set_slice(z)

    def set_lut(self, name):
        self.lut_name, self.lut = name, _lut(name)
        self.refresh()

    def set_attr(self, name, value):
        setattr(self, name, value)
        if name == "tumor_style" and value in TUMOR_STYLES:
            self.v3d.set_tumor_color(tuple(c / 255 for c in TUMOR_STYLES[value]))
        self.refresh()

    def slice_figure(self, axis):
        """The current slice as a picture for the report, with the colours and overlays now in use."""
        run, i = self.run, self.idx[axis]
        pick = (lambda a: a[i]) if axis == 0 else (lambda a: a[:, i]) if axis == 1 else (lambda a: a[:, :, i])
        sl, m, core = pick(run.vol), pick(run.mask), pick(run.core)
        g = np.clip((sl.astype(np.float32) - (self.level - self.window / 2)) / max(self.window, 1.0), 0, 1)
        rgb = self.lut[(g * 255).astype(np.uint8)].astype(np.float32)
        layers = []
        if self.heat:
            layers.append(make_heat(pick(run.anomaly), pick(run.brain), self.heat_thr, 0.85))
        if self.fill or self.contour:
            layers.append(make_overlay(m, core, self.tumor_style, self.opacity, self.fill, self.contour, self.core, sl))
        for o in layers:
            a = o[..., 3:4].astype(np.float32) / 255
            rgb = rgb * (1 - a) + o[..., :3] * a
        # rows grow upwards and the patient's right is on the left, as on screen
        out = np.ascontiguousarray(rgb[::-1, ::-1].astype(np.uint8))
        h, w = out.shape[:2]
        img = QImage(out.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        vz, vy, vx = run.spacing
        sr, sc = ((vy, vx), (vz, vx), (vz, vy))[axis]
        return img.scaled(int(w * sc * 4), int(h * sr * 4), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)

    def report_figures(self):
        figs = {}
        for a, name in enumerate(("axial", "coronal", "sagittal")):
            figs[name] = self.slice_figure(a)
            figs[name + "_caption"] = "%s, slice %d" % (name.capitalize(), self.idx[a] + 1)
        return figs


# ----------------------------------------------------------------------------
# Small building blocks
# ----------------------------------------------------------------------------
def tool(text, tip, checkable=False, checked=False):
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setChecked(checked)
    return b


def rule():
    f = QFrame()
    f.setObjectName("rule")
    return f


def scroll(widget):
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sc.setWidget(widget)
    return sc


class Stat(QWidget):
    """Label, value and note stacked, without a box."""

    def __init__(self, title, color=None, px=20):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(label(title, "faint"))
        self.value = QLabel("—")
        self.px, self.color = px, color or C["text"]
        self.sub = label("", "faint")
        lay.addWidget(self.value)
        lay.addWidget(self.sub)
        self.set("—")

    def set(self, value, sub="", color=None):
        self.value.setText(value)
        self.value.setStyleSheet("font-size:%dpx; font-weight:700; color:%s" % (self.px, color or self.color))
        self.sub.setText(sub)
        self.sub.setVisible(bool(sub))


class StepButton(QPushButton):
    """Numbered step in the header."""

    def __init__(self, n, text):
        super().__init__()
        self.n, self.caption, self.reached = n, text, False
        self.setObjectName("step")
        self.setAccessibleName("Step %d: %s" % (n, text))
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(self.sizeHint())

    def _font(self, px):
        f = QFont(self.font())
        f.setPixelSize(px)
        f.setWeight(QFont.DemiBold)
        return f

    def sizeHint(self):
        from PySide6.QtGui import QFontMetrics
        return QSize(56 + QFontMetrics(self._font(14)).horizontalAdvance(self.caption), 38)

    def set_reached(self, on):
        self.reached = on
        self.setEnabled(on)
        self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["accent"] if self.reached else C["border"]))
        circ = QRectF(7, 6.5, 25, 25)
        p.drawEllipse(circ)
        p.setFont(self._font(13))
        p.setPen(QColor("#231800" if self.reached else C["text"]))
        p.drawText(circ, Qt.AlignCenter, str(self.n))
        p.setFont(self._font(14))
        p.setPen(QColor(C["accent"] if self.reached else C["muted"]))
        p.drawText(QRectF(40, 0, self.width() - 40, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.caption)


class TitleArt(QWidget):
    """The full logo, as large as the space allows."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(200, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName(APP_NAME + " logo")

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        m = min(self.width(), self.height()) * 0.06
        branding.draw(p, "logo", QRectF(self.rect()).adjusted(m, m, -m, -m))


class GridPage(QWidget):
    """A page with the wavy grid behind it. The picture always covers the page and keeps its shape."""

    def __init__(self):
        super().__init__()
        self.pm = None

    def resizeEvent(self, e):
        self.pm = None
        super().resizeEvent(e)

    def paintEvent(self, _):
        if self.pm is None:
            r = self.devicePixelRatioF()
            self.pm = QPixmap.fromImage(branding.image("background").scaled(
                self.size() * r, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation))
            self.pm.setDevicePixelRatio(r)
        s = self.pm.deviceIndependentSize()
        QPainter(self).drawPixmap(int((self.width() - s.width()) / 2), int((self.height() - s.height()) / 2), self.pm)


# ----------------------------------------------------------------------------
# Results panel (step 3)
# ----------------------------------------------------------------------------
class ResultsPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setFixedWidth(320)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)
        body = QWidget()
        outer.addWidget(scroll(body))
        lay = QVBoxLayout(body)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(16)

        top = QVBoxLayout()
        top.setSpacing(4)
        self.headline = label("No results yet", "h0")
        self.where = label("", "muted", wrap=True)
        top.addWidget(self.headline)
        top.addWidget(self.where)
        lay.addLayout(top)
        self.vol = Stat("Tumor volume", C["tumor"], 40)
        lay.addWidget(self.vol)
        lay.addWidget(rule())
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(16)
        self.diam, self.area = Stat("Max diameter"), Stat("Surface")
        self.core, self.sph = Stat("Inner core", C["core"]), Stat("Sphericity")
        for i, s in enumerate((self.diam, self.area, self.core, self.sph)):
            g.addWidget(s, i // 2, i % 2)
        lay.addLayout(g)
        lay.addWidget(rule())

        self.conf = Stat("Confidence")
        lay.addWidget(self.conf)
        self.conf_bars = BarList(C["accent2"])
        lay.addWidget(self.conf_bars)
        lay.addWidget(label("Heuristic from image features. Not a calibrated probability.", "faint", wrap=True))
        lay.addWidget(rule())

        lay.addWidget(label("Lobe involvement", "h1"))
        self.lobe_bars = BarList(C["tumor"])
        lay.addWidget(self.lobe_bars)
        lay.addWidget(label("Share of tumor voxels in each coarse lobe region.", "faint", wrap=True))

        self.clin = QWidget()
        cl = QVBoxLayout(self.clin)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(12)
        cl.addWidget(rule())
        cl.addWidget(label("Clinical record", "h1"))
        self.clin_text = label("", "muted", wrap=True)
        self.clin_text.setTextFormat(Qt.RichText)
        cl.addWidget(self.clin_text)
        self.vol_bars = BarList()
        cl.addWidget(self.vol_bars)
        lay.addWidget(self.clin)
        self.clin.hide()

        lay.addWidget(rule())
        lay.addWidget(label("Position", "h1"))
        self.loc_text = label("—", "muted", wrap=True)
        self.loc_text.setTextFormat(Qt.RichText)
        lay.addWidget(self.loc_text)
        lay.addStretch(1)

    def show_report(self, rep):
        m = rep.get("metrics", {})
        found = rep["tumor_detected"]
        if found:
            lobes = " and ".join(rep.get("estimated_lobes", [])[:2])
            side = rep["detected_hemisphere"]
            self.headline.setText("Tumor found")
            self.where.setText(("%s hemisphere" % side if side != "N/A" else "Hemisphere not clear") + (", " + lobes if lobes else ""))
            self.vol.set("%.2f mL" % rep["observed_volume_ml"],
                         "%.2f%% of brain, %s voxels" % (m.get("pct_brain", 0), format(rep["canonical_voxels"], ",")))
        else:
            self.headline.setText("No tumor detected")
            self.where.setText("The engine did not segment any tumor voxels.")
            self.vol.set("0.00 mL", "", C["text"])
        has = "max_diameter_mm" in m
        self.diam.set("%.1f mm" % m["max_diameter_mm"] if has else "—", "%.0f × %.0f × %.0f mm" % tuple(m["extent_mm"]) if has else "")
        self.area.set("%.1f cm²" % m["surface_cm2"] if has else "—", "mesh area" if has else "")
        self.core.set("%.0f%%" % m["core_pct"] if has else "—", "of lesion" if has else "")
        self.sph.set("%.2f" % m["sphericity"] if has else "—", "1.0 is a sphere" if has else "")
        cf = m.get("confidence") if found else None
        self.conf.set("—" if cf is None else "%d / 100" % round(100 * cf), "",
                      None if cf is None else C["ok"] if cf >= 0.7 else C["warn"] if cf >= 0.4 else C["bad"])
        self.conf_bars.set_rows([(k.replace("Asymmetry contrast", "Asymmetry"), v, "%d" % round(100 * v))
                                 for k, v in m.get("confidence_parts", {}).items()] if found else [])
        lf = rep.get("lobe_overlap_fraction", {})
        self.lobe_bars.set_rows([(k.capitalize(), lf[k], "%.0f%%" % (100 * lf[k]),
                                  C["tumor"] if lf[k] >= 0.15 else C["faint"]) for k in LOBE_ORDER if k in lf])
        t, rows = C["text"], []
        c, s, sp = (rep.get(k) for k in ("observed_tumor_centroid_voxel_zyx", "observed_peak_seed_voxel_zyx", "voxel_spacing_mm"))
        if isinstance(c, list):
            rows.append("<b style='color:%s'>Centroid</b> &nbsp;z %.0f, y %.0f, x %.0f" % (t, *c))
        if isinstance(s, list):
            rows.append("<b style='color:%s'>Peak seed</b> &nbsp;z %d, y %d, x %d" % (t, *s))
        if sp:
            rows.append("<b style='color:%s'>Voxel</b> &nbsp;%.3f × %.3f × %.3f mm" % (t, *sp))
        if "mirror_ratio" in m:
            rows.append("<b style='color:%s'>Intensity vs mirror</b> &nbsp;%.2f×" % (t, m["mirror_ratio"]))
        if rep.get("warning"):
            rows.append("<span style='color:%s'>%s</span>" % (C["warn"], rep["warning"]))
        self.loc_text.setText("<br>".join(rows) or "—")
        cl = rep.get("clinical_reference")
        self.clin.setVisible(bool(cl))
        if cl:
            yn = lambda v: "yes" if v else "no"  # noqa: E731
            txt = "<b style='color:%s'>%s</b><br>%s" % (t, cl.get("clinical_location", ""), cl.get("pathology", ""))
            if "hemisphere_match" in cl:
                txt += "<br>Hemisphere match: %s. Lobe match: %s." % (yn(cl["hemisphere_match"]), yn(cl["lobe_region_match"]))
            if "accuracy" in cl:
                txt += "<br>Accuracy: <b style='color:%s'>%.0f%%</b>" % (t, 100 * cl["accuracy"])
            self.clin_text.setText(txt)
            act, obs = float(cl.get("actual_volume_ml") or 0), float(rep["observed_volume_ml"])
            mx = max(act, obs, 1e-6)
            self.vol_bars.set_rows([("Detected", obs / mx, "%.1f mL" % obs, C["tumor"]),
                                    ("Clinical", act / mx, "%.1f mL" % act, C["accent"])])


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
SCAN, DETECT, REVIEW, REPORT = range(4)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s by %s" % (APP_NAME, branding.GROUP))
        self.setWindowIcon(branding.icon())
        self.setMinimumSize(1180, 640)
        self.resize(1440, 900)
        self.cfg = pipeline.load_config()
        self.thread = self.worker = self.run = self.rep = None
        self.input_path = ""
        self.fig3d = None
        self._figs, self._when = {}, ""
        self._syncing = False
        self.detected = False                    # True once the scan chosen in step 1 has finished

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        rl = QVBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._build_header())
        self.pages = QStackedWidget()
        for page in (self._page_scan(), self._page_detect(), self._page_review(), self._page_report()):
            self.pages.addWidget(page)
        rl.addWidget(self.pages, 1)
        rl.addWidget(self._build_footer())

        self.viewer.position.connect(self.pos_label.setText)
        self.viewer.wl_changed.connect(self.on_wl_changed)
        QShortcut(QKeySequence("Ctrl+O"), self, self.choose_input)
        QShortcut(QKeySequence("Ctrl+R"), self, self.start_run)
        QShortcut(QKeySequence("T"), self, self.viewer.jump_to_tumor)
        QShortcut(QKeySequence("H"), self, lambda: self.b_heat.toggle())
        QShortcut(QKeySequence("O"), self, lambda: self.b_fill.toggle())
        self.setAcceptDrops(True)
        self.refresh_recent()
        self.check_settings()
        self.go(SCAN)

    # ---- header and footer ---------------------------------------------------
    def _build_header(self):
        h = QFrame()
        h.setObjectName("header")
        h.setFixedHeight(60)
        g = QGridLayout(h)                       # equal side columns keep the steps centred
        g.setContentsMargins(20, 0, 20, 0)
        left = QHBoxLayout()
        left.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(branding.pixmap("logo_brain", 46))
        left.addWidget(logo)
        t = QVBoxLayout()
        t.setSpacing(0)
        t.addStretch(1)
        word = QLabel()
        word.setPixmap(branding.pixmap("logo_word", 15))
        word.setAccessibleName(APP_NAME)
        t.addWidget(word)
        t.addSpacing(3)
        t.addWidget(label("by " + branding.GROUP, "faint"))
        t.addStretch(1)
        left.addLayout(t)
        left.addStretch(1)
        mid = QHBoxLayout()
        mid.setSpacing(8)
        self.steps, self.links = [], []
        for i, text in enumerate(("Scan", "Detect", "Review", "Report")):
            if i:
                ln = QFrame()
                ln.setFixedSize(34, 2)
                self.links.append(ln)
                mid.addWidget(ln)
            b = StepButton(i + 1, text)
            b.clicked.connect(lambda _=False, k=i: self.go(k))
            self.steps.append(b)
            mid.addWidget(b)
        right = QHBoxLayout()
        right.setSpacing(12)
        right.addStretch(1)
        right.addWidget(label("Research use only", "badge"), 0, Qt.AlignVCenter)
        b = QPushButton("Settings")
        b.clicked.connect(self.edit_settings)
        right.addWidget(b)
        g.addLayout(left, 0, 0)
        g.addLayout(mid, 0, 1)
        g.addLayout(right, 0, 2)
        g.setColumnStretch(0, 1)
        g.setColumnStretch(2, 1)
        return h

    def _build_footer(self):
        f = QFrame()
        f.setObjectName("footer")
        f.setFixedHeight(70)
        lay = QHBoxLayout(f)
        lay.setContentsMargins(20, 0, 20, 0)
        self.back_btn = QPushButton()
        self.back_btn.setObjectName("secondary")
        self.back_btn.clicked.connect(lambda: self.go(self.pages.currentIndex() - 1))
        self.pos_label = label("", "muted")
        self.pos_label.setAlignment(Qt.AlignCenter)
        self.pos_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.next_btn = QPushButton()
        self.next_btn.setObjectName("primary")
        self.next_btn.clicked.connect(self.on_next)
        lay.addWidget(self.back_btn)
        lay.addWidget(self.pos_label, 1)
        lay.addWidget(self.next_btn)
        return f

    # ---- step navigation -----------------------------------------------------
    def reachable(self, i):
        return [True, bool(self.input_path) or self.thread is not None, self.run is not None, self.run is not None][i]

    def go(self, i):
        i = max(SCAN, min(REPORT, i))
        if i == DETECT and not self.reachable(DETECT):
            i = SCAN                             # Back from Review when the run came from the list
        if self.reachable(i):
            if self.pages.currentIndex() == REVIEW and i != REVIEW:
                self.grab_3d()                   # the 3D window can only be captured while it is showing
            self.pages.setCurrentIndex(i)
            if i == REPORT:
                self.refresh_report()
            elif i == REVIEW:
                QTimer.singleShot(0, self.viewer.v3d.render)
        self.update_nav()

    def update_nav(self):
        i = self.pages.currentIndex()
        running = self.thread is not None
        for k, b in enumerate(self.steps):
            b.set_reached(self.reachable(k))
            b.setChecked(k == i)
        for k, ln in enumerate(self.links):
            ln.setStyleSheet("background:%s" % (C["accent"] if self.reachable(k + 1) else C["border"]))
        self.back_btn.setVisible(i > SCAN)
        self.back_btn.setText("Back to " + ("" if i == SCAN else ["Scan", "Detect", "Review"][i - 1]
                              if self.reachable(i - 1) else "Scan"))
        self.next_btn.setText(["Start detection", "Next: Review", "Next: Report", "Save PDF report"][i]
                              if not (running and i == SCAN) else "Show progress")
        self.next_btn.setEnabled([bool(self.input_path) or running, self.detected, True, True][i])
        self.run_btn.setEnabled(bool(self.input_path) and not running)
        self.pos_label.setText(self.footer_text(i))

    def footer_text(self, i):
        if i == SCAN:
            return "Ready to detect" if self.input_path else "Choose a scan to begin"
        if i == DETECT:
            return "Detection is running" if self.thread is not None else ""
        return "%s, %s" % (self.run.pid, self.scan_name) if self.run else ""

    def on_next(self):
        i = self.pages.currentIndex()
        if i == SCAN:
            self.go(DETECT) if self.thread is not None else self.start_run()
        elif i == REPORT:
            self.do_export("pdf")
        else:
            self.go(i + 1)

    # ---- step 1: scan --------------------------------------------------------
    def _page_scan(self):
        w = GridPage()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(56, 32, 40, 32)
        lay.setSpacing(40)
        hero = QVBoxLayout()
        hero.setSpacing(8)
        hero.addWidget(TitleArt(), 1)
        tag = label(branding.TAGLINE, "lead", wrap=True)
        tag.setAlignment(Qt.AlignCenter)
        hero.addWidget(tag)
        lay.addLayout(hero, 1)

        col = QVBoxLayout()
        col.setSpacing(16)
        self.notice = label("", "notice", wrap=True)
        col.addWidget(self.notice)
        study = QFrame()
        study.setObjectName("panel")
        s = QVBoxLayout(study)
        s.setContentsMargins(22, 20, 22, 22)
        s.setSpacing(14)
        s.addWidget(label("Choose a scan", "h0"))
        self.drop = DropZone()
        self.drop.setMinimumHeight(150)
        self.drop.clicked.connect(self.choose_input)
        self.drop.fileChosen.connect(self.set_input)
        s.addWidget(self.drop)
        row = QHBoxLayout()
        row.addWidget(label("Patient ID", "muted"))
        self.pid_edit = QLineEdit()
        self.pid_edit.setPlaceholderText("RS012")
        self.pid_edit.setAccessibleName("Patient ID")
        self.pid_edit.setToolTip("The CUDA engine only reads sub-RS*_T1w.bin, so the ID must start with RS")
        row.addWidget(self.pid_edit, 1)
        s.addLayout(row)
        self.run_btn = QPushButton("Start detection")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.start_run)
        s.addWidget(self.run_btn)
        col.addWidget(study)

        hist = QFrame()
        hist.setObjectName("panel")
        r = QVBoxLayout(hist)
        r.setContentsMargins(22, 18, 22, 18)
        r.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(label("Previous runs", "h1"))
        head.addStretch(1)
        b = QPushButton("Open folder…")
        b.clicked.connect(self.open_run)
        head.addWidget(b)
        r.addLayout(head)
        self.recent = QListWidget()
        self.recent.itemClicked.connect(lambda it: self.load_run(it.data(Qt.UserRole)))
        self.recent.itemActivated.connect(lambda it: self.load_run(it.data(Qt.UserRole)))
        r.addWidget(self.recent)
        col.addWidget(hist, 1)
        box = QWidget()
        box.setFixedWidth(470)
        col.setContentsMargins(0, 0, 0, 0)
        box.setLayout(col)
        lay.addWidget(box)
        return w

    # ---- step 2: detect ------------------------------------------------------
    def _page_detect(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(40, 32, 40, 32)
        lay.setSpacing(16)
        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(500)
        s = QVBoxLayout(left)
        s.setContentsMargins(26, 24, 26, 24)
        s.setSpacing(16)
        self.detect_title = label("Ready to detect", "h0")
        s.addWidget(self.detect_title)
        self.status_line = label("", "muted", wrap=True)
        self.status_line.setMinimumHeight(38)
        self.status_line.setAlignment(Qt.AlignTop)
        s.addWidget(self.status_line)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        s.addWidget(self.progress)
        self.stepper = StageStepper()
        self.stepper.layout().setSpacing(16)
        s.addWidget(self.stepper)
        s.addStretch(1)
        self.cancel_btn = QPushButton("Cancel detection")
        self.cancel_btn.setObjectName("danger")
        self.cancel_btn.clicked.connect(self.cancel_run)
        self.cancel_btn.hide()
        s.addWidget(self.cancel_btn)
        self.again_btn = QPushButton("Run again")
        self.again_btn.setObjectName("secondary")
        self.again_btn.clicked.connect(self.start_run)
        s.addWidget(self.again_btn)
        lay.addWidget(left)
        right = QFrame()
        right.setObjectName("panel")
        r = QVBoxLayout(right)
        r.setContentsMargins(22, 20, 22, 22)
        r.setSpacing(12)
        r.addWidget(label("Engine output", "h1"))
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        r.addWidget(self.log_box, 1)
        lay.addWidget(right, 1)
        return w

    # ---- step 3: review ------------------------------------------------------
    def _page_review(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(20, 14, 20, 14)
        lay.setSpacing(14)
        self.viewer = ViewerArea()
        v = self.viewer
        col = QVBoxLayout()
        col.setSpacing(10)

        strip = QFrame()
        strip.setObjectName("strip")
        sl = QVBoxLayout(strip)
        sl.setContentsMargins(8, 6, 8, 6)
        sl.setSpacing(6)
        r1 = QHBoxLayout()
        r1.setSpacing(4)
        sl.addLayout(r1)
        self.b_fill = tool("Tumor", "Tumor fill (O)", True, True)
        b_cont = tool("Outline", "Tumor boundary", True, True)
        b_core = tool("Core", "Inner core of the tumor", True, True)
        self.b_heat = tool("Anomaly map", "Mirror-asymmetry heat map across the brain (H)", True)
        b_cross = tool("Crosshair", "Show crosshair", True, True)
        for b, attr in ((self.b_fill, "fill"), (b_cont, "contour"), (b_core, "core"), (self.b_heat, "heat"), (b_cross, "cross")):
            b.toggled.connect(lambda on, a=attr: v.set_attr(a, on))
            r1.addWidget(b)
        r1.addSpacing(8)
        self.b_brain = tool("Brain", "Show the brain surface in 3D", True, True)
        self.b_brain.toggled.connect(lambda on: v.v3d.set_visible("brain", on))
        self.b_plane = tool("Slice plane", "Show the axial slice in 3D", True, True)
        self.b_plane.toggled.connect(v.v3d.set_plane_visible)
        r1.addWidget(self.b_brain)
        r1.addWidget(self.b_plane)
        r1.addStretch(1)
        b = tool("Find tumor", "Centre all views on the tumor (T)")
        b.clicked.connect(v.jump_to_tumor)
        r1.addWidget(b)
        b = tool("Reset", "Reset zoom and the 3D camera")
        b.clicked.connect(self.reset_views)
        r1.addWidget(b)
        more = tool("Image", "Layout, colours, window and level", True)
        r1.addWidget(more)

        extra = QWidget()
        rows = QVBoxLayout(extra)
        rows.setContentsMargins(4, 0, 4, 4)
        rows.setSpacing(8)
        ex, ex2 = QHBoxLayout(), QHBoxLayout()
        rows.addLayout(ex)
        rows.addLayout(ex2)
        self.view_box = QComboBox()
        for text, key in (("All views", "all"), ("Three slices", "row"), ("Axial only", "0"), ("Coronal only", "1"),
                          ("Sagittal only", "2"), ("3D only", "3d")):
            self.view_box.addItem(text, key)
        self.view_box.currentIndexChanged.connect(lambda _: v.apply_layout(self.view_box.currentData()))
        self.lut_box = QComboBox()
        self.lut_box.addItems(IMAGE_LUTS)
        self.lut_box.currentTextChanged.connect(v.set_lut)
        self.preset_box = QComboBox()
        self.preset_box.addItems(["Auto", "Brain tissue", "High contrast", "Full range"])
        self.preset_box.setToolTip("Window and level preset (or right-drag on any slice)")
        self.preset_box.currentTextChanged.connect(v.set_preset)
        self.style_box = QComboBox()
        self.style_box.addItems(list(TUMOR_STYLES) + ["Intensity"])
        self.style_box.setToolTip("Tumor colour. Intensity is a heat map of the values inside the lesion.")
        self.style_box.currentTextChanged.connect(lambda s: v.set_attr("tumor_style", s))
        for text, box in (("View", self.view_box), ("Image", self.lut_box), ("Contrast", self.preset_box), ("Tumor", self.style_box)):
            ex.addWidget(label(text, "faint"))
            box.setAccessibleName(text)
            ex.addWidget(box, 1)
        op = QSlider(Qt.Horizontal)
        op.setRange(5, 95)
        op.setValue(45)
        op.valueChanged.connect(lambda x: v.set_attr("opacity", x / 100))
        self.w_slider = QSlider(Qt.Horizontal)
        self.w_slider.setRange(50, 65535)
        self.l_slider = QSlider(Qt.Horizontal)
        self.l_slider.setRange(0, 65535)
        self.w_slider.valueChanged.connect(self._wl_from_sliders)
        self.l_slider.valueChanged.connect(self._wl_from_sliders)
        for text, sld in (("Opacity", op), ("Window", self.w_slider), ("Level", self.l_slider)):
            sld.setAccessibleName(text)
            sld.setMinimumWidth(50)
            ex2.addWidget(label(text, "faint"))
            ex2.addWidget(sld, 1)
        extra.hide()
        more.toggled.connect(extra.setVisible)
        sl.addWidget(extra)
        col.addWidget(strip)
        col.addWidget(v, 1)
        lay.addLayout(col, 1)
        self.results = ResultsPanel()
        lay.addWidget(self.results)
        return w

    # ---- step 4: report ------------------------------------------------------
    def _page_report(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(20, 14, 20, 14)
        lay.setSpacing(14)
        body = QWidget()
        pl = QGridLayout(body)                       # two pages side by side, the rest below
        pl.setContentsMargins(16, 16, 16, 16)
        pl.setSpacing(20)
        pl.setColumnStretch(0, 1)
        pl.setColumnStretch(3, 1)
        self.page_labels = [QLabel() for _ in range(report_export.PAGES)]
        for i, lb in enumerate(self.page_labels):
            lb.setAccessibleName("Report page %d" % (i + 1))
            pl.addWidget(lb, i // 2, 1 + i % 2, Qt.AlignTop)
        self.report_scroll = scroll(body)
        lay.addWidget(self.report_scroll, 1)

        side = QFrame()
        side.setObjectName("panel")
        side.setFixedWidth(300)
        s = QVBoxLayout(side)
        s.setContentsMargins(22, 20, 22, 22)
        s.setSpacing(10)
        s.addWidget(label("Report ready", "h0"))
        s.addWidget(label("Optional patient details. They only appear in the reports you save.", "muted", wrap=True))
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        self.patient_edits = {}
        for i, (key, text, hint) in enumerate((("name", "Patient", "Full name"), ("age_sex", "Age / sex", "54 / F"),
                                               ("referred", "Referred by", "Doctor or clinic"),
                                               ("scan_date", "Scan date", "20 Dec 2026"))):
            ed = QLineEdit()
            ed.setPlaceholderText(hint)
            ed.setAccessibleName(text)
            ed.setMaxLength(60)
            ed.textEdited.connect(lambda _: self._detail_timer.start())
            self.patient_edits[key] = ed
            form.addWidget(label(text, "muted"), i, 0)
            form.addWidget(ed, i, 1)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(350)
        self._detail_timer.timeout.connect(self.refresh_report)
        s.addLayout(form)
        s.addSpacing(8)
        grid = QGridLayout()
        grid.setSpacing(8)
        for i, (key, text) in enumerate((("pdf", "Save PDF report"), ("html", "Web page"), ("png", "Page images"),
                                         ("nifti", "Tumor mask"), ("json", "Data (JSON)"), ("folder", "Open run folder"))):
            b = QPushButton(text)
            b.setObjectName("primary" if key == "pdf" else "secondary")
            b.clicked.connect(lambda _=False, k=key: self.do_export(k))
            if key in ("pdf", "folder"):
                grid.addWidget(b, 0 if key == "pdf" else 3, 0, 1, 2)
            else:
                grid.addWidget(b, 1 + (i - 1) // 2, (i - 1) % 2)
        s.addLayout(grid)
        s.addStretch(1)
        lay.addWidget(side)
        return w

    def grab_3d(self):
        """Keep a picture of the 3D view for the report."""
        v3 = self.viewer.v3d
        if self.run is None or not v3.ok or not v3.isVisible():
            return
        path = os.path.join(self.run.run_dir, "report", "figures", "3d.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        v3.render()
        if v3.grab_png(path):
            img = QImage(path)
            self.fig3d = None if img.isNull() else img

    def refresh_report(self):
        self._detail_timer.stop()
        if self.run is None:
            return
        self._figs = self.viewer.report_figures()
        self._figs.update({"3d": self.fig3d, "scan_name": self.scan_name, "run_id": os.path.basename(self.run.run_dir),
                           "patient": {k: e.text().strip() for k, e in self.patient_edits.items()}})
        self._when = report_export.now_text()
        self._pages = [report_export.page_image(n, self.rep, self._figs, self._when) for n in range(report_export.PAGES)]
        QTimer.singleShot(0, self._fit_pages)

    def _fit_pages(self):
        if not getattr(self, "_pages", None):
            return
        r = self.devicePixelRatioF()
        vp = self.report_scroll.viewport().size()
        w = max(400, min(700, (vp.width() - 52) // 2))
        for lb, img in zip(self.page_labels, self._pages):
            pm = QPixmap.fromImage(img.scaledToWidth(int(w * r), Qt.SmoothTransformation))
            pm.setDevicePixelRatio(r)
            lb.setPixmap(pm)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.pages.currentIndex() == REPORT:
            QTimer.singleShot(0, self._fit_pages)

    # ---- viewer helpers ------------------------------------------------------
    def reset_views(self):
        for v in self.viewer.views:
            v.reset_zoom()
        self.viewer.v3d.reset_camera()

    def _wl_from_sliders(self):
        if not self._syncing:
            self.viewer.set_wl(float(self.w_slider.value()), float(self.l_slider.value()))

    def on_wl_changed(self, w, lv):
        self._syncing = True
        self.w_slider.setValue(int(w))
        self.l_slider.setValue(int(lv))
        self._syncing = False

    # ---- input ---------------------------------------------------------------
    def append_log(self, text):
        self.log_box.appendPlainText(text)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = e.mimeData().urls()[0].toLocalFile()
        if os.path.isdir(p):
            self.load_run(p)
        else:
            self.set_input(p)

    def choose_input(self):
        p, _ = QFileDialog.getOpenFileName(self, "Choose T1w scan", "", "Scans (*.nii *.nii.gz *.bin);;All files (*)")
        if p:
            self.set_input(os.path.normpath(p))

    def set_input(self, path):
        if self.thread is not None:
            QMessageBox.information(self, "Detection is running", "Wait for this scan to finish, or cancel it, first.")
            return
        try:
            kind = pipeline.input_kind(path)
        except ValueError as exc:
            QMessageBox.warning(self, "Unsupported file", str(exc))
            return
        self.input_path, self.input_type = path, kind
        self.drop.set_file(path, {"nifti": "NIfTI scan: all four stages will run",
                                  "preprocessed": "Exported .bin: alignment and detection will run",
                                  "aligned": "Aligned .bin: only detection will run"}[kind])
        self.pid_edit.setText(pipeline.guess_pid(path))
        self._reset_stages()
        self.go(SCAN)

    def _reset_stages(self):
        self.detected = False
        self.stepper.reset()
        for k in {"preprocessed": ["preprocess"], "aligned": ["preprocess", "align"]}.get(self.input_type, []):
            self.stepper.set(k, "skipped")
        self.progress.setValue(0)
        self.detect_title.setText("Ready to detect")
        self.status_line.setText(os.path.basename(self.input_path))
        self.again_btn.setText("Start detection")

    def check_settings(self):
        probs = pipeline.check_config(self.cfg)
        self.notice.setVisible(bool(probs))
        if probs:
            self.notice.setText(("Detection cannot run on this PC yet:\n" if pipeline.BUNDLED else
                                 "Open Settings before your first scan:\n") + "\n".join(probs))

    def edit_settings(self):
        dlg = SettingsDialog(self.cfg, self)
        if dlg.exec():
            self.cfg = dlg.values()
            pipeline.save_config(self.cfg)
            self.append_log("Settings saved to %s" % pipeline.CONFIG_PATH)
            self.refresh_recent()
            self.check_settings()

    # ---- run -----------------------------------------------------------------
    def start_run(self):
        if self.thread is not None:
            return
        pid = self.pid_edit.text().strip()
        if not self.input_path or not os.path.isfile(self.input_path):
            QMessageBox.information(self, "No scan", "Drop or choose a scan first.")
            return
        if not pipeline.valid_pid(pid):
            QMessageBox.warning(self, "Patient ID", "The CUDA engine only reads files named sub-RS*_T1w.bin, "
                                "so the ID must start with RS (for example RS012).")
            return
        probs = pipeline.check_config(self.cfg)
        if probs:
            if pipeline.BUNDLED:
                QMessageBox.warning(self, "Cannot start detection", "• " + "\n• ".join(probs))
            else:
                QMessageBox.warning(self, "Settings", "Fix these in Settings first:\n\n• " + "\n• ".join(probs))
                self.edit_settings()
            return
        self._reset_stages()
        self.detect_title.setText("Detecting in %s" % pid)
        self.cancel_btn.show()
        self.again_btn.hide()
        self.log_box.clear()
        self.status_line.setText("Starting…")
        self.thread = QThread(self)
        self.worker = Worker(dict(self.cfg), self.input_path, pid)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.append_log)
        self.worker.log.connect(self.on_log_line)
        self.worker.stage.connect(self.on_stage)
        self.worker.finished.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.thread.start()
        self.go(DETECT)

    def on_log_line(self, s):
        self.status_line.setText(s.strip()[:110])

    def cancel_run(self):
        if self.worker:
            self.worker.pipe.cancel()
            self.status_line.setText("Cancelling after the current step…")

    def on_stage(self, key, state):
        self.stepper.set(key, state)
        self.progress.setValue(int(100 * self.stepper.progress()))

    def _end_thread(self):
        self.thread.quit()
        self.thread.wait()
        self.thread = self.worker = None
        self.cancel_btn.hide()
        self.again_btn.setText("Run again")
        self.again_btn.show()

    def on_finished(self, run_dir):
        self._end_thread()
        self.detected = True
        self.progress.setValue(100)
        self.detect_title.setText("Detection finished")
        self.status_line.setText("Results saved in " + os.path.basename(run_dir))
        self.refresh_recent()
        self.load_run(run_dir)

    def on_failed(self, msg, cancelled):
        self._end_thread()
        self.stepper.fail_running("cancelled" if cancelled else "failed")
        self.detect_title.setText("Detection cancelled" if cancelled else "Detection failed")
        self.status_line.setText("No results were saved." if cancelled else msg[:160])
        self.update_nav()
        if not cancelled:
            QMessageBox.critical(self, "Pipeline failed", msg)

    def closeEvent(self, e):
        if self.thread is not None:
            self.worker.pipe.cancel()
            self.thread.quit()
            self.thread.wait(15000)
        super().closeEvent(e)

    # ---- runs ----------------------------------------------------------------
    def refresh_recent(self):
        self.recent.clear()
        runs = [d for d in sorted(glob.glob(os.path.join(self.cfg.get("work_dir", ""), "runs", "*")), reverse=True)
                if os.path.isdir(d)]
        for d in runs[:30]:
            name = os.path.basename(d)
            pid, _, stamp = name.partition("_")
            vol = "not finished"
            rj = glob.glob(os.path.join(d, "report", "*.json"))
            if rj:
                try:
                    with open(rj[0], encoding="utf-8") as f:
                        vol = "%.2f mL" % json.load(f)["observed_volume_ml"]
                except (OSError, ValueError, KeyError):
                    pass
            try:
                when = _dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S").strftime("%d %b  %H:%M")
            except ValueError:
                when = stamp
            it = QListWidgetItem("%s    %s    %s" % (pid, when, vol))
            it.setData(Qt.UserRole, d)
            it.setToolTip(d)
            self.recent.addItem(it)
        if not runs:
            it = QListWidgetItem("No runs yet")
            it.setFlags(Qt.NoItemFlags)
            self.recent.addItem(it)

    def open_run(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a run folder", os.path.join(self.cfg.get("work_dir", ""), "runs"))
        if d:
            self.load_run(d)

    def load_run(self, run_dir):
        if not run_dir:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            run = analysis.Run(run_dir)
            _ = run.anomaly
            rep = analysis.build_report(run, analysis.load_demo(self.cfg.get("demographics_csv")))
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Cannot open run", "%s\n\n%s" % (run_dir, exc))
            return
        self.run, self.rep = run, rep
        for ed in self.patient_edits.values():       # never carry one patient's details over to another
            ed.clear()
        src = (self.run.pre_meta or {}).get("source") or os.path.basename(self.run.aligned_path)
        self.scan_name = os.path.basename(src)
        self.fig3d = None
        self.pages.setCurrentIndex(REVIEW)           # the 3D widget must be visible before it gets data
        self.viewer.set_run(self.run)
        self.preset_box.blockSignals(True)
        self.preset_box.setCurrentText("Auto")
        self.preset_box.blockSignals(False)
        self.viewer.v3d.set_visible("brain", self.b_brain.isChecked())
        self.viewer.v3d.set_plane_visible(self.b_plane.isChecked())
        self.results.show_report(self.rep)
        self.setWindowTitle("%s by %s: %s" % (APP_NAME, branding.GROUP, self.run.pid))
        QApplication.restoreOverrideCursor()
        self.go(REVIEW)

    # ---- export --------------------------------------------------------------
    def do_export(self, kind):
        if not self.run:
            return
        if self._detail_timer.isActive():            # details typed a moment ago
            self.refresh_report()
        rdir = os.path.join(self.run.run_dir, "report")
        os.makedirs(rdir, exist_ok=True)
        pid = self.run.pid
        try:
            if kind == "folder":
                QDesktopServices.openUrl(QUrl.fromLocalFile(self.run.run_dir))
                return
            if kind == "pdf":
                path = os.path.join(rdir, "%s_report.pdf" % pid)
                report_export.export_pdf(self.rep, self._figs, self._when, path)
            elif kind == "html":
                path = os.path.join(rdir, "%s_report.html" % pid)
                report_export.export_html(report_export.build_html(self.rep, self._figs, self._when), path)
            elif kind == "nifti":
                path = os.path.join(rdir, "%s_tumor_mask.nii.gz" % pid)
                report_export.export_nifti(self.run, path)
            elif kind == "json":
                path = os.path.join(rdir, "%s.json" % pid)
                report_export.export_json(self.rep, path)
            else:
                for n, img in enumerate(self._pages, 1):
                    path = os.path.join(rdir, "%s_report_page%d.png" % (pid, n))
                    img.save(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.pos_label.setText("Saved %s" % path)
        if kind in ("pdf", "html"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def log_errors_to_file():
    """The installed app has no console, so unexpected errors go to a log file next to its settings."""
    folder = os.path.dirname(pipeline.CONFIG_PATH)
    os.makedirs(folder, exist_ok=True)
    f = open(os.path.join(folder, "error.log"), "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or f
    sys.stderr = sys.stderr or f


def main():
    if pipeline.BUNDLED:
        log_errors_to_file()
    if sys.platform == "win32":                      # own taskbar icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TheMedics.HemiSight")
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    w = MainWindow()
    w.showMaximized()
    if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        w.load_run(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
