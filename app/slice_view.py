"""Fast orthogonal slice views (pyqtgraph) with window/level, overlays and synced crosshair.

Mouse:  left click/drag = move crosshair   right drag = window/level
        wheel = change slice               Ctrl+wheel = zoom   middle drag = pan
        double-click = maximise / restore this view
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QLabel, QWidget
from scipy import ndimage as ndi

from theme import C

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)


def _lut(name):
    x = np.linspace(0, 1, 256)
    if name == "Bone":
        r = np.clip(x * 0.875 + np.clip(x - 0.75, 0, 1) * 0.5, 0, 1)
        g = np.clip(x * 0.875 + np.clip(x - 0.375, 0, 1) * 0.2, 0, 1)
        b = np.clip(x * 0.875 + np.clip(x, 0, 0.375) * 0.333, 0, 1)
        rgb = np.stack([r, g, b], 1)
    elif name == "Inverted":
        rgb = np.stack([1 - x] * 3, 1)
    elif name == "Hot iron":
        rgb = np.stack([np.clip(3 * x, 0, 1), np.clip(3 * x - 1, 0, 1), np.clip(3 * x - 2, 0, 1)], 1)
    else:
        rgb = np.stack([x] * 3, 1)
    rgb[0] = 0.0                     # keep the background (and anything below the window) black
    return (rgb * 255).astype(np.uint8)


IMAGE_LUTS = ["Gray", "Bone", "Inverted", "Hot iron"]
TUMOR_STYLES = {
    "Coral": (255, 90, 60),
    "Crimson": (230, 30, 70),
    "Lime": (120, 230, 60),
    "Cyan": (40, 210, 240),
    "Magenta": (230, 70, 230),
}


def _heat_rgb(t):
    """t in [0,1] -> 'inferno'-like RGB float array."""
    stops = np.array([[0.0, 0.0, 0.0], [0.34, 0.06, 0.43], [0.73, 0.21, 0.33],
                      [0.98, 0.55, 0.04], [0.99, 1.0, 0.64]])
    pos = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(pos.astype(int), len(stops) - 2)
    f = (pos - i)[..., None]
    return stops[i] * (1 - f) + stops[i + 1] * f


class _VB(pg.ViewBox):
    def __init__(self, owner):
        super().__init__(lockAspect=True, enableMenu=False)
        self.owner = owner
        self.setMouseEnabled(False, False)
        self._wl_start = None

    def wheelEvent(self, ev, axis=None):
        if ev.modifiers() & Qt.ControlModifier:
            self.setMouseEnabled(True, True)
            super().wheelEvent(ev, axis)
            self.setMouseEnabled(False, False)
        else:
            d = ev.delta() if hasattr(ev, "delta") else ev.angleDelta().y()
            self.owner.step.emit(self.owner.axis, 1 if d > 0 else -1)
            ev.accept()

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            if ev.double():
                self.owner.maximise.emit(self.owner.axis)
            else:
                self.owner._emit_point(self.mapSceneToView(ev.scenePos()))
            ev.accept()

    def mouseDragEvent(self, ev, axis=None):
        b = ev.button()
        if b == Qt.LeftButton:
            self.owner._emit_point(self.mapSceneToView(ev.scenePos()))
            ev.accept()
        elif b == Qt.RightButton:
            if ev.isStart():
                self._wl_start = ev.buttonDownScreenPos()
            d = ev.screenPos() - ev.lastScreenPos()
            self.owner.wl_drag.emit(float(d.x()), float(-d.y()))
            ev.accept()
        elif b == Qt.MiddleButton:
            tr = self.mapToView(ev.pos()) - self.mapToView(ev.lastPos())
            self.translateBy(x=-tr.x(), y=-tr.y())
            ev.accept()


class SliceView(QWidget):
    clicked = Signal(int, float, float)      # axis, row, col (voxel units)
    step = Signal(int, int)
    wl_drag = Signal(float, float)
    maximise = Signal(int)
    hover = Signal(int, float, float)

    NAMES = {0: "AXIAL", 1: "CORONAL", 2: "SAGITTAL"}
    SIDES = {0: ("R", "L", "A", "P"), 1: ("R", "L", "S", "I"), 2: ("A", "P", "S", "I")}

    def __init__(self, axis, parent=None):
        super().__init__(parent)
        self.axis = axis
        self.gv = pg.GraphicsView(self)
        self.gv.setBackground(C["viewer"])
        self.vb = _VB(self)
        self.gv.setCentralItem(self.vb)
        self.base = pg.ImageItem()
        self.heat = pg.ImageItem()
        self.ovl = pg.ImageItem()
        for it in (self.base, self.heat, self.ovl):
            self.vb.addItem(it)
        pen = QPen(QColor(C["accent2"]))
        pen.setCosmetic(True)
        pen.setWidthF(1.0)
        pen.setStyle(Qt.DashLine)
        self.hl = pg.InfiniteLine(angle=0, pen=pen, movable=False)
        self.vl = pg.InfiniteLine(angle=90, pen=pen, movable=False)
        self.vb.addItem(self.hl)
        self.vb.addItem(self.vl)
        self.sc = (1.0, 1.0)
        self.shape = None
        self.flip_lr = True                 # radiological: patient right on screen left, anterior left on sagittal
        self.gv.scene().sigMouseMoved.connect(self._on_move)

        def corner(txt, style="color:%s; font-weight:700; font-size:10pt" % C["muted"]):
            lb = QLabel(txt, self)
            lb.setStyleSheet("background:transparent; " + style)
            lb.setAttribute(Qt.WA_TransparentForMouseEvents)
            return lb
        self.lbl_name = corner(self.NAMES[axis], "color:%s; font-weight:800; font-size:9pt; letter-spacing:1px" % C["accent"])
        self.lbl_info = corner("", "color:%s; font-size:8.5pt; font-family:Consolas, monospace" % C["muted"])
        self.lbl_wl = corner("", "color:%s; font-size:8.5pt; font-family:Consolas, monospace" % C["faint"])
        s = self.SIDES[axis]
        self.lbl_l, self.lbl_r, self.lbl_t, self.lbl_b = (corner(x) for x in s)
        self.setMinimumSize(160, 160)

    # geometry --------------------------------------------------------------
    def resizeEvent(self, e):
        self.gv.setGeometry(0, 0, self.width(), self.height())
        self._place_labels()
        super().resizeEvent(e)

    def _place_labels(self):
        w, h = self.width(), self.height()
        self.lbl_name.move(10, 8)
        self.lbl_name.adjustSize()
        self.lbl_info.adjustSize()
        self.lbl_info.move(w - self.lbl_info.width() - 10, 8)
        self.lbl_wl.adjustSize()
        self.lbl_wl.move(10, h - self.lbl_wl.height() - 6)
        for lb in (self.lbl_l, self.lbl_r, self.lbl_t, self.lbl_b):
            lb.adjustSize()
        self.lbl_l.move(8, h // 2 - 8)
        self.lbl_r.move(w - self.lbl_r.width() - 8, h // 2 - 8)
        self.lbl_t.move(w // 2 - 4, 26)
        self.lbl_b.move(w // 2 - 4, h - 24)

    def _to_view(self, r, c):
        x = (self.shape[1] - 1 - c) if self.flip_lr else c
        return QPointF((x + 0.5) * self.sc[1], (r + 0.5) * self.sc[0])

    def _from_view(self, pt):
        r = pt.y() / self.sc[0] - 0.5
        x = pt.x() / self.sc[1] - 0.5
        c = (self.shape[1] - 1 - x) if self.flip_lr else x
        return r, c

    def _emit_point(self, pt):
        if self.shape is None:
            return
        r, c = self._from_view(pt)
        self.clicked.emit(self.axis, r, c)

    def _on_move(self, pos):
        if self.shape is None:
            return
        pt = self.vb.mapSceneToView(pos)
        r, c = self._from_view(pt)
        if 0 <= r < self.shape[0] and 0 <= c < self.shape[1]:
            self.hover.emit(self.axis, r, c)

    # content ---------------------------------------------------------------
    def set_geometry(self, shape2d, spacing_rc):
        first = self.shape != tuple(shape2d)
        self.shape = tuple(shape2d)
        self.sc = spacing_rc
        self._img_rect = QRectF(0, 0, shape2d[1] * spacing_rc[1], shape2d[0] * spacing_rc[0])
        if first:
            self.reset_zoom()

    def reset_zoom(self):
        if self.shape:
            self.vb.setRange(QRectF(0, 0, self.shape[1] * self.sc[1], self.shape[0] * self.sc[0]), padding=0.02)

    def render_slice(self, gray, levels, lut, heat_rgba, ovl_rgba, cross_rc, show_cross, info, wl_text):
        if self.flip_lr:
            gray = gray[:, ::-1]
            heat_rgba = heat_rgba[:, ::-1] if heat_rgba is not None else None
            ovl_rgba = ovl_rgba[:, ::-1] if ovl_rgba is not None else None
        self.base.setImage(gray, levels=levels, lut=lut, autoLevels=False)
        if heat_rgba is not None:
            self.heat.setImage(heat_rgba, autoLevels=False, levels=(0, 255))
            self.heat.setVisible(True)
        else:
            self.heat.setVisible(False)
        if ovl_rgba is not None:
            self.ovl.setImage(ovl_rgba, autoLevels=False, levels=(0, 255))
            self.ovl.setVisible(True)
        else:
            self.ovl.setVisible(False)
        for it in (self.base, self.heat, self.ovl):
            if it.image is not None:
                it.setRect(self._img_rect)          # must follow setImage (rect maps the current image size)
        p = self._to_view(*cross_rc)
        self.hl.setPos(p.y())
        self.vl.setPos(p.x())
        self.hl.setVisible(show_cross)
        self.vl.setVisible(show_cross)
        self.lbl_info.setText(info)
        self.lbl_wl.setText(wl_text)
        self._place_labels()


# ----------------------------------------------------------------------------
def make_overlay(m, core, color, opacity, fill=True, contour=True, show_core=True, intensity=None):
    """RGBA uint8 overlay for one slice."""
    out = np.zeros(m.shape + (4,), dtype=np.uint8)
    if not m.any():
        return out
    if fill:
        if color == "Intensity":
            t = np.zeros(m.shape, np.float32)
            if intensity is not None:
                v = intensity[m].astype(np.float32)
                lo, hi = (np.percentile(v, 2), np.percentile(v, 98)) if v.size > 4 else (v.min(), v.max() + 1)
                t[m] = np.clip((v - lo) / max(hi - lo, 1), 0, 1)
            rgb = (_heat_rgb(0.25 + 0.75 * t) * 255).astype(np.uint8)
            out[m, :3] = rgb[m]
        else:
            out[m, :3] = TUMOR_STYLES.get(color, TUMOR_STYLES["Coral"])
        out[m, 3] = int(255 * opacity)
        if show_core and core is not None and core.any() and color != "Intensity":
            out[core, :3] = (255, 176, 32)
            out[core, 3] = int(255 * min(1.0, opacity + 0.15))
    if contour:
        edge = m & ~ndi.binary_erosion(m)
        out[edge] = (255, 228, 92, 255)
        if show_core and core is not None and core.any():
            ce = core & ~ndi.binary_erosion(core)
            out[ce] = (52, 211, 153, 230)
    return out


def make_heat(anom, mask_brain, thr, opacity):
    """Anomaly heat map RGBA (values above thr, 0..1 scaled)."""
    out = np.zeros(anom.shape + (4,), dtype=np.uint8)
    sel = (anom > thr) & mask_brain
    if sel.any():
        t = np.clip((anom - thr) / max(1e-6, 1.0 - thr), 0, 1)
        rgb = (_heat_rgb(0.35 + 0.65 * t) * 255).astype(np.uint8)
        out[sel, :3] = rgb[sel]
        out[sel, 3] = (np.clip(0.25 + t[sel], 0, 1) * 255 * opacity).astype(np.uint8)
    return out
