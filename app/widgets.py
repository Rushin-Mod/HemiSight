"""Custom widgets: cards, stat tiles, gauge, bars, pipeline stepper, drop zone."""
import math
import os
import time

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QVBoxLayout,
                               QWidget, QWidgetItem)

from theme import C


def label(text, obj=None, wrap=False):
    lb = QLabel(text)
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    return lb


class Card(QFrame):
    def __init__(self, title=None, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 12, 14, 14)
        self.lay.setSpacing(8)
        if title:
            self.lay.addWidget(label(title.upper(), "h2"))

    def add(self, w, stretch=0):
        if isinstance(w, QLayout):
            self.lay.addLayout(w)
        else:
            self.lay.addWidget(w, stretch)
        return w


# ----------------------------------------------------------------------------
class FlowLayout(QLayout):
    """Wrapping layout for chips."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self.items = []
        self.sp = spacing

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._do(QRectF(0, 0, w, 0), True)

    def setGeometry(self, r):
        super().setGeometry(r)
        self._do(QRectF(r), False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self.items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _do(self, r, test):
        x, y, lh = r.x(), r.y(), 0
        for it in self.items:
            hint = it.sizeHint()
            if x + hint.width() > r.right() and lh > 0:
                x, y, lh = r.x(), y + lh + self.sp, 0
            if not test:
                it.setGeometry(QRectF(x, y, hint.width(), hint.height()).toRect())
            x += hint.width() + self.sp
            lh = max(lh, hint.height())
        return int(y + lh - r.y())

    def clear(self):
        while self.items:
            it = self.items.pop()
            if it.widget():
                it.widget().deleteLater()


# ----------------------------------------------------------------------------
class StatTile(QFrame):
    def __init__(self, title, value="-", sub="", color=None):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(2)
        lay.addWidget(label(title.upper(), "h2"))
        self.value = label(value, "value")
        if color:
            self.value.setStyleSheet("color:%s" % color)
        self.sub = label(sub, "faint")
        lay.addWidget(self.value)
        lay.addWidget(self.sub)

    def set(self, value, sub=""):
        self.value.setText(value)
        self.sub.setText(sub)


# ----------------------------------------------------------------------------
class Gauge(QWidget):
    """Arc gauge 0..1."""

    def __init__(self, size=150, caption=""):
        super().__init__()
        self.v = None
        self.caption = caption
        self.setFixedSize(size, int(size * 0.78))

    def set(self, v, caption=None):
        self.v = v
        if caption is not None:
            self.caption = caption
        self.update()

    @staticmethod
    def color_for(v):
        return QColor(C["bad"] if v < 0.4 else C["warn"] if v < 0.7 else C["ok"])

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        pad = 12
        rect = QRectF(pad, pad, w - 2 * pad, w - 2 * pad)
        pen = QPen(QColor(C["border"]), 11, Qt.SolidLine, Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, 210 * 16, -240 * 16)
        if self.v is not None:
            pen.setColor(self.color_for(self.v))
            p.setPen(pen)
            p.drawArc(rect, 210 * 16, int(-240 * 16 * max(0.0, min(1.0, self.v))))
        p.setPen(QColor(C["text"]))
        f = QFont(self.font())
        f.setPointSizeF(20)
        f.setBold(True)
        p.setFont(f)
        txt = "--" if self.v is None else "%d" % round(self.v * 100)
        p.drawText(QRectF(0, rect.center().y() - 22, w, 34), Qt.AlignCenter, txt)
        f.setPointSizeF(8)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor(C["muted"]))
        p.drawText(QRectF(0, rect.center().y() + 10, w, 18), Qt.AlignCenter, self.caption)


# ----------------------------------------------------------------------------
class BarList(QWidget):
    """Labelled horizontal bars (value 0..1)."""

    def __init__(self, color=None):
        super().__init__()
        self.rows = []
        self.color = color or C["accent"]
        self.setMinimumHeight(10)

    def set_rows(self, rows):
        """rows: list of (label, fraction 0..1, right text[, colour])"""
        self.rows = rows
        self.setMinimumHeight(len(rows) * 24 + 4)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        lw, rw = 92, 52
        for i, row in enumerate(self.rows):
            name, frac, rtxt = row[:3]
            col = QColor(row[3] if len(row) > 3 else self.color)
            y = i * 24 + 4
            p.setPen(QColor(C["text"]))
            p.drawText(QRectF(0, y, lw, 16), Qt.AlignVCenter | Qt.AlignLeft, name)
            bar = QRectF(lw, y + 5, max(w - lw - rw, 10), 7)
            path = QPainterPath()
            path.addRoundedRect(bar, 3.5, 3.5)
            p.fillPath(path, QColor(C["card2"]))
            if frac > 0:
                fill = QRectF(bar.x(), bar.y(), max(bar.width() * min(frac, 1.0), 4), bar.height())
                path = QPainterPath()
                path.addRoundedRect(fill, 3.5, 3.5)
                p.fillPath(path, col)
            p.setPen(QColor(C["muted"]))
            p.drawText(QRectF(w - rw, y, rw, 16), Qt.AlignVCenter | Qt.AlignRight, rtxt)


# ----------------------------------------------------------------------------
class StageRow(QWidget):
    ICON = {"pending": "○", "running": "◉", "done": "✓", "skipped": "–", "failed": "✕", "cancelled": "■"}
    COLOR = {"pending": C["faint"], "running": C["accent"], "done": C["ok"], "skipped": C["faint"],
             "failed": C["bad"], "cancelled": C["warn"]}

    def __init__(self, title, sub):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        self.icon = QLabel()
        self.icon.setFixedWidth(22)
        self.icon.setAlignment(Qt.AlignCenter)
        txt = QVBoxLayout()
        txt.setSpacing(0)
        self.title = QLabel(title)
        self.sub = label(sub, "faint", wrap=True)
        txt.addWidget(self.title)
        txt.addWidget(self.sub)
        self.time = label("", "faint")
        lay.addWidget(self.icon)
        lay.addLayout(txt, 1)
        lay.addWidget(self.time)
        self.t0 = None
        self.set_state("pending")

    def set_state(self, state):
        self.state = state
        self.icon.setText(self.ICON[state])
        self.icon.setStyleSheet("color:%s; font-size:13pt; font-weight:700" % self.COLOR[state])
        self.title.setStyleSheet("color:%s; font-weight:%s" % (
            C["text"] if state in ("running", "done") else C["muted"], 600 if state == "running" else 400))
        if state == "running":
            self.t0 = time.time()
        elif state == "pending":
            self.t0 = None
            self.time.setText("")
        elif state == "skipped":
            self.time.setText("skipped")
        self.tick()

    def tick(self):
        if self.t0 is not None and self.state in ("running", "done", "failed", "cancelled"):
            if self.state == "running":
                self.time.setText("%.0f s" % (time.time() - self.t0))
            elif self.state == "done" and not self.time.text().endswith("s "):
                self.time.setText("%.1f s " % (time.time() - self.t0))
                self.t0 = None


class StageStepper(QWidget):
    STAGES = [
        ("preprocess", "Preprocess", "Resample · N4 · skull strip · MSP · Nyul"),
        ("align", "Canonical alignment", "2–98% bounding-box affine to 192×224×192"),
        ("detect", "CUDA detection", "Atlas z-score · asymmetry · region growing"),
        ("report", "Analysis & report", "Metrics, lobes, confidence, exports"),
    ]

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.rows = {}
        for key, t, s in self.STAGES:
            r = StageRow(t, s)
            self.rows[key] = r
            lay.addWidget(r)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: [r.tick() for r in self.rows.values()])
        self.timer.start(500)

    def reset(self):
        for r in self.rows.values():
            r.set_state("pending")

    def set(self, key, state):
        if key in self.rows:
            self.rows[key].set_state(state)

    def fail_running(self, state="failed"):
        for r in self.rows.values():
            if r.state == "running":
                r.set_state(state)

    def progress(self):
        done = sum(r.state in ("done", "skipped") for r in self.rows.values())
        run = sum(r.state == "running" for r in self.rows.values())
        return (done + 0.5 * run) / len(self.rows)


# ----------------------------------------------------------------------------
class DropZone(QFrame):
    """Click or drop a scan file."""
    fileChosen = Signal(str)
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(92)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        self.icon = QLabel("⇪")
        self.icon.setAlignment(Qt.AlignCenter)
        self.icon.setStyleSheet("font-size:20pt; color:%s" % C["accent"])
        self.text = QLabel("Drop a T1w scan or click to browse")
        self.text.setAlignment(Qt.AlignCenter)
        self.text.setWordWrap(True)
        self.sub = label(".nii · .nii.gz · exported / aligned .bin", "faint")
        self.sub.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.icon)
        lay.addWidget(self.text)
        lay.addWidget(self.sub)
        self._hover(False)

    def _hover(self, on):
        self.setStyleSheet("DropZone { background:%s; border:1.5px dashed %s; border-radius:10px; }"
                           % ("#352a12" if on else C["card"], C["accent"] if on else C["border"]))

    def set_file(self, path, kind_text):
        self.icon.setText("✓")
        self.text.setWordWrap(False)
        name = self.text.fontMetrics().elidedText(os.path.basename(path), Qt.ElideMiddle, max(120, self.width() - 40))
        self.text.setText("<b>%s</b>" % name)
        self.text.setToolTip(path)
        self.sub.setText(kind_text)

    def mousePressEvent(self, e):
        self.clicked.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._hover(True)

    def dragLeaveEvent(self, e):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        urls = e.mimeData().urls()
        if urls:
            self.fileChosen.emit(urls[0].toLocalFile())
