"""App name, team name and logo in one place. Change these and the whole app and report follow.

The logo was cut into parts so that its fine lines stay clear at every size:
  logo.png        brain and lettering together, used large on the start screen
  logo_brain.png  the brain drawing alone
  logo_word.png   the HemiSight lettering alone
  background.png  the wavy grid behind the start screen
  logo_grid.png   a strip of the same grid, used behind the report letterhead
All logo parts have a transparent background. The amber parts only read well on a dark background, so always draw them on one.
"""
import os

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap

APP_NAME = "HemiSight"
TAGLINE = "Brain tumor detection and 3D analysis from T1-weighted MRI"
GROUP = "The Medics"
DARK = "#0f0e0c"                     # the logo's own background

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_cache = {}


def image(name):
    """An asset by short name: logo, logo_brain, logo_word, logo_grid or background."""
    if name not in _cache:
        _cache[name] = QImage(os.path.join(ASSETS, name + ".png"))
    return _cache[name]


def draw(p, name, rect):
    """Fit an asset inside rect, centred. Shrinks it smoothly first, so thin lines do not break up."""
    img = image(name)
    if img.isNull():
        return
    s = min(rect.width() / img.width(), rect.height() / img.height())
    w, h = img.width() * s, img.height() * s
    px = int(round(w * p.worldTransform().m11() * p.device().devicePixelRatioF()))
    if 0 < px < img.width():
        img = img.scaledToWidth(px, Qt.SmoothTransformation)
    p.drawImage(QRectF(rect.center().x() - w / 2, rect.center().y() - h / 2, w, h), img)


def pixmap(name, height, dpr=2.0):
    """An asset as a pixmap with the given height."""
    img = image(name)
    width = height * img.width() / max(img.height(), 1)
    pm = QPixmap(max(1, int(width * dpr)), int(height * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
    draw(p, name, QRectF(0, 0, width, height))
    p.end()
    return pm


def icon():
    """Window and taskbar icon: the brain on a dark tile. Small sizes get stronger lines."""
    ic = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(DARK))
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.18, size * 0.18)
        pad = size * 0.05
        for _ in range(2 if size <= 48 else 1):
            draw(p, "logo_brain", QRectF(pad, pad, size - 2 * pad, size - 2 * pad))
        p.end()
        ic.addPixmap(QPixmap.fromImage(img))
    return ic
