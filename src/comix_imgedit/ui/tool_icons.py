"""Crisp procedural vector icons and Paint-style tool cursors for Comix Fix.

All icons are rendered via QPainter vector geometry (zero external asset files
required, crisp at any DPI, and cached in memory for zero per-frame overhead).
"""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QCursor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)


def _draw_tool_glyph(painter: QPainter, name: str, size: float, accent: QColor) -> None:
    """Draw a recognizable, high-contrast vector tool icon in [0, size] x [0, size]."""
    s = float(size)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    fg = QColor("#f1f5f9")
    muted = QColor("#94a3b8")
    lw = max(1.35, s * 0.095)

    if name == "fog_brush":
        # Angled paintbrush: handle + metallic ferrule + bright cyan bristle tip
        handle = QPainterPath()
        handle.moveTo(s * 0.86, s * 0.14)
        handle.lineTo(s * 0.50, s * 0.50)
        handle.lineTo(s * 0.58, s * 0.58)
        handle.lineTo(s * 0.92, s * 0.22)
        handle.closeSubpath()
        painter.setPen(QPen(QColor("#0f172a"), lw * 0.7))
        painter.setBrush(QColor("#cbd5e1"))
        painter.drawPath(handle)

        # Ferrule band
        painter.setPen(
            QPen(QColor("#64748b"), lw * 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap)
        )
        painter.drawLine(QPointF(s * 0.44, s * 0.46), QPointF(s * 0.56, s * 0.58))

        # Soft bristle teardrop tip
        tip = QPainterPath()
        tip.moveTo(s * 0.43, s * 0.50)
        tip.cubicTo(s * 0.25, s * 0.54, s * 0.22, s * 0.75, s * 0.12, s * 0.86)
        tip.cubicTo(s * 0.30, s * 0.86, s * 0.48, s * 0.78, s * 0.52, s * 0.59)
        tip.closeSubpath()
        painter.setPen(QPen(QColor("#0f172a"), lw * 0.65))
        painter.setBrush(accent)
        painter.drawPath(tip)

    elif name == "fog_eraser":
        # Dual-tone angled rubber eraser block + wipe line
        painter.save()
        painter.translate(s * 0.50, s * 0.48)
        painter.rotate(-35.0)
        body = QRectF(-s * 0.34, -s * 0.18, s * 0.68, s * 0.36)
        pink = QRectF(-s * 0.34, -s * 0.18, s * 0.42, s * 0.36)
        white = QRectF(s * 0.08, -s * 0.18, s * 0.26, s * 0.36)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f87171"))
        painter.drawRoundedRect(pink, s * 0.06, s * 0.06)
        painter.setBrush(QColor("#f8fafc"))
        painter.drawRoundedRect(white, s * 0.04, s * 0.04)
        painter.setPen(QPen(QColor("#0f172a"), lw * 0.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(body, s * 0.06, s * 0.06)
        painter.restore()
        # Ground wipe underline
        painter.setPen(QPen(QColor("#fca5a5"), lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.18, s * 0.85), QPointF(s * 0.84, s * 0.85))

    elif name == "fog_cloud":
        # Puffy cloud stamp silhouette
        path = QPainterPath()
        path.addEllipse(QPointF(s * 0.50, s * 0.56), s * 0.28, s * 0.22)
        path.addEllipse(QPointF(s * 0.30, s * 0.60), s * 0.18, s * 0.16)
        path.addEllipse(QPointF(s * 0.70, s * 0.60), s * 0.18, s * 0.16)
        path.addEllipse(QPointF(s * 0.42, s * 0.38), s * 0.19, s * 0.18)
        path.addEllipse(QPointF(s * 0.60, s * 0.40), s * 0.17, s * 0.16)
        path = path.simplified()
        painter.setPen(QPen(accent, lw * 0.9))
        painter.setBrush(QColor(240, 249, 255, 225))
        painter.drawPath(path)

    elif name == "fog_circle":
        r = s * 0.34
        painter.setPen(QPen(accent, lw, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 42))
        painter.drawEllipse(QPointF(s * 0.5, s * 0.5), r, r)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fg)
        painter.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.07, s * 0.07)

    elif name == "ellipse":
        painter.setPen(QPen(accent, lw))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 36))
        painter.drawEllipse(QRectF(s * 0.12, s * 0.25, s * 0.76, s * 0.50))

    elif name == "polygon":
        pts = QPolygonF(
            [
                QPointF(s * 0.24, s * 0.22),
                QPointF(s * 0.78, s * 0.18),
                QPointF(s * 0.84, s * 0.66),
                QPointF(s * 0.50, s * 0.84),
                QPointF(s * 0.16, s * 0.62),
            ]
        )
        painter.setPen(QPen(accent, lw))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 36))
        painter.drawPolygon(pts)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fg)
        for p in pts:
            painter.drawEllipse(p, s * 0.065, s * 0.065)

    elif name == "freehand":
        # Freehand lasso loop + pencil tip
        p = QPainterPath()
        p.moveTo(s * 0.26, s * 0.66)
        p.cubicTo(s * 0.08, s * 0.42, s * 0.26, s * 0.14, s * 0.54, s * 0.20)
        p.cubicTo(s * 0.84, s * 0.26, s * 0.88, s * 0.60, s * 0.62, s * 0.72)
        p.cubicTo(s * 0.46, s * 0.78, s * 0.34, s * 0.74, s * 0.26, s * 0.66)
        painter.setPen(QPen(QColor("#34d399"), lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(QColor(52, 211, 153, 34))
        painter.drawPath(p)
        painter.setPen(QPen(fg, lw * 0.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.26, s * 0.68), QPointF(s * 0.16, s * 0.86))

    elif name == "rect":
        rect = QRectF(s * 0.16, s * 0.20, s * 0.68, s * 0.60)
        painter.setPen(QPen(accent, lw, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 32))
        painter.drawRect(rect)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fg)
        for pt in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()):
            painter.drawRect(QRectF(pt.x() - s * 0.055, pt.y() - s * 0.055, s * 0.11, s * 0.11))

    elif name == "pan":
        # Clean palm / grab hand icon
        painter.setPen(QPen(fg, lw * 0.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(QColor(226, 232, 240, 45))
        palm = QPainterPath()
        palm.addRoundedRect(QRectF(s * 0.26, s * 0.44, s * 0.46, s * 0.38), s * 0.12, s * 0.12)
        painter.drawPath(palm)
        for fx, top in ((0.30, 0.24), (0.43, 0.16), (0.56, 0.18), (0.68, 0.28)):
            painter.drawLine(QPointF(s * fx, s * 0.46), QPointF(s * fx, s * top))
        painter.drawLine(QPointF(s * 0.26, s * 0.60), QPointF(s * 0.15, s * 0.46))

    elif name == "select":
        arrow = QPolygonF(
            [
                QPointF(s * 0.22, s * 0.14),
                QPointF(s * 0.22, s * 0.80),
                QPointF(s * 0.40, s * 0.63),
                QPointF(s * 0.56, s * 0.86),
                QPointF(s * 0.66, s * 0.80),
                QPointF(s * 0.50, s * 0.57),
                QPointF(s * 0.74, s * 0.56),
            ]
        )
        painter.setPen(QPen(QColor("#0f172a"), lw * 0.7))
        painter.setBrush(fg)
        painter.drawPolygon(arrow)

    elif name == "bezier":
        # Cubic curve + tangent handles
        path = QPainterPath()
        path.moveTo(s * 0.16, s * 0.78)
        path.cubicTo(s * 0.18, s * 0.24, s * 0.82, s * 0.76, s * 0.84, s * 0.22)
        painter.setPen(QPen(QColor("#c084fc"), lw))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(QPen(muted, lw * 0.7))
        painter.drawLine(QPointF(s * 0.16, s * 0.78), QPointF(s * 0.18, s * 0.28))
        painter.drawLine(QPointF(s * 0.84, s * 0.22), QPointF(s * 0.82, s * 0.72))
        painter.setBrush(fg)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(s * 0.10, s * 0.72, s * 0.12, s * 0.12))
        painter.drawRect(QRectF(s * 0.78, s * 0.16, s * 0.12, s * 0.12))

    elif name == "cut":
        # Scissors / split blade
        painter.setPen(QPen(QColor("#f87171"), lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.28, s * 0.30), QPointF(s * 0.82, s * 0.76))
        painter.drawLine(QPointF(s * 0.28, s * 0.70), QPointF(s * 0.82, s * 0.24))
        painter.setPen(QPen(fg, lw * 0.85))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(s * 0.22, s * 0.26), s * 0.11, s * 0.11)
        painter.drawEllipse(QPointF(s * 0.22, s * 0.74), s * 0.11, s * 0.11)

    elif name == "mode_segments":
        painter.setPen(QPen(accent, lw * 0.85))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 40))
        painter.drawRect(QRectF(s * 0.14, s * 0.16, s * 0.32, s * 0.30))
        painter.drawRect(QRectF(s * 0.54, s * 0.16, s * 0.32, s * 0.30))
        painter.drawRect(QRectF(s * 0.14, s * 0.54, s * 0.32, s * 0.30))
        painter.setPen(QPen(fg, lw * 0.85, Qt.PenStyle.DashLine))
        painter.drawRect(QRectF(s * 0.54, s * 0.54, s * 0.32, s * 0.30))

    elif name == "mode_resizer":
        # Outer target frame + inner scaled box + diagonal double-headed resize arrow
        painter.setPen(QPen(muted, lw * 0.8, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(s * 0.14, s * 0.14, s * 0.72, s * 0.72))
        painter.setPen(QPen(accent, lw * 0.9))
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 48))
        painter.drawRect(QRectF(s * 0.14, s * 0.44, s * 0.42, s * 0.42))
        # Diagonal arrow pointing top-right
        painter.setPen(QPen(fg, lw * 0.95, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.44, s * 0.56), QPointF(s * 0.78, s * 0.22))
        painter.drawLine(QPointF(s * 0.60, s * 0.22), QPointF(s * 0.78, s * 0.22))
        painter.drawLine(QPointF(s * 0.78, s * 0.22), QPointF(s * 0.78, s * 0.40))

    elif name == "mode_obfuscate":
        # Reversible vertical flip arrows + tri-channel RGB swap dots
        painter.setPen(QPen(accent, lw * 0.95, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.28, s * 0.18), QPointF(s * 0.28, s * 0.82))
        painter.drawLine(QPointF(s * 0.16, s * 0.30), QPointF(s * 0.28, s * 0.18))
        painter.drawLine(QPointF(s * 0.40, s * 0.30), QPointF(s * 0.28, s * 0.18))
        painter.drawLine(QPointF(s * 0.16, s * 0.70), QPointF(s * 0.28, s * 0.82))
        painter.drawLine(QPointF(s * 0.40, s * 0.70), QPointF(s * 0.28, s * 0.82))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f87171"))
        painter.drawEllipse(QPointF(s * 0.68, s * 0.28), s * 0.11, s * 0.11)
        painter.setBrush(QColor("#34d399"))
        painter.drawEllipse(QPointF(s * 0.80, s * 0.56), s * 0.11, s * 0.11)
        painter.setBrush(QColor("#60a5fa"))
        painter.drawEllipse(QPointF(s * 0.56, s * 0.66), s * 0.11, s * 0.11)

    elif name == "auto_mask":
        # Magic wand + sparkle
        painter.setPen(QPen(fg, lw * 1.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.18, s * 0.82), QPointF(s * 0.66, s * 0.34))
        painter.setPen(
            QPen(QColor("#fbbf24"), lw * 0.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        painter.drawLine(QPointF(s * 0.72, s * 0.12), QPointF(s * 0.72, s * 0.32))
        painter.drawLine(QPointF(s * 0.62, s * 0.22), QPointF(s * 0.82, s * 0.22))
        painter.drawLine(QPointF(s * 0.36, s * 0.18), QPointF(s * 0.36, s * 0.30))
        painter.drawLine(QPointF(s * 0.30, s * 0.24), QPointF(s * 0.42, s * 0.24))

    elif name == "expand":
        painter.setPen(QPen(accent, lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawRect(QRectF(s * 0.28, s * 0.28, s * 0.44, s * 0.44))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            painter.drawLine(
                QPointF(s * (0.5 + dx * 0.24), s * (0.5 + dy * 0.24)),
                QPointF(s * (0.5 + dx * 0.42), s * (0.5 + dy * 0.42)),
            )

    elif name == "contract":
        painter.setPen(QPen(muted, lw * 0.85, Qt.PenStyle.DashLine))
        painter.drawRect(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68))
        painter.setPen(QPen(accent, lw))
        painter.drawRect(QRectF(s * 0.32, s * 0.32, s * 0.36, s * 0.36))

    elif name == "clear":
        painter.setPen(QPen(QColor("#f87171"), lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(s * 0.24, s * 0.24), QPointF(s * 0.76, s * 0.76))
        painter.drawLine(QPointF(s * 0.76, s * 0.24), QPointF(s * 0.24, s * 0.76))

    painter.restore()


@lru_cache(maxsize=96)
def make_tool_pixmap(name: str, size: int = 18, accent_hex: str = "#38bdf8") -> QPixmap:
    """Return a cached crisp transparent QPixmap for a tool or badge."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    _draw_tool_glyph(p, name, float(size), QColor(accent_hex))
    p.end()
    return pm


@lru_cache(maxsize=64)
def make_tool_icon(name: str, size: int = 18, accent_hex: str = "#38bdf8") -> QIcon:
    """Return a cached QIcon for toolbars and left tool rail buttons."""
    return QIcon(make_tool_pixmap(name, size=size, accent_hex=accent_hex))


@lru_cache(maxsize=16)
def make_precision_crosshair_cursor() -> QCursor:
    """Tiny high-contrast precision dot+crosshair cursor so live brush/cloud rings stay clear."""
    sz = 19
    c = sz // 2
    pm = QPixmap(sz, sz)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    # Dark outer halo for contrast on both pure white fog and dark backgrounds
    p.setPen(QPen(QColor(15, 23, 42, 230), 3.0))
    p.drawLine(c - 6, c, c - 2, c)
    p.drawLine(c + 2, c, c + 6, c)
    p.drawLine(c, c - 6, c, c - 2)
    p.drawLine(c, c + 2, c, c + 6)
    # Crisp bright white inner ticks + center pixel dot
    p.setPen(QPen(QColor("#ffffff"), 1.0))
    p.drawLine(c - 6, c, c - 2, c)
    p.drawLine(c + 2, c, c + 6, c)
    p.drawLine(c, c - 6, c, c - 2)
    p.drawLine(c, c + 2, c, c + 6)
    p.drawPoint(c, c)
    p.end()
    return QCursor(pm, c, c)
