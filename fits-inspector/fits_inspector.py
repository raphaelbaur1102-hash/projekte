import os
import sys
import re
import glob
import shutil
import csv
import json
import threading
from datetime import datetime, timezone
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, laplace, maximum_filter, uniform_filter, rotate
from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, QTimer, Signal, QObject, QItemSelectionModel, QPointF, QRectF
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
    QKeySequence,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QPlainTextEdit,
    QSlider,
    QSplitter,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
    QSizePolicy,
)


CIRCLE_COLORS = {
    "sat": "#FF5252",
    "halo": "#40C4FF",
    "bg": "#69F0AE",
}


def resource_path(relative_path):
    """Gibt den Pfad zu einer gebündelten Ressource (Skript oder PyInstaller-EXE) zurück."""
    base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)


def normalize_filter_name(filter_str):
    """
    Normalisiert Filter-Namen aus FITS-Headern,
    sodass z.B. 'H', 'H-Alpha' -> 'Ha'
    oder 'O3' -> 'OIII' erkannt werden.
    """
    if not filter_str:
        return "Unknown"

    f = str(filter_str).strip().upper()

    if f in ["H", "HA", "HALPHA", "H-ALPHA", "H_ALPHA"]:
        return "Ha"
    elif f in ["O", "O3", "OIII", "O-III", "O_III"]:
        return "OIII"
    elif f in ["S", "S2", "SII", "S-II", "S_II"]:
        return "SII"
    elif f in ["L", "LUM", "LUMINANCE"]:
        return "L"
    elif f in ["R", "RED"]:
        return "R"
    elif f in ["G", "GREEN"]:
        return "G"
    elif f in ["B", "BLUE"]:
        return "B"

    return filter_str.strip()


def extract_rotation_angle(header, filename):
    """
    Liest den Kamera-/Rotatorwinkel aus dem FITS-Header oder
    aus dem ASIAIR-Dateinamen (z.B. '_304.4deg_') aus.
    """
    for key in ["ROTATOR", "ANGLE", "POSANGLE", "CROTA2", "ROTATANG"]:
        if key in header:
            try:
                return float(header[key])
            except (ValueError, TypeError):
                pass

    match = re.search(r"_(\d+(?:\.\d+)?)deg", filename, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    return None


class ZoomableCanvas(QWidget):
    def __init__(self, parent, is_reference=False, on_circle_changed=None, **kwargs):
        super().__init__(parent)
        self.is_reference = is_reference
        self.on_circle_changed = on_circle_changed

        self.image_raw = None
        self.image_qimage = None
        self.scale_factor = 1.0
        self.fit_scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.peer_canvas = None
        self.has_custom_view = False

        # Tool-Modus für Referenz-Canvas: None, "sat", "halo", "bg"
        self.active_tool = None
        # Kreise in Bildkoordinaten: {"cx": float, "cy": float, "r": float}
        self.circles = {
            "sat": None,
            "halo": None,
            "bg": None,
        }
        self.setMinimumSize(120, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background-color: #1e1e1e;")

    def set_tool(self, tool_name):
        self.active_tool = tool_name
        if tool_name:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def clear_circles(self):
        self.circles = {"sat": None, "halo": None, "bg": None}
        self.render()
        if self.on_circle_changed:
            self.on_circle_changed()

    def adjust_active_circle_radius(self, delta_r):
        target_key = self.active_tool
        if target_key is None:
            for k in ("halo", "sat", "bg"):
                if self.circles[k] is not None:
                    target_key = k
                    break
        if target_key and self.circles[target_key] is not None:
            c = self.circles[target_key]
            c["r"] = max(2.0, min(180.0, c["r"] + delta_r))
            self.render()
            if self.on_circle_changed:
                self.on_circle_changed()

    def canvas_to_image_coords(self, x_canvas, y_canvas):
        if self.image_raw is None or self.scale_factor <= 1e-6:
            return None, None
        ix = (x_canvas - self.offset_x) / self.scale_factor
        iy = (y_canvas - self.offset_y) / self.scale_factor
        iw, ih = self.image_raw.size
        if 0 <= ix < iw and 0 <= iy < ih:
            return float(ix), float(iy)
        return None, None

    def set_image(self, pil_image, preserve_view=False):
        view_state = self._capture_view_state() if preserve_view and self.has_custom_view else None

        self.image_raw = pil_image
        rgb_image = pil_image.convert("RGB")
        image_bytes = rgb_image.tobytes()
        self.image_qimage = QImage(
            image_bytes,
            rgb_image.width,
            rgb_image.height,
            rgb_image.width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        self.fit_to_canvas()
        if view_state is not None and self.width() > 10 and self.height() > 10:
            self.sync_view(*view_state, custom=True)

    def fit_to_canvas(self):
        if self.image_raw is None:
            return
        cw = self.width()
        ch = self.height()
        if cw <= 10 or ch <= 10:
            QTimer.singleShot(50, self.fit_to_canvas)
            return

        iw, ih = self.image_raw.size
        scale_w = cw / iw
        scale_h = ch / ih
        self.scale_factor = min(scale_w, scale_h) * 0.95
        self.fit_scale_factor = self.scale_factor

        scaled_w = int(iw * self.scale_factor)
        scaled_h = int(ih * self.scale_factor)

        self.offset_x = (cw - scaled_w) // 2
        self.offset_y = (ch - scaled_h) // 2
        self.has_custom_view = False

        self.render()

    def _capture_view_state(self):
        if self.image_raw is None or self.scale_factor <= 1e-6:
            return None
        image_width, image_height = self.image_raw.size
        zoom = self.scale_factor / max(self.fit_scale_factor, 1e-6)
        center_x = (self.width() / 2 - self.offset_x) / (image_width * self.scale_factor)
        center_y = (self.height() / 2 - self.offset_y) / (image_height * self.scale_factor)
        return zoom, center_x, center_y

    def sync_view(self, zoom, center_x, center_y, custom=True):
        if self.image_raw is None:
            return
        image_width, image_height = self.image_raw.size
        self.scale_factor = self.fit_scale_factor * zoom
        self.offset_x = self.width() / 2 - center_x * image_width * self.scale_factor
        self.offset_y = self.height() / 2 - center_y * image_height * self.scale_factor
        self.has_custom_view = custom
        self.render()

    def _sync_peer_view(self):
        if self.peer_canvas is None or self.image_raw is None or self.scale_factor <= 1e-6:
            return
        image_width, image_height = self.image_raw.size
        zoom = self.scale_factor / max(self.fit_scale_factor, 1e-6)
        center_x = (self.width() / 2 - self.offset_x) / (image_width * self.scale_factor)
        center_y = (self.height() / 2 - self.offset_y) / (image_height * self.scale_factor)
        self.peer_canvas.sync_view(zoom, center_x, center_y, True)

    def paintEvent(self, event):
        if self.image_qimage is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        scaled_width = max(1, int(self.image_qimage.width() * self.scale_factor))
        scaled_height = max(1, int(self.image_qimage.height() * self.scale_factor))
        painter.drawImage(
            int(self.offset_x),
            int(self.offset_y),
            self.image_qimage.scaled(
                scaled_width,
                scaled_height,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ),
        )
        styles = {
            "sat": (CIRCLE_COLORS["sat"], "Kern"),
            "halo": (CIRCLE_COLORS["halo"], "Halo"),
            "bg": (CIRCLE_COLORS["bg"], "HG"),
        }
        for key, (color, label) in styles.items():
            c = self.circles.get(key)
            if c is None or not self.is_reference:
                continue
            cx = self.offset_x + c["cx"] * self.scale_factor
            cy = self.offset_y + c["cy"] * self.scale_factor
            cr = max(2.0, c["r"] * self.scale_factor)
            painter.setPen(QPen(QColor(color), 2))
            painter.drawEllipse(int(cx - cr), int(cy - cr), int(cr * 2), int(cr * 2))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(int(cx), int(cy - cr - 8), label)
        painter.end()

    def render(self):
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.image_raw is not None:
            view_state = self._capture_view_state() if self.has_custom_view else None
            self.fit_to_canvas()
            if view_state is not None and self.width() > 10 and self.height() > 10:
                self.sync_view(*view_state, custom=True)
                self._sync_peer_view()

    def wheelEvent(self, event):
        if self.image_raw is None:
            return
        if self.is_reference and self.active_tool in ("sat", "halo", "bg"):
            delta = 2.0 if event.angleDelta().y() > 0 else -2.0
            self.adjust_active_circle_radius(delta)
            return

        factor = 1.2 if event.angleDelta().y() > 0 else 0.8
        new_scale = self.scale_factor * factor

        if 0.1 <= new_scale <= 20.0:
            mouse_x = event.position().x()
            mouse_y = event.position().y()

            self.offset_x = int(mouse_x - (mouse_x - self.offset_x) * factor)
            self.offset_y = int(mouse_y - (mouse_y - self.offset_y) * factor)
            self.scale_factor = new_scale
            self.has_custom_view = True
            self.render()

            self._sync_peer_view()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.on_right_click()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        x, y = event.position().x(), event.position().y()
        if self.is_reference and self.active_tool in ("sat", "halo", "bg"):
            ix, iy = self.canvas_to_image_coords(x, y)
            if ix is not None and iy is not None:
                existing = self.circles.get(self.active_tool)
                default_r = existing["r"] if existing else (6.0 if self.active_tool == "sat" else (24.0 if self.active_tool == "halo" else 18.0))
                self.circles[self.active_tool] = {"cx": ix, "cy": iy, "r": default_r}
                self.render()
                if self.on_circle_changed:
                    self.on_circle_changed()
            return

        self.drag_start_x = x
        self.drag_start_y = y

    def mouseMoveEvent(self, event):
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        x, y = event.position().x(), event.position().y()
        if self.is_reference and self.active_tool in ("sat", "halo", "bg"):
            ix, iy = self.canvas_to_image_coords(x, y)
            if ix is not None and iy is not None and self.circles.get(self.active_tool) is not None:
                self.circles[self.active_tool]["cx"] = ix
                self.circles[self.active_tool]["cy"] = iy
                self.render()
                if self.on_circle_changed:
                    self.on_circle_changed()
            return

        if self.image_raw is None:
            return
        dx = x - self.drag_start_x
        dy = y - self.drag_start_y

        self.offset_x += dx
        self.offset_y += dy
        self.drag_start_x = x
        self.drag_start_y = y
        self.has_custom_view = True

        self.render()
        self._sync_peer_view()

    def on_right_click(self):
        if self.is_reference and self.active_tool in ("sat", "halo", "bg"):
            self.set_tool(None)
            return
        self.reset_view()

    def reset_view(self):
        self.fit_to_canvas()
        if self.peer_canvas:
            self.peer_canvas.fit_to_canvas()


class AnalysisSignals(QObject):
    progress = Signal(int, str)
    finished = Signal(object, bool, str, str)


def parse_observation_time(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_observation_time(value):
    observed_at = parse_observation_time(value)
    return observed_at.strftime("%Y-%m-%d %H:%M:%S") if observed_at else "—"


class QualityTimelinePlot(QWidget):
    METRICS = {
        "score": ("Gesamtscore", "Punkte"),
        "hfr": ("HFR", "px"),
        "halo_diff": ("Halo-Abweichung zur Referenz", "Prozentpunkte"),
        "roundness": ("Sternrundheit", "%"),
        "cloud_score": ("Wolkenindex", "Punkte"),
        "bg_pct": ("Hintergrund relativ", "%"),
        "background_noise": ("Hintergrundrauschen (Vorschau-MAD, kein Score-Abzug)", "ADU"),
        "star_count": ("Messbare Sterne", "Sterne"),
    }

    def __init__(self, dated_results, parent=None):
        super().__init__(parent)
        self.dated_results = dated_results
        self.filter_name = None
        self.metric_key = "score"
        self.selected_paths = []
        self.selection_rects = []
        self.drag_start_pos = None
        self.drag_end_pos = None
        self.dragging = False
        self.point_positions = []
        self.selection_changed = None
        self.setMinimumSize(640, 210)
        self.setMouseTracking(True)

    def set_filter(self, filter_name):
        self.filter_name = filter_name
        self.selected_paths = []
        self.selection_rects = []
        self.update()
        if self.selection_changed:
            self.selection_changed([])

    def set_metric(self, metric_key):
        self.metric_key = metric_key
        self.selected_paths = []
        self.selection_rects = []
        self.update()
        if self.selection_changed:
            self.selection_changed([])

    def clear_selection(self):
        self.selected_paths = []
        self.selection_rects = []
        self.update()
        if self.selection_changed:
            self.selection_changed([])

    def _drag_selection_rect(self):
        if self.drag_start_pos is None or self.drag_end_pos is None:
            return None
        plot_rect = self._plot_rect()
        start = QPointF(
            min(max(self.drag_start_pos.x(), plot_rect.left()), plot_rect.right()),
            min(max(self.drag_start_pos.y(), plot_rect.top()), plot_rect.bottom()),
        )
        end = QPointF(
            min(max(self.drag_end_pos.x(), plot_rect.left()), plot_rect.right()),
            min(max(self.drag_end_pos.y(), plot_rect.top()), plot_rect.bottom()),
        )
        return QRectF(start, end).normalized()

    def _normalized_selection_rect(self, selection_rect):
        plot_rect = self._plot_rect()
        return QRectF(
            (selection_rect.left() - plot_rect.left()) / plot_rect.width(),
            (selection_rect.top() - plot_rect.top()) / plot_rect.height(),
            selection_rect.width() / plot_rect.width(),
            selection_rect.height() / plot_rect.height(),
        )

    def _widget_selection_rect(self, normalized_rect):
        plot_rect = self._plot_rect()
        return QRectF(
            plot_rect.left() + normalized_rect.left() * plot_rect.width(),
            plot_rect.top() + normalized_rect.top() * plot_rect.height(),
            normalized_rect.width() * plot_rect.width(),
            normalized_rect.height() * plot_rect.height(),
        )

    def _plot_data(self):
        data = []
        for observed_at, result in self.dated_results:
            if self.filter_name and result.get("filter") != self.filter_name:
                continue
            value = result.get(self.metric_key)
            if self.metric_key == "halo_diff" and result.get("halo_pct") is None:
                value = None
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            data.append((observed_at, result, value))
        return sorted(data, key=lambda row: row[0])

    def _plot_rect(self):
        left, top, right, bottom = 76.0, 20.0, self.width() - 20.0, self.height() - 52.0
        return QRectF(left, top, max(1.0, right - left), max(1.0, bottom - top))

    def _point_x(self, observed_at, plot_rect, min_time, max_time):
        if max_time == min_time:
            return plot_rect.center().x()
        fraction = (observed_at.timestamp() - min_time) / (max_time - min_time)
        return plot_rect.left() + fraction * plot_rect.width()

    def _point_y(self, value, plot_rect, min_value, max_value):
        if max_value == min_value:
            return plot_rect.center().y()
        fraction = (value - min_value) / (max_value - min_value)
        return plot_rect.bottom() - fraction * plot_rect.height()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#FFFFFF"))
        plot_rect = self._plot_rect()
        data = self._plot_data()
        self.point_positions = []

        painter.setPen(QPen(QColor("#D6E0DB"), 1))
        painter.drawRect(plot_rect)
        if not data:
            painter.setPen(QColor("#65746F"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Für diese Auswahl liegen keine Messwerte vor.")
            return

        min_time = data[0][0].timestamp()
        max_time = data[-1][0].timestamp()
        values = [row[2] for row in data]
        min_value = min(values)
        max_value = max(values)
        if min_value == max_value:
            padding = max(abs(min_value) * 0.05, 1.0)
            min_value -= padding
            max_value += padding
        else:
            padding = (max_value - min_value) * 0.08
            min_value -= padding
            max_value += padding

        painter.setFont(QFont("Segoe UI", 8))
        for tick in range(5):
            fraction = tick / 4.0
            y = plot_rect.bottom() - fraction * plot_rect.height()
            value = min_value + fraction * (max_value - min_value)
            painter.setPen(QPen(QColor("#E5EBE8"), 1))
            painter.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y))
            painter.setPen(QColor("#65746F"))
            painter.drawText(4, int(y + 4), f"{value:.2f}")

        first_date = data[0][0]
        last_date = data[-1][0]
        date_format = "%H:%M" if first_date.date() == last_date.date() else "%d.%m %H:%M"
        painter.setPen(QColor("#65746F"))
        painter.drawText(int(plot_rect.left() - 8), int(plot_rect.bottom() + 22), first_date.strftime(date_format))
        end_label = last_date.strftime(date_format)
        painter.drawText(int(plot_rect.right() - painter.fontMetrics().horizontalAdvance(end_label)), int(plot_rect.bottom() + 22), end_label)

        selection_rects = [
            self._widget_selection_rect(rect) for rect in self.selection_rects
        ]
        if self.dragging:
            drag_rect = self._drag_selection_rect()
            if drag_rect is not None:
                selection_rects.append(drag_rect)
        for selection_rect in selection_rects:
            painter.fillRect(
                selection_rect,
                QColor(8, 127, 109, 35),
            )
            painter.setPen(QPen(QColor("#087F6D"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(selection_rect)

        points = []
        for observed_at, result, value in data:
            point = QPointF(
                self._point_x(observed_at, plot_rect, min_time, max_time),
                self._point_y(value, plot_rect, min_value, max_value),
            )
            points.append((point, observed_at, result, value))

        painter.setPen(QPen(QColor("#087F6D"), 2))
        for previous, current in zip(points, points[1:]):
            painter.drawLine(previous[0], current[0])

        self.point_positions = points
        for point, observed_at, result, value in points:
            if result.get("path") in self.selected_paths:
                color = QColor("#F08C00")
            elif (
                result.get("has_streak")
                or str(result.get("status", "")).startswith("PRÜFEN")
                or result.get("status") == "AUSSORTIERT"
            ):
                color = QColor("#B5473B")
            else:
                color = QColor("#087F6D")
            painter.setPen(QPen(QColor("#FFFFFF"), 1))
            painter.setBrush(color)
            painter.drawEllipse(point, 4.0, 4.0)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            position = event.position()
            if not self._plot_rect().contains(position):
                super().mousePressEvent(event)
                return
            self.drag_start_pos = QPointF(position)
            self.drag_end_pos = QPointF(position)
            self.dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        x = float(event.position().x())
        if self.drag_start_pos is not None:
            self.drag_end_pos = QPointF(event.position())
            dx = self.drag_end_pos.x() - self.drag_start_pos.x()
            dy = self.drag_end_pos.y() - self.drag_start_pos.y()
            if dx * dx + dy * dy >= 49.0:
                self.dragging = True
            self.update()
        nearest = self._nearest_point(x, float(event.position().y()))
        if nearest is None:
            self.setToolTip("")
        else:
            _, observed_at, result, value = nearest
            label, unit = self.METRICS[self.metric_key]
            self.setToolTip(
                f"{result.get('filename', '')}\n"
                f"{observed_at.strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
                f"{label}: {value:.2f} {unit}"
            )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.drag_start_pos is not None:
            if self.dragging:
                self.drag_end_pos = QPointF(event.position())
                selection_rect = self._drag_selection_rect()
                selected_paths = [
                    result.get("path")
                    for point, observed_at, result, value in self.point_positions
                    if selection_rect is not None and selection_rect.contains(point)
                ]
                if selected_paths:
                    self.selection_rects.append(
                        self._normalized_selection_rect(selection_rect)
                    )
                self.selected_paths = list(dict.fromkeys(self.selected_paths + selected_paths))
            else:
                nearest = self._nearest_point(float(event.position().x()), float(event.position().y()), max_distance=14.0)
                if nearest:
                    path = nearest[2].get("path")
                    if path in self.selected_paths:
                        self.selected_paths.remove(path)
                    elif path:
                        self.selected_paths.append(path)
            self.drag_start_pos = None
            self.drag_end_pos = None
            self.dragging = False
            self.update()
            if self.selection_changed:
                self.selection_changed(self.selected_paths)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _nearest_point(self, x, y, max_distance=12.0):
        nearest = None
        nearest_distance = max_distance
        for entry in self.point_positions:
            point = entry[0]
            distance = ((point.x() - x) ** 2 + (point.y() - y) ** 2) ** 0.5
            if distance <= nearest_distance:
                nearest = entry
                nearest_distance = distance
        return nearest


class QualityTimelinePanel(QFrame):
    def __init__(self, on_mark_selection, on_clear_markings, parent=None):
        super().__init__(parent)
        self.on_mark_selection = on_mark_selection
        self.on_clear_markings = on_clear_markings
        self.selected_paths = []
        self.dated_results = []
        self.setFrameShape(QFrame.Shape.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        controls = QHBoxLayout()
        title = QLabel("Qualitätsverlauf")
        title.setStyleSheet("font-weight: bold;")
        controls.addWidget(title)
        controls.addWidget(QLabel("Filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.setMinimumWidth(90)
        controls.addWidget(self.filter_combo, 1)

        controls.addWidget(QLabel("Messwert:"))
        self.metric_combo = QComboBox()
        for key, (label, unit) in QualityTimelinePlot.METRICS.items():
            if key != "halo_diff":
                self.metric_combo.addItem(f"{label} ({unit})", key)
        controls.addWidget(self.metric_combo, 2)
        layout.addLayout(controls)

        self.plot = QualityTimelinePlot([], self)
        self.plot.selection_changed = self._selection_changed
        layout.addWidget(self.plot, 1)

        self.lbl_help = QLabel()
        self.lbl_help.setWordWrap(True)
        self.lbl_help.setMaximumHeight(42)
        layout.addWidget(self.lbl_help)

        actions = QHBoxLayout()
        self.lbl_selection = QLabel("Noch keine Auswahl")
        actions.addWidget(self.lbl_selection, 1)
        self.lbl_review_marks = QLabel("Zur Prüfung markiert: 0")
        actions.addWidget(self.lbl_review_marks)
        self.btn_clear_selection = QPushButton("Auswahl zurücksetzen")
        self.btn_clear_selection.clicked.connect(self.plot.clear_selection)
        actions.addWidget(self.btn_clear_selection)
        self.btn_clear_review_marks = QPushButton("Markierungen löschen")
        self.btn_clear_review_marks.setEnabled(False)
        self.btn_clear_review_marks.setToolTip(
            "Entfernt die gelben Prüfmarkierungen in der Tabelle."
        )
        self.btn_clear_review_marks.clicked.connect(self.on_clear_markings)
        actions.addWidget(self.btn_clear_review_marks)
        self.btn_mark = QPushButton("In Tabelle markieren")
        self.btn_mark.setEnabled(False)
        self.btn_mark.setToolTip(
            "Fügt die aktuell im Qualitätsverlauf ausgewählten Bilder zu den Prüfmarkierungen hinzu."
        )
        self.btn_mark.clicked.connect(self._mark_selection)
        actions.addWidget(self.btn_mark)
        layout.addLayout(actions)

        self.filter_combo.currentIndexChanged.connect(self._filter_changed)
        self.metric_combo.currentIndexChanged.connect(self._metric_changed)
        self.set_results([])

    def set_results(self, results, preferred_filter=None):
        dated_results = []
        missing_date_count = 0
        for result in results:
            observed_at = parse_observation_time(result.get("date_obs"))
            if observed_at is None:
                missing_date_count += 1
            else:
                dated_results.append((observed_at, result))

        filters = sorted({result.get("filter", "Unknown") for _, result in dated_results})
        current_filter = self.filter_combo.currentData()
        if preferred_filter in filters:
            selected_filter = preferred_filter
        elif current_filter in filters:
            selected_filter = current_filter
        else:
            selected_filter = filters[0] if filters else None

        self.filter_combo.blockSignals(True)
        self.filter_combo.clear()
        for filter_name in filters:
            self.filter_combo.addItem(filter_name, filter_name)
        if selected_filter in filters:
            self.filter_combo.setCurrentIndex(filters.index(selected_filter))
        self.filter_combo.blockSignals(False)
        self.filter_combo.setEnabled(bool(filters))

        self.dated_results = dated_results
        self.plot.dated_results = dated_results
        self.refresh_available_metrics()
        self.plot.set_filter(selected_filter)
        self.lbl_help.setText(
            "Punktklick/Rechtecke wählen Bilder. Gelbe Tabellenmarkierungen bleiben "
            "beim Anklicken erhalten und werden nach Behalten/Aussortieren entfernt. "
            "Zeit: DATE-OBS (UTC)."
            + (
                f" {missing_date_count} Bild(er) ohne gültige Zeitangabe nicht dargestellt."
                if missing_date_count else ""
            )
        )

    def refresh_available_metrics(self):
        has_halo_values = any(
            result.get("halo_pct") is not None
            for _, result in self.dated_results
        )
        current_metric = self.metric_combo.currentData() or self.plot.metric_key
        available_metrics = [
            key for key in QualityTimelinePlot.METRICS
            if key != "halo_diff" or has_halo_values
        ]

        self.metric_combo.blockSignals(True)
        self.metric_combo.clear()
        for key in available_metrics:
            label, unit = QualityTimelinePlot.METRICS[key]
            self.metric_combo.addItem(f"{label} ({unit})", key)
        if current_metric in available_metrics:
            self.metric_combo.setCurrentIndex(available_metrics.index(current_metric))
        else:
            self.metric_combo.setCurrentIndex(0)
        self.metric_combo.blockSignals(False)
        self.metric_combo.setEnabled(bool(self.dated_results))

        if current_metric not in available_metrics:
            self.plot.set_metric(available_metrics[0])

    def _filter_changed(self):
        self.plot.set_filter(self.filter_combo.currentData())

    def _metric_changed(self):
        self.plot.set_metric(self.metric_combo.currentData())

    def _selection_changed(self, paths):
        self.selected_paths = [path for path in paths if path]
        count = len(self.selected_paths)
        if count:
            self.lbl_selection.setText(
                f"{count} Bild(er) ausgewählt. Es wird nichts automatisch verschoben."
            )
        else:
            self.lbl_selection.setText("Keine Messpunkte in der Auswahl.")
        self.btn_mark.setEnabled(bool(count))

    def set_review_mark_count(self, count):
        self.lbl_review_marks.setText(f"Zur Prüfung markiert: {count}")
        self.btn_clear_review_marks.setEnabled(bool(count))

    def _mark_selection(self):
        self.on_mark_selection(self.selected_paths)


class RBFitsInspectorGUI(QMainWindow):
    WINDOW_TITLE = "RB FITS Inspector - Fokus (HFR), Wolken & Guiding Analyse"

    def _tkinter_init(self, root):
        self.root = root
        self.root.title(self.WINDOW_TITLE)
        self.root.geometry("1760x940")

        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        self.ui = {
            "background": "#F3F6F4",
            "surface": "#FFFFFF",
            "surface_alt": "#EAF0ED",
            "text": "#24332F",
            "muted": "#65746F",
            "accent": "#087F6D",
            "accent_hover": "#06695B",
            "border": "#D6E0DB",
            "danger": "#B5473B",
        }
        self.root.configure(bg=self.ui["background"])
        self.root.minsize(1220, 720)
        self.root.tk_setPalette(
            background=self.ui["background"],
            foreground=self.ui["text"],
            activeBackground=self.ui["border"],
            activeForeground=self.ui["text"],
            highlightColor=self.ui["accent"],
        )
        self.root.option_add("*Font", "{Segoe UI} 9")
        self.root.option_add("*Button.relief", "flat")
        self.root.option_add("*Button.borderWidth", 0)
        self.root.option_add("*Button.highlightThickness", 0)

        style.configure("TFrame", background=self.ui["background"])
        style.configure("TLabel", background=self.ui["background"], foreground=self.ui["text"], font=("Segoe UI", 9))
        style.configure("TButton", padding=(11, 7), background=self.ui["surface_alt"], foreground=self.ui["text"], font=("Segoe UI", 9, "bold"))
        style.map("TButton", background=[("active", self.ui["border"]), ("disabled", self.ui["surface_alt"])])
        style.configure("TCombobox", padding=5, fieldbackground=self.ui["surface"], background=self.ui["surface"], foreground=self.ui["text"])
        style.configure("Horizontal.TProgressbar", troughcolor=self.ui["surface_alt"], background=self.ui["accent"], thickness=10)
        style.configure("Treeview", background=self.ui["surface"], fieldbackground=self.ui["surface"], foreground=self.ui["text"], rowheight=27, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background=self.ui["surface_alt"], foreground=self.ui["text"], font=("Segoe UI", 9, "bold"), padding=(7, 8))
        style.map("Treeview", background=[("selected", self.ui["accent"])], foreground=[("selected", "#FFFFFF")])
        style.map("Treeview.Heading", background=[("active", self.ui["border"])])
        style.configure("TPanedwindow", background=self.ui["background"])

        self.folder_path = ""
        self.all_results = []
        self.filtered_results = []
        self.best_images_by_filter = {}
        self.current_ref_path = None

        self.sort_column = "score"
        self.sort_reverse = True

        self.stop_event = threading.Event()
        self.circle_tool_icons = {}
        for key, color in CIRCLE_COLORS.items():
            swatch = Image.new("RGBA", (42, 42), (0, 0, 0, 0))
            ImageDraw.Draw(swatch).ellipse((3, 3, 39, 39), fill=color)
            self.circle_tool_icons[key] = ImageTk.PhotoImage(
                swatch.resize((14, 14), Image.Resampling.LANCZOS), master=self.root
            )

        top_frame = tk.Frame(self.root, pady=10, padx=8, bg=self.ui["background"])
        top_frame.pack(fill=tk.X)

        self.btn_select = tk.Button(top_frame, text="Ordner mit FITS wählen", command=self.select_folder, bg=self.ui["surface_alt"], activebackground=self.ui["border"], padx=12, pady=7, font=("Segoe UI", 9, "bold"))
        self.btn_select.pack(side=tk.LEFT, padx=8)

        self.lbl_folder = tk.Label(top_frame, text="Kein Ordner ausgewählt", fg=self.ui["muted"], bg=self.ui["background"], font=("Segoe UI", 9))
        self.lbl_folder.pack(side=tk.LEFT, padx=5)

        tk.Label(top_frame, text="Filter-Vorauswahl:", bg=self.ui["background"], fg=self.ui["text"], font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(15, 2))
        self.combo_filter = ttk.Combobox(top_frame, state="readonly", values=["ALLE FILTER", "L", "R", "G", "B", "Ha", "OIII", "SII"], width=12)
        self.combo_filter.set("ALLE FILTER")
        self.combo_filter.pack(side=tk.LEFT, padx=5)

        self.btn_analyze = tk.Button(top_frame, text="Analyse starten", command=self.start_analysis_thread, state=tk.DISABLED, bg=self.ui["accent"], activebackground=self.ui["accent_hover"], fg="white", activeforeground="white", padx=14, pady=7, font=("Segoe UI", 9, "bold"))
        self.btn_analyze.pack(side=tk.LEFT, padx=10)

        self.btn_cancel = tk.Button(top_frame, text="⏹ Abbrechen", command=self.cancel_analysis, state=tk.DISABLED, bg=self.ui["danger"], activebackground="#96392F", fg="white", activeforeground="white", padx=12, pady=7, font=("Segoe UI", 9, "bold"))
        self.btn_cancel.pack(side=tk.LEFT, padx=5)

        self.btn_save_csv = tk.Button(top_frame, text="💾 CSV Speichern", command=self.save_csv, state=tk.DISABLED, bg=self.ui["surface_alt"], activebackground=self.ui["border"], padx=10, pady=7, font=("Segoe UI", 9))
        self.btn_save_csv.pack(side=tk.LEFT, padx=(15, 5))

        self.btn_load_csv = tk.Button(top_frame, text="📂 CSV Laden", command=self.load_csv, bg=self.ui["surface_alt"], activebackground=self.ui["border"], padx=10, pady=7, font=("Segoe UI", 9))
        self.btn_load_csv.pack(side=tk.LEFT, padx=5)

        progress_frame = tk.Frame(self.root, bg=self.ui["background"], padx=14, pady=5)
        progress_frame.pack(fill=tk.X)

        self.progress_bar = ttk.Progressbar(progress_frame, orient=tk.HORIZONTAL, mode="determinate")
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.lbl_progress = tk.Label(progress_frame, text="Bereit", bg=self.ui["background"], fg=self.ui["muted"], font=("Segoe UI", 9), width=42, anchor="w")
        self.lbl_progress.pack(side=tk.RIGHT, padx=5)

        slider_frame = tk.LabelFrame(self.root, text="  GRENZWERTE & TOLERANZEN  ·  [OK] im Limit  |  [~] Grenzbereich  |  [!] außerhalb Toleranz  ", bg=self.ui["surface"], fg=self.ui["text"], font=("Segoe UI", 9, "bold"), padx=12, pady=8, bd=1, relief=tk.SOLID, highlightthickness=0)
        slider_frame.pack(fill=tk.X, padx=14, pady=(4, 8))
        slider_frame.configure(highlightbackground=self.ui["border"])

        tk.Label(slider_frame, text="Max. HFR-Zuwachs Fokus (% über Ref.):", bg=self.ui["surface"]).grid(row=0, column=0, sticky="w", padx=5)
        self.slider_hfr = tk.Scale(slider_frame, from_=5, to=60, orient=tk.HORIZONTAL, length=150, bg=self.ui["surface"], troughcolor=self.ui["surface_alt"], activebackground=self.ui["accent"], highlightthickness=0, bd=0, command=lambda e: self.reevaluate_scores())
        self.slider_hfr.set(20)
        self.slider_hfr.grid(row=0, column=1, padx=5)

        tk.Label(slider_frame, text="Min. Stern-Rundheit (%):", bg=self.ui["surface"]).grid(row=0, column=2, sticky="w", padx=(15, 5))
        self.slider_roundness = tk.Scale(slider_frame, from_=50, to=95, orient=tk.HORIZONTAL, length=150, bg=self.ui["surface"], troughcolor=self.ui["surface_alt"], activebackground=self.ui["accent"], highlightthickness=0, bd=0, command=lambda e: self.reevaluate_scores())
        self.slider_roundness.set(78)
        self.slider_roundness.grid(row=0, column=3, padx=5)

        tk.Label(slider_frame, text="Max. Hintergrund (% über Ref.):", bg=self.ui["surface"]).grid(row=0, column=4, sticky="w", padx=(15, 5))
        self.slider_bg = tk.Scale(slider_frame, from_=5, to=50, orient=tk.HORIZONTAL, length=150, bg=self.ui["surface"], troughcolor=self.ui["surface_alt"], activebackground=self.ui["accent"], highlightthickness=0, bd=0, command=lambda e: self.reevaluate_scores())
        self.slider_bg.set(20)
        self.slider_bg.grid(row=0, column=5, padx=5)

        tk.Label(slider_frame, text="Wolken-/Dunst-Empfindlichkeit (1=streng, 10=tolerant):", bg=self.ui["surface"]).grid(row=1, column=0, sticky="w", padx=5)
        self.slider_cloud = tk.Scale(slider_frame, from_=1, to=10, orient=tk.HORIZONTAL, length=150, bg=self.ui["surface"], troughcolor=self.ui["surface_alt"], activebackground=self.ui["accent"], highlightthickness=0, bd=0, command=lambda e: self.reevaluate_scores())
        self.slider_cloud.set(4)
        self.slider_cloud.grid(row=1, column=1, padx=5)

        tk.Label(slider_frame, text="Strichspur-Malus (% Abzug):", bg=self.ui["surface"]).grid(row=1, column=2, sticky="w", padx=(15, 5))
        self.slider_streak = tk.Scale(slider_frame, from_=0, to=100, orient=tk.HORIZONTAL, length=150, bg=self.ui["surface"], troughcolor=self.ui["surface_alt"], activebackground=self.ui["accent"], highlightthickness=0, bd=0, command=lambda e: self.reevaluate_scores())
        self.slider_streak.set(80)
        self.slider_streak.grid(row=1, column=3, padx=5)

        btn_reset_sliders = tk.Button(slider_frame, text="↺ Standardwerte", command=self.reset_sliders, bg=self.ui["surface_alt"], activebackground=self.ui["border"], padx=10, pady=5, font=("Segoe UI", 8, "bold"))
        btn_reset_sliders.grid(row=1, column=4, sticky="w", padx=15)

        btn_select_flagged = tk.Button(slider_frame, text="⚠️ Alle 'PRÜFEN' markieren", command=self.select_all_flagged, bg="#FFF3E0", activebackground="#FFE0B2", fg="#A84300", padx=10, pady=5, font=("Segoe UI", 8, "bold"))
        btn_select_flagged.grid(row=1, column=5, sticky="e", padx=5)

        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        left_frame = tk.Frame(main_pane, width=830, bg=self.ui["background"])
        main_pane.add(left_frame, weight=3)

        columns = ("filename", "filter", "score", "hfr", "roundness", "bg_pct", "halo", "clouds", "status")
        column_headers = {
            "filename": ("Dateiname ↕", "filename"),
            "filter": ("Filter ↕", "filter"),
            "score": ("Score ↕", "score"),
            "hfr": ("HFR (Fokus) ↕", "hfr"),
            "roundness": ("Rundheit ↕", "roundness"),
            "bg_pct": ("Hintergr. ↕", "bg_pct"),
            "halo": ("Halo ↕", "halo_pct"),
            "clouds": ("Wolken ↕", "cloud_score"),
            "status": ("Status ↕", "status"),
        }
        column_widths = {
            "filename": 150, "filter": 60, "score": 70, "hfr": 98,
            "roundness": 84, "bg_pct": 84, "halo": 96, "clouds": 92, "status": 130,
        }
        table_frame = tk.Frame(left_frame, bg=self.ui["background"])
        table_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree_scroll = ttk.Scrollbar(left_frame, orient="vertical", command=self._scroll_tree_columns)
        self.tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.column_trees = {}
        self._tree_scroll_syncing = False
        self._tree_selection_syncing = False
        self._tree_selection_refresh_pending = False

        for column in columns:
            column_tree = ttk.Treeview(
                table_frame, columns=(column,), show="headings", selectmode="extended", height=20
            )
            heading_text, sort_key = column_headers[column]
            column_tree.heading(column, text=heading_text, command=lambda key=sort_key: self.sort_by(key))
            column_tree.column(column, width=column_widths[column], minwidth=column_widths[column], stretch=False,
                               anchor="w" if column == "filename" else "center")
            column_tree.pack(side=tk.LEFT, fill=tk.Y)
            column_tree.bind("<<TreeviewSelect>>", self._on_tree_selection)
            column_tree.bind("<MouseWheel>", self._on_tree_mousewheel)
            column_tree.bind("<Delete>", lambda event: self.reject_image())
            column_tree.bind("<KP_Delete>", lambda event: self.reject_image())
            column_tree.bind("<Return>", lambda event: self.keep_image())
            column_tree.bind("<KP_Enter>", lambda event: self.keep_image())
            column_tree.configure(
                yscrollcommand=lambda first, last, source=column_tree: self._on_tree_scroll(source, first, last)
            )
            self.column_trees[column] = column_tree

        self.tree = self.column_trees["filename"]

        right_frame = tk.Frame(main_pane, bd=0, relief=tk.FLAT, bg=self.ui["surface"], padx=12, pady=9, highlightthickness=1, highlightbackground=self.ui["border"])
        main_pane.add(right_frame, weight=5)

        header_bar = tk.Frame(right_frame, bg=self.ui["surface"])
        header_bar.pack(fill=tk.X)

        tk.Label(header_bar, text="Bildvergleich", font=("Segoe UI", 10, "bold"), fg=self.ui["text"], bg=self.ui["surface"]).pack(side=tk.LEFT)

        self.var_lock_stf = tk.BooleanVar(value=False)
        chk_lock_stf = tk.Checkbutton(
            header_bar,
            text="Referenz-STF (Wolken-Kontrast)",
            variable=self.var_lock_stf,
            command=lambda: self.on_select_item(None),
            bg=self.ui["surface"],
            activebackground=self.ui["surface"],
            font=("Segoe UI", 8, "bold"),
            fg=self.ui["accent"]
        )
        chk_lock_stf.pack(side=tk.RIGHT, padx=4)

        self.var_auto_rotate = tk.BooleanVar(value=True)
        chk_auto_rotate = tk.Checkbutton(
            header_bar,
            text="Auto-Rotation (Meridian Flip)",
            variable=self.var_auto_rotate,
            command=lambda: self.on_select_item(None),
            bg=self.ui["surface"],
            activebackground=self.ui["surface"],
            font=("Segoe UI", 8, "bold"),
            fg=self.ui["text"]
        )
        chk_auto_rotate.pack(side=tk.RIGHT, padx=4)

        btn_flip_180 = tk.Button(header_bar, text="🔄 180°", command=self.rotate_selected_180, bg=self.ui["surface_alt"], activebackground=self.ui["border"], padx=8, pady=4, font=("Segoe UI", 8, "bold"))
        btn_flip_180.pack(side=tk.RIGHT, padx=4)

        halo_bar = tk.Frame(right_frame, bg=self.ui["surface_alt"], bd=0, relief=tk.FLAT, padx=8, pady=6)
        halo_bar.pack(fill=tk.X, pady=(4, 0))

        self.var_use_halo_circles = tk.BooleanVar(value=True)
        chk_use_halo = tk.Checkbutton(
            halo_bar,
            text="Halo-Kreise aktiv",
            variable=self.var_use_halo_circles,
            command=self.reevaluate_scores,
            bg=self.ui["surface_alt"],
            activebackground=self.ui["surface_alt"],
            font=("Segoe UI", 8, "bold"),
            fg=self.ui["accent"]
        )
        chk_use_halo.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_tool_sat = tk.Button(halo_bar, text="Kreis Gesättigt", image=self.circle_tool_icons["sat"], compound=tk.LEFT, command=lambda: self.toggle_circle_tool("sat"), bg=self.ui["surface"], activebackground=self.ui["border"], padx=8, pady=5, font=("Segoe UI", 8, "bold"))
        self.btn_tool_sat.pack(side=tk.LEFT, padx=2)

        self.btn_tool_halo = tk.Button(halo_bar, text="Kreis Halo", image=self.circle_tool_icons["halo"], compound=tk.LEFT, command=lambda: self.toggle_circle_tool("halo"), bg=self.ui["surface"], activebackground=self.ui["border"], padx=8, pady=5, font=("Segoe UI", 8, "bold"))
        self.btn_tool_halo.pack(side=tk.LEFT, padx=2)

        self.btn_tool_bg = tk.Button(halo_bar, text="Neutraler HG", image=self.circle_tool_icons["bg"], compound=tk.LEFT, command=lambda: self.toggle_circle_tool("bg"), bg=self.ui["surface"], activebackground=self.ui["border"], padx=8, pady=5, font=("Segoe UI", 8, "bold"))
        self.btn_tool_bg.pack(side=tk.LEFT, padx=2)

        tk.Button(halo_bar, text="−", command=lambda: self.canvas_best.adjust_active_circle_radius(-2.0), bg=self.ui["surface"], activebackground=self.ui["border"], font=("Segoe UI", 9, "bold"), width=2).pack(side=tk.LEFT, padx=(6, 1))
        tk.Button(halo_bar, text="+", command=lambda: self.canvas_best.adjust_active_circle_radius(2.0), bg=self.ui["surface"], activebackground=self.ui["border"], font=("Segoe UI", 9, "bold"), width=2).pack(side=tk.LEFT, padx=(1, 6))

        tk.Button(halo_bar, text="✓ Fertig", command=lambda: self.toggle_circle_tool(None), bg=self.ui["surface"], activebackground=self.ui["border"], padx=8, pady=5, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=2)
        tk.Button(halo_bar, text="✖ Löschen", command=self.clear_halo_circles, bg=self.ui["surface"], activebackground=self.ui["border"], padx=8, pady=5, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=2)

        self.lbl_halo_tool_info = tk.Label(halo_bar, text="Kein Kreis gesetzt (Halo aus)", bg=self.ui["surface_alt"], fg=self.ui["muted"], font=("Segoe UI", 8))
        self.lbl_halo_tool_info.pack(side=tk.RIGHT, padx=6)

        preview_container = tk.Frame(right_frame, bg=self.ui["surface"])
        preview_container.pack(fill=tk.BOTH, expand=True, pady=5)

        preview_container.columnconfigure(0, weight=1, uniform="canvas_group")
        preview_container.columnconfigure(1, weight=1, uniform="canvas_group")
        preview_container.rowconfigure(0, weight=1)

        frame_best = tk.Frame(preview_container, bg=self.ui["surface"])
        frame_best.grid(row=0, column=0, sticky="nsew", padx=5)
        self.lbl_best_title = tk.Label(frame_best, text="🏆 Bestes Bild (Referenz)", font=("Segoe UI", 9, "bold"), fg=self.ui["accent"], bg=self.ui["surface"], anchor="w", pady=5)
        self.lbl_best_title.pack(fill=tk.X)
        self.canvas_best = ZoomableCanvas(frame_best, is_reference=True, on_circle_changed=self.reevaluate_scores, bg="#1e1e1e")
        self.canvas_best.pack(fill=tk.BOTH, expand=True)

        frame_selected = tk.Frame(preview_container, bg=self.ui["surface"])
        frame_selected.grid(row=0, column=1, sticky="nsew", padx=5)
        self.lbl_selected_title = tk.Label(frame_selected, text="🔍 Ausgewähltes Bild", font=("Segoe UI", 9, "bold"), fg="#276B9A", bg=self.ui["surface"], anchor="w", pady=5)
        self.lbl_selected_title.pack(fill=tk.X)
        self.canvas_selected = ZoomableCanvas(frame_selected, bg="#1e1e1e")
        self.canvas_selected.pack(fill=tk.BOTH, expand=True)

        self.canvas_best.peer_canvas = self.canvas_selected
        self.canvas_selected.peer_canvas = self.canvas_best

        self.lbl_reasons_title = tk.Label(right_frame, text="Diagnose & Messwerte", font=("Segoe UI", 10, "bold"), fg=self.ui["text"], bg=self.ui["surface"], pady=4)
        self.lbl_reasons_title.pack(anchor="w", pady=(5, 0))

        self.txt_reasons = tk.Text(right_frame, height=5, state=tk.DISABLED, bg="#F6F8F7", fg=self.ui["text"], insertbackground=self.ui["text"], relief=tk.FLAT, highlightthickness=1, highlightbackground=self.ui["border"], padx=9, pady=7, font=("Segoe UI", 9), wrap=tk.WORD)
        self.txt_reasons.pack(anchor="w", fill=tk.X, pady=5)

        btn_frame = tk.Frame(right_frame, bg=self.ui["surface"], pady=8)
        btn_frame.pack(fill=tk.X)

        self.btn_keep = tk.Button(btn_frame, text="✓ BEHALTEN (Enter)", command=self.keep_image, bg=self.ui["accent"], activebackground=self.ui["accent_hover"], fg="white", activeforeground="white", padx=14, pady=9, font=("Segoe UI", 10, "bold"), width=18)
        self.btn_keep.pack(side=tk.LEFT, padx=10)

        self.btn_reject = tk.Button(btn_frame, text="✗ AUSSORTIEREN (Entf)", command=self.reject_image, bg=self.ui["danger"], activebackground="#96392F", fg="white", activeforeground="white", padx=14, pady=9, font=("Segoe UI", 10, "bold"), width=20)
        self.btn_reject.pack(side=tk.LEFT, padx=10)

        self.lbl_selection_count = tk.Label(btn_frame, text="Keine Auswahl", bg=self.ui["surface"], font=("Segoe UI", 9), fg=self.ui["muted"])
        self.lbl_selection_count.pack(side=tk.LEFT, padx=15)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(self.WINDOW_TITLE)
        icon_path = resource_path("favicon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1760, 940)
        self.setMinimumSize(1220, 720)
        self.ui = {
            "background": "#F3F6F4", "surface": "#FFFFFF", "surface_alt": "#EAF0ED",
            "text": "#24332F", "muted": "#65746F", "accent": "#087F6D",
            "accent_hover": "#06695B", "border": "#D6E0DB", "danger": "#B5473B",
        }
        self.setStyleSheet(
            f"QMainWindow, QWidget {{ background: {self.ui['background']}; color: {self.ui['text']}; "
            "font-family: 'Segoe UI'; font-size: 9pt; }"
            f"QPushButton {{ background: {self.ui['surface_alt']}; border: 0; padding: 7px 11px; font-weight: bold; }}"
            f"QPushButton:hover {{ background: {self.ui['border']}; }}"
            f"QTableView {{ background: {self.ui['surface']}; alternate-background-color: {self.ui['surface_alt']}; "
            f"selection-background-color: {self.ui['accent']}; gridline-color: {self.ui['border']}; }}"
            f"QHeaderView::section {{ background: {self.ui['surface_alt']}; padding: 7px; font-weight: bold; }}"
            f"QProgressBar {{ background: {self.ui['surface_alt']}; border: 0; height: 10px; }}"
            f"QProgressBar::chunk {{ background: {self.ui['accent']}; }}"
        )

        self.folder_path = ""
        self.all_results = []
        self.filtered_results = []
        self.review_marked_paths = set()
        self.best_images_by_filter = {}
        self.current_ref_path = None
        self.sort_column = "score"
        self.sort_reverse = True
        self.stop_event = threading.Event()
        self.halo_calculated = False
        self.halo_calculation_in_progress = False
        self.halo_reference_paths = {}
        self.halo_reference_values = {}
        self.active_filter = "ALLE FILTER"
        self.analysis_signals = AnalysisSignals(self)
        self.analysis_signals.progress.connect(self.update_progress)
        self.analysis_signals.finished.connect(self._analysis_completed)
        self.column_keys = ("filename", "date_obs", "filter", "score", "hfr", "roundness", "bg_pct", "halo", "clouds", "status")
        self.sort_keys = ("filename", "date_obs", "filter", "score", "hfr", "roundness", "bg_pct", "halo_pct", "cloud_score", "status")
        headers = ("Dateiname ↕", "Aufnahmezeit (UTC) ↕", "Filter ↕", "Score ↕", "HFR (Fokus) ↕", "Rundheit ↕", "Hintergr. ↕", "Halo ↕", "Wolken ↕", "Status ↕")

        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 8, 10, 8)

        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        self.btn_select = QPushButton("Ordner mit FITS wählen")
        self.btn_select.clicked.connect(self.select_folder)
        top_layout.addWidget(self.btn_select)
        self.lbl_folder = QLabel("Kein Ordner ausgewählt")
        top_layout.addWidget(self.lbl_folder, 1)
        top_layout.addWidget(QLabel("Filter-Vorauswahl:"))
        self.combo_filter = QComboBox()
        self.combo_filter.addItems(["ALLE FILTER", "L", "R", "G", "B", "Ha", "OIII", "SII"])
        self.combo_filter.currentTextChanged.connect(self._filter_changed)
        top_layout.addWidget(self.combo_filter)
        self.btn_analyze = QPushButton("Analyse starten")
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.start_analysis_thread)
        self.btn_analyze.setStyleSheet(f"background: {self.ui['accent']}; color: white;")
        top_layout.addWidget(self.btn_analyze)
        self.btn_cancel = QPushButton("⏹ Abbrechen")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_analysis)
        self.btn_cancel.setStyleSheet(f"background: {self.ui['danger']}; color: white;")
        top_layout.addWidget(self.btn_cancel)
        self.btn_save_csv = QPushButton("💾 CSV Speichern")
        self.btn_save_csv.setEnabled(False)
        self.btn_save_csv.clicked.connect(self.save_csv)
        top_layout.addWidget(self.btn_save_csv)
        self.btn_load_csv = QPushButton("📂 CSV Laden")
        self.btn_load_csv.clicked.connect(self.load_csv)
        top_layout.addWidget(self.btn_load_csv)
        root_layout.addWidget(top)

        progress = QWidget()
        progress_layout = QHBoxLayout(progress)
        progress_layout.setContentsMargins(4, 0, 4, 0)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        progress_layout.addWidget(self.progress_bar, 1)
        self.lbl_progress = QLabel("Bereit")
        self.lbl_progress.setMinimumWidth(300)
        progress_layout.addWidget(self.lbl_progress)
        root_layout.addWidget(progress)

        sliders_frame = QFrame()
        sliders_frame.setFrameShape(QFrame.Shape.StyledPanel)
        slider_layout = QVBoxLayout(sliders_frame)
        slider_layout.setContentsMargins(10, 6, 10, 6)
        slider_layout.addWidget(QLabel("GRENZWERTE & TOLERANZEN · [OK] im Limit | [~] Grenzbereich | [!] außerhalb Toleranz"))
        slider_row = QHBoxLayout()
        self.slider_hfr = self._make_slider(5, 60, 20)
        self.slider_roundness = self._make_slider(50, 95, 78)
        self.slider_bg = self._make_slider(5, 50, 20)
        self.slider_cloud = self._make_slider(1, 10, 4)
        self.slider_streak = self._make_slider(0, 100, 80)
        for label, slider in (
            ("Max. HFR-Zuwachs Fokus (% über Ref.)", self.slider_hfr),
            ("Min. Stern-Rundheit (%)", self.slider_roundness),
            ("Max. Hintergrund (% über Ref.)", self.slider_bg),
            ("Wolken-/Dunst-Empfindlichkeit (1=streng, 10=tolerant)", self.slider_cloud),
            ("Strichspur-Malus (%)", self.slider_streak),
        ):
            cell = QVBoxLayout()
            cell.addWidget(QLabel(label))
            control_row = QHBoxLayout()
            control_row.addWidget(slider, 1)
            value_box = QSpinBox()
            value_box.setRange(slider.minimum(), slider.maximum())
            value_box.setValue(slider.value())
            value_box.setFixedWidth(58)
            value_box.setKeyboardTracking(False)
            slider.valueChanged.connect(value_box.setValue)
            value_box.valueChanged.connect(slider.setValue)
            control_row.addWidget(value_box)
            cell.addLayout(control_row)
            slider_row.addLayout(cell, 1)
        reset_button = QPushButton("↺ Standardwerte")
        reset_button.clicked.connect(self.reset_sliders)
        slider_row.addWidget(reset_button)
        flagged_button = QPushButton("⚠️ Alle 'PRÜFEN' markieren")
        flagged_button.clicked.connect(self.select_all_flagged)
        slider_row.addWidget(flagged_button)
        slider_layout.addLayout(slider_row)
        root_layout.addWidget(sliders_frame)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_splitter = QSplitter(Qt.Orientation.Vertical)
        self.table_model = QStandardItemModel(0, len(self.column_keys), self)
        self.table_model.setHorizontalHeaderLabels(headers)
        self.tree = QTableView()
        self.tree.setModel(self.table_model)
        self.tree.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.tree.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSortingEnabled(False)
        self.tree.verticalHeader().setVisible(False)
        self.tree.horizontalHeader().sectionClicked.connect(self.sort_by)
        self.tree.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for index, width in enumerate((180, 150, 50, 55, 95, 85, 100, 125, 115, 130)):
            self.tree.setColumnWidth(index, width)
        self.tree.horizontalHeader().setStretchLastSection(True)
        self.tree.horizontalHeader().setMinimumSectionSize(42)
        left.setMinimumWidth(720)
        left_splitter.addWidget(self.tree)
        self.timeline_panel = QualityTimelinePanel(
            self.select_result_paths,
            self.clear_review_markings,
        )
        left_splitter.addWidget(self.timeline_panel)
        left_splitter.setStretchFactor(0, 3)
        left_splitter.setStretchFactor(1, 2)
        left_splitter.setSizes([340, 300])
        left_layout.addWidget(left_splitter)
        splitter.addWidget(left)

        right = QWidget()
        right.setStyleSheet(f"background: {self.ui['surface']}; border: 1px solid {self.ui['border']};")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 8, 10, 8)
        header = QHBoxLayout()
        title = QLabel("Bildvergleich")
        title.setStyleSheet("font-weight: bold; font-size: 10pt; border: 0;")
        header.addWidget(title)
        header.addStretch(1)
        self.var_lock_stf = QCheckBox("Referenz-STF (Wolken-Kontrast)")
        self.var_lock_stf.toggled.connect(lambda: self.on_select_item(None))
        header.addWidget(self.var_lock_stf)
        self.var_auto_rotate = QCheckBox("Auto-Rotation (Meridian Flip)")
        self.var_auto_rotate.setChecked(True)
        self.var_auto_rotate.toggled.connect(lambda: self.on_select_item(None))
        header.addWidget(self.var_auto_rotate)
        flip_button = QPushButton("🔄 180°")
        flip_button.clicked.connect(self.rotate_selected_180)
        header.addWidget(flip_button)
        right_layout.addLayout(header)

        halo_bar = QHBoxLayout()
        self.var_use_halo_circles = QCheckBox("Halo-Kreise aktiv")
        self.var_use_halo_circles.setChecked(True)
        self.var_use_halo_circles.toggled.connect(self._on_halo_enabled_toggled)
        halo_bar.addWidget(self.var_use_halo_circles)
        self.circle_tool_icons = {}
        for key, color in CIRCLE_COLORS.items():
            pixmap = QPixmap(14, 14)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(1, 1, 12, 12)
            painter.end()
            self.circle_tool_icons[key] = pixmap
        self.btn_tool_sat = self._make_tool_button("Kreis Gesättigt", "sat")
        self.btn_tool_halo = self._make_tool_button("Kreis Halo", "halo")
        self.btn_tool_bg = self._make_tool_button("Neutraler HG", "bg")
        for button in (self.btn_tool_sat, self.btn_tool_halo, self.btn_tool_bg):
            halo_bar.addWidget(button)
        for text, callback in (
            ("−", lambda: self.canvas_best.adjust_active_circle_radius(-2.0)),
            ("+", lambda: self.canvas_best.adjust_active_circle_radius(2.0)),
            ("✖ Löschen", self.clear_halo_circles),
        ):
            button = QPushButton(text)
            button.clicked.connect(callback)
            halo_bar.addWidget(button)
        self.btn_calculate_halo = QPushButton("Berechnen")
        self.btn_calculate_halo.clicked.connect(self.calculate_halo_metrics)
        halo_bar.addWidget(self.btn_calculate_halo)
        self.lbl_halo_tool_info = QLabel("Kein Kreis gesetzt (Halo aus)")
        halo_bar.addWidget(self.lbl_halo_tool_info, 1)
        right_layout.addLayout(halo_bar)

        previews = QHBoxLayout()
        best_panel = QVBoxLayout()
        self.lbl_best_title = QLabel("🏆 Bestes Bild (Referenz)")
        self.lbl_best_title.setMinimumWidth(0)
        self.lbl_best_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        best_panel.addWidget(self.lbl_best_title)
        self.canvas_best = ZoomableCanvas(right, is_reference=True, on_circle_changed=self._on_circles_changed)
        best_panel.addWidget(self.canvas_best, 1)
        previews.addLayout(best_panel, 1)
        selected_panel = QVBoxLayout()
        self.lbl_selected_title = QLabel("🔍 Ausgewähltes Bild")
        self.lbl_selected_title.setMinimumWidth(0)
        self.lbl_selected_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        selected_panel.addWidget(self.lbl_selected_title)
        self.canvas_selected = ZoomableCanvas(right)
        selected_panel.addWidget(self.canvas_selected, 1)
        previews.addLayout(selected_panel, 1)
        right_layout.addLayout(previews, 1)
        self.canvas_best.peer_canvas = self.canvas_selected
        self.canvas_selected.peer_canvas = self.canvas_best
        self._update_halo_calculation_button()

        self.lbl_reasons_title = QLabel("Diagnose & Messwerte")
        right_layout.addWidget(self.lbl_reasons_title)
        self.txt_reasons = QPlainTextEdit()
        self.txt_reasons.setReadOnly(True)
        self.txt_reasons.setMaximumHeight(120)
        self.txt_reasons.setStyleSheet(f"background: #F6F8F7; border: 1px solid {self.ui['border']};")
        right_layout.addWidget(self.txt_reasons)
        action_bar = QHBoxLayout()
        self.btn_keep = QPushButton("✓ BEHALTEN (Enter)")
        self.btn_keep.clicked.connect(self.keep_image)
        self.btn_keep.setStyleSheet(f"background: {self.ui['accent']}; color: white; padding: 9px;")
        action_bar.addWidget(self.btn_keep)
        self.btn_reject = QPushButton("✗ AUSSORTIEREN (Entf)")
        self.btn_reject.clicked.connect(self.reject_image)
        self.btn_reject.setStyleSheet(f"background: {self.ui['danger']}; color: white; padding: 9px;")
        action_bar.addWidget(self.btn_reject)
        self.lbl_selection_count = QLabel("Keine Auswahl")
        action_bar.addWidget(self.lbl_selection_count, 1)
        right_layout.addLayout(action_bar)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([850, 900])

        self.tree.selectionModel().selectionChanged.connect(lambda *_: self.on_select_item(None))
        for sequence, callback in (
            ("Return", self.keep_image), ("Enter", self.keep_image), ("Delete", self.reject_image),
        ):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)

    def select_result_paths(self, paths):
        known_paths = {result.get("path") for result in self.all_results}
        selected_paths = {path for path in paths if path in known_paths}
        if not selected_paths:
            return

        self.review_marked_paths.update(selected_paths)
        self.timeline_panel.set_review_mark_count(len(self.review_marked_paths))
        self.update_tree_view()

        rows = [
            row
            for row, result in enumerate(self.filtered_results)
            if result.get("path") in selected_paths
        ]
        if not rows:
            return

        selection = self.tree.selectionModel()
        was_blocked = selection.blockSignals(True)
        try:
            selection.clearSelection()
            for row in rows:
                selection.select(
                    self.table_model.index(row, 0),
                    QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                )
            first_index = self.table_model.index(rows[0], 0)
            selection.setCurrentIndex(
                first_index, QItemSelectionModel.SelectionFlag.NoUpdate
            )
            self.tree.scrollTo(first_index)
        finally:
            selection.blockSignals(was_blocked)
        self.on_select_item(None)

    def clear_review_markings(self):
        marked_paths = self.review_marked_paths
        if not marked_paths:
            return

        self.review_marked_paths = set()
        self.timeline_panel.set_review_mark_count(0)
        for row, result in enumerate(self.filtered_results):
            if result.get("path") not in marked_paths:
                continue
            for column in range(self.table_model.columnCount()):
                item = self.table_model.item(row, column)
                if item is not None:
                    item.setBackground(QBrush())

    def _make_slider(self, minimum, maximum, value):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.valueChanged.connect(self.reevaluate_scores)
        return slider

    def _make_tool_button(self, text, key):
        button = QPushButton(self.circle_tool_icons[key], text)
        button.clicked.connect(lambda: self.toggle_circle_tool(key))
        return button

    def _filter_changed(self, value):
        self.active_filter = value

    def select_folder(self):
        self.folder_path = QFileDialog.getExistingDirectory(self, "FITS-Ordner auswählen")
        if self.folder_path:
            self.lbl_folder.setText(self.folder_path)
            self.btn_analyze.setEnabled(True)

    def select_all_flagged(self):
        flagged_rows = []
        for idx, r in enumerate(self.filtered_results):
            if r["status"].startswith("PRÜFEN"):
                flagged_rows.append(idx)
        if flagged_rows:
            selection = self.tree.selectionModel()
            was_blocked = selection.blockSignals(True)
            try:
                selection.clearSelection()
                for row in flagged_rows:
                    index = self.table_model.index(row, 0)
                    selection.select(
                        index,
                        QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
                    )
                first_index = self.table_model.index(flagged_rows[0], 0)
                selection.setCurrentIndex(
                    first_index, QItemSelectionModel.SelectionFlag.NoUpdate
                )
                self.tree.scrollTo(first_index)
            finally:
                selection.blockSignals(was_blocked)
            self.on_select_item(None)
        else:
            QMessageBox.information(self, "Info", "Aktuell sind keine Bilder mit Status 'PRÜFEN' vorhanden.")

    def rotate_selected_180(self):
        if self.canvas_selected.image_raw is not None:
            rotated = self.canvas_selected.image_raw.rotate(180, expand=False)
            self.canvas_selected.set_image(rotated, preserve_view=True)

    def sort_by(self, col):
        if isinstance(col, int):
            col = self.sort_keys[col]
        if self.sort_column == col:
            self.sort_reverse = not self.sort_reverse
        else:
            self.sort_column = col
            self.sort_reverse = True if col in ["score", "roundness", "cloud_score", "halo_pct", "status"] else False

        for index, name in enumerate(("Dateiname", "Aufnahmezeit (UTC)", "Filter", "Score", "HFR (Fokus)", "Rundheit", "Hintergr.", "Halo", "Wolken", "Status")):
            arrow = " ↕"
            if self.sort_keys[index] == self.sort_column:
                arrow = " ▼" if self.sort_reverse else " ▲"
            self.table_model.setHeaderData(index, Qt.Orientation.Horizontal, f"{name}{arrow}")

        self.update_tree_view()

    def reset_sliders(self):
        self.slider_hfr.set(20)
        self.slider_roundness.set(78)
        self.slider_bg.set(20)
        self.slider_cloud.set(4)
        self.slider_streak.set(80)
        self.reevaluate_scores()

    def toggle_circle_tool(self, tool_name):
        if self.canvas_best.active_tool == tool_name:
            tool_name = None
        self.canvas_best.set_tool(tool_name)

        for key, btn in [("sat", self.btn_tool_sat), ("halo", self.btn_tool_halo), ("bg", self.btn_tool_bg)]:
            btn.setStyleSheet(
                f"background: {'#D7EEE8' if tool_name == key else self.ui['surface']};"
            )

        self._update_circle_status_label()

    def clear_halo_circles(self):
        self.canvas_best.clear_circles()
        self.toggle_circle_tool(None)

    def _has_complete_circles(self):
        c = self.canvas_best.circles
        return all(c.get(key) is not None for key in ("sat", "halo", "bg"))

    def _update_halo_calculation_button(self):
        ready = (
            self._has_complete_circles()
            and self.var_use_halo_circles.isChecked()
            and bool(self.all_results)
        )
        if self.halo_calculation_in_progress:
            text = "Berechnen..."
            color = self.ui["danger"]
            enabled = False
        elif self.halo_calculated:
            text = "Berechnet"
            color = self.ui["accent"]
            enabled = ready
        else:
            text = "Berechnen"
            color = self.ui["danger"]
            enabled = ready

        if self.btn_calculate_halo.text() != text:
            self.btn_calculate_halo.setText(text)
        self.btn_calculate_halo.setEnabled(enabled)
        style = f"background: {color}; color: white; font-weight: bold;"
        if self.btn_calculate_halo.styleSheet() != style:
            self.btn_calculate_halo.setStyleSheet(style)

    def _invalidate_halo_calculation(self):
        self.halo_calculated = False
        self.halo_reference_paths.clear()
        self.halo_reference_values.clear()
        for result in self.all_results:
            result["halo_pct"] = None
            result["halo_diff"] = 0.0
            result["halo_state"] = "neutral"
        self._update_halo_calculation_button()

    def _selected_result_paths(self):
        return [
            self.filtered_results[index.row()]["path"]
            for index in self.tree.selectionModel().selectedRows()
        ]

    def _restore_selected_result_paths(self, paths):
        rows_by_path = {
            result["path"]: row for row, result in enumerate(self.filtered_results)
        }
        rows = [rows_by_path[path] for path in paths if path in rows_by_path]
        if not rows:
            return

        selection = self.tree.selectionModel()
        for row in rows:
            selection.select(
                self.table_model.index(row, 0),
                QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
            )
        index = self.table_model.index(rows[0], 0)
        selection.setCurrentIndex(index, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.tree.scrollTo(index)

    def _on_circles_changed(self):
        if self.halo_calculated:
            selected_paths = self._selected_result_paths()
            self._invalidate_halo_calculation()
            self.reevaluate_scores()
            self._restore_selected_result_paths(selected_paths)
        self._update_circle_status_label()
        self._update_halo_calculation_button()

    def _on_halo_enabled_toggled(self, checked):
        selected_paths = self._selected_result_paths()
        if self.halo_calculated:
            self._invalidate_halo_calculation()
        self.reevaluate_scores()
        self._restore_selected_result_paths(selected_paths)
        self._update_circle_status_label()
        self._update_halo_calculation_button()

    def calculate_halo_metrics(self):
        if not (
            self._has_complete_circles()
            and self.var_use_halo_circles.isChecked()
            and self.all_results
        ):
            return

        self._invalidate_halo_calculation()
        self.halo_calculation_in_progress = True
        self._update_halo_calculation_button()
        self.btn_calculate_halo.repaint()
        try:
            self.reevaluate_scores()

            filter_groups = {}
            for result in self.all_results:
                filter_groups.setdefault(result["filter"], []).append(result)

            reference_paths = {}
            reference_values = {}
            for filter_name, group in filter_groups.items():
                reference = self.best_images_by_filter.get(filter_name)
                if reference is None:
                    continue

                reference_paths[filter_name] = reference["path"]
                reference_value = self.measure_user_circles_halo(reference, reference)
                reference_values[filter_name] = reference_value
                for result in group:
                    halo_value = self.measure_user_circles_halo(result, reference)
                    result["halo_pct"] = halo_value
                    result["halo_diff"] = (
                        round(halo_value - reference_value, 2)
                        if halo_value is not None and reference_value is not None
                        else 0.0
                    )

            self.halo_reference_paths = reference_paths
            self.halo_reference_values = reference_values
            self.halo_calculated = True
            self.reevaluate_scores()
        finally:
            self.halo_calculation_in_progress = False
            self._update_halo_calculation_button()

    def _update_circle_status_label(self):
        c = self.canvas_best.circles
        parts = []
        for k, short in [("sat", "Kern"), ("halo", "Halo"), ("bg", "HG")]:
            if c.get(k) is not None:
                parts.append(f"{short} r={c[k]['r']:.0f}px")
        if not parts:
            txt = "Kein Kreis gesetzt (Halo aus)"
        elif not self.var_use_halo_circles.isChecked():
            txt = f"Kreise: {', '.join(parts)} (deaktiviert)"
        elif not self._has_complete_circles():
            txt = f"Gesetzt: {', '.join(parts)} (benötigt Kern + Halo + HG)"
        else:
            mode = f"Modus: {self.canvas_best.active_tool.upper()}" if self.canvas_best.active_tool else "Aktiv (Dither + Flip)"
            state = "Berechnet" if self.halo_calculated else "Berechnung ausstehend"
            txt = f"{', '.join(parts)} | {mode} | {state}"
        self.lbl_halo_tool_info.setText(txt)

    def _is_meridian_flipped(self, result_item, ref_item):
        if not self.var_auto_rotate.isChecked() or ref_item is None or ref_item is result_item:
            return False
        ref_angle = ref_item.get("angle")
        cur_angle = result_item.get("angle")
        if ref_angle is None or cur_angle is None:
            return False
        diff = (cur_angle - ref_angle) % 360.0
        return 165.0 <= diff <= 195.0

    @staticmethod
    def _map_coord_with_flip(cx, cy, w, h, is_flipped):
        if is_flipped:
            return float(w - 1 - cx), float(h - 1 - cy)
        return float(cx), float(cy)

    def _find_dithered_star_center(self, img_arr, target_cx, target_cy, search_radius=45):
        h, w = img_arr.shape
        x0 = max(0, int(target_cx - search_radius))
        x1 = min(w, int(target_cx + search_radius + 1))
        y0 = max(0, int(target_cy - search_radius))
        y1 = min(h, int(target_cy + search_radius + 1))

        if x1 - x0 < 5 or y1 - y0 < 5:
            return 0.0, 0.0

        sub = gaussian_filter(img_arr[y0:y1, x0:x1], sigma=1.2)
        sy, sx = np.unravel_index(np.argmax(sub), sub.shape)
        found_x = float(x0 + sx)
        found_y = float(y0 + sy)

        sub_med = float(np.median(sub))
        sub_mad = float(np.median(np.abs(sub - sub_med))) * 1.4826
        noise_thresh = max(15.0, 6.0 * max(sub_mad, 1.0))

        if float(sub[sy, sx]) > sub_med + noise_thresh:
            return found_x - target_cx, found_y - target_cy
        return 0.0, 0.0

    def measure_user_circles_halo(self, result_item, ref_item=None):
        if not self.var_use_halo_circles.isChecked() or not self._has_complete_circles():
            return None

        arr = result_item.get("preview_data")
        if arr is None:
            return None

        arr = arr.astype(np.float32)
        h, w = arr.shape
        yy, xx = np.indices((h, w), dtype=np.float32)

        circles = self.canvas_best.circles
        sat_c = circles.get("sat")
        halo_c = circles.get("halo")
        bg_c = circles.get("bg")

        if halo_c is None or bg_c is None:
            return None

        is_flipped = self._is_meridian_flipped(result_item, ref_item)

        base_halo_cx, base_halo_cy = self._map_coord_with_flip(halo_c["cx"], halo_c["cy"], w, h, is_flipped)
        base_bg_cx, base_bg_cy = self._map_coord_with_flip(bg_c["cx"], bg_c["cy"], w, h, is_flipped)

        if sat_c is not None:
            base_sat_cx, base_sat_cy = self._map_coord_with_flip(sat_c["cx"], sat_c["cy"], w, h, is_flipped)
        else:
            base_sat_cx, base_sat_cy = None, None

        shift_x = 0.0
        shift_y = 0.0

        if ref_item is not None and ref_item is not result_item:
            if sat_c is not None:
                shift_x, shift_y = self._find_dithered_star_center(
                    arr, base_sat_cx, base_sat_cy, search_radius=45
                )
            else:
                shift_x, shift_y = self._find_dithered_star_center(
                    arr, base_halo_cx, base_halo_cy, search_radius=45
                )

        halo_cx = base_halo_cx + shift_x
        halo_cy = base_halo_cy + shift_y

        halo_mask = ((xx - halo_cx) ** 2 + (yy - halo_cy) ** 2) <= halo_c["r"] ** 2

        sat_mask = None
        if sat_c is not None:
            sat_cx = base_sat_cx + shift_x
            sat_cy = base_sat_cy + shift_y
            sat_mask = ((xx - sat_cx) ** 2 + (yy - sat_cy) ** 2) <= sat_c["r"] ** 2
            halo_mask &= ~sat_mask

        bg_mask = ((xx - base_bg_cx) ** 2 + (yy - base_bg_cy) ** 2) <= bg_c["r"] ** 2

        if np.count_nonzero(halo_mask) < 10 or np.count_nonzero(bg_mask) < 10:
            return None

        bg_level = float(np.median(arr[bg_mask]))
        halo_flux = float(np.sum(np.clip(arr[halo_mask] - bg_level, 0, None)))

        if sat_mask is not None and np.count_nonzero(sat_mask) > 5:
            core_flux = float(np.sum(np.clip(arr[sat_mask] - bg_level, 0, None)))
            if core_flux <= 1e-5:
                return None
            halo_ratio = (halo_flux / core_flux) * 100.0
            return round(halo_ratio, 2)

        halo_signal = np.mean(np.clip(arr[halo_mask] - bg_level, 0, None))
        return round(float(halo_signal), 2)

    def measure_stars_hfr_and_roundness(self, native_data):
        if native_data.ndim != 2:
            return 0.0, 0.0, 0, {}

        h_full, w_full = native_data.shape
        y0, y1 = int(h_full * 0.05), int(h_full * 0.95)
        x0, x1 = int(w_full * 0.05), int(w_full * 0.95)
        crop = native_data[y0:y1, x0:x1]
        if crop.shape[0] < 21 or crop.shape[1] < 21:
            return 0.0, 0.0, 0, {}

        finite_mask = np.isfinite(crop)
        if not np.any(finite_mask):
            return 0.0, 0.0, 0, {}

        med = float(np.median(crop[finite_mask]))
        crop = np.where(finite_mask, crop, med)
        mad = float(np.median(np.abs(crop - med)))
        noise = max(mad * 1.4826, 1e-5)

        smooth = gaussian_filter(crop, sigma=1.1)
        local_max = (smooth == maximum_filter(smooth, size=13))

        peak_max = float(np.percentile(crop, 99.995))
        sat_limit = peak_max * 0.90 if peak_max > med + 25 * noise else np.inf
        threshold = med + 14.0 * noise

        ys, xs = np.where(local_max & (smooth > threshold) & (smooth < sat_limit))
        if len(ys) == 0:
            return 0.0, 0.0, 0, {}

        peaks = smooth[ys, xs]
        h, w = crop.shape
        box_r = 8
        y_idx, x_idx = np.indices((2 * box_r + 1, 2 * box_r + 1))

        hfr_list = []
        round_list = []
        region_samples = {
            name: {"hfr": [], "roundness": []}
            for name in ("oben_links", "oben_rechts", "unten_links", "unten_rechts")
        }
        grid_n = 4
        tile_y = np.minimum(ys * grid_n // h, grid_n - 1)
        tile_x = np.minimum(xs * grid_n // w, grid_n - 1)
        tile_ids = tile_y * grid_n + tile_x

        for tile_id in range(grid_n * grid_n):
            tile_candidates = np.flatnonzero(tile_ids == tile_id)
            if tile_candidates.size == 0:
                continue
            tile_order = tile_candidates[np.argsort(peaks[tile_candidates])[::-1][:64]]

            for idx in tile_order:
                cy, cx = int(ys[idx]), int(xs[idx])
                if cy < box_r + 2 or cy >= h - box_r - 2 or cx < box_r + 2 or cx >= w - box_r - 2:
                    continue

                patch = crop[cy - box_r:cy + box_r + 1, cx - box_r:cx + box_r + 1]
                border = np.concatenate([patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]])
                local_bg = float(np.median(border))

                flux = np.clip(patch - local_bg, 0, None)
                peak_val = float(np.max(flux))
                total_flux = float(np.sum(flux))

                center_3x3 = float(np.sum(flux[box_r - 1:box_r + 2, box_r - 1:box_r + 2]))
                if peak_val > 0.75 * center_3x3:
                    continue

                if peak_val < 12.0 * noise or total_flux < 25.0 * noise:
                    continue

                mx = float(np.sum(x_idx * flux) / total_flux)
                my = float(np.sum(y_idx * flux) / total_flux)

                dx = x_idx - mx
                dy = y_idx - my
                dist = np.sqrt(dx**2 + dy**2)

                flat_dist = dist.ravel()
                flat_flux = flux.ravel()
                sort_r = np.argsort(flat_dist)
                sorted_d = flat_dist[sort_r]
                cum_flux = np.cumsum(flat_flux[sort_r])

                target = total_flux * 0.5
                half_idx = int(np.searchsorted(cum_flux, target))
                if half_idx == 0:
                    hfr_val = float(sorted_d[0])
                elif half_idx >= len(sorted_d):
                    hfr_val = float(sorted_d[-1])
                else:
                    f0 = float(cum_flux[half_idx - 1])
                    f1 = float(cum_flux[half_idx])
                    d0 = float(sorted_d[half_idx - 1])
                    d1 = float(sorted_d[half_idx])
                    frac = (target - f0) / max(f1 - f0, 1e-6)
                    hfr_val = d0 + frac * (d1 - d0)

                core_mask = (dist <= 5.5)
                core_flux = flux * core_mask
                c_sum = float(np.sum(core_flux))
                if c_sum <= 0:
                    continue

                ixx = float(np.sum(core_flux * dx**2) / c_sum)
                iyy = float(np.sum(core_flux * dy**2) / c_sum)
                ixy = float(np.sum(core_flux * dx * dy) / c_sum)
                common = np.sqrt(max(0.0, (ixx - iyy)**2 + 4.0 * ixy**2))
                lam1 = max(1e-5, 0.5 * (ixx + iyy + common))
                lam2 = max(1e-5, 0.5 * (ixx + iyy - common))
                roundness = float(np.sqrt(lam2 / lam1) * 100.0)

                hfr_list.append(hfr_val)
                round_list.append(roundness)
                grid_y, grid_x = divmod(tile_id, grid_n)
                region_name = (
                    ("oben_links", "oben_rechts", "unten_links", "unten_rechts")
                    [(grid_y // 2) * 2 + grid_x // 2]
                )
                region_samples[region_name]["hfr"].append(hfr_val)
                region_samples[region_name]["roundness"].append(roundness)

        regional_metrics = {
            name: {
                "hfr": round(float(np.median(samples["hfr"])), 2),
                "roundness": round(float(np.median(samples["roundness"])), 1),
                "star_count": len(samples["hfr"]),
            }
            for name, samples in region_samples.items()
            if len(samples["hfr"]) >= 3
        }

        if len(hfr_list) < 5:
            return 0.0, 0.0, len(hfr_list), regional_metrics

        return (
            round(float(np.median(hfr_list)), 2),
            round(float(np.median(round_list)), 1),
            len(hfr_list),
            regional_metrics,
        )

    def detect_streaks(self, preview_data):
        h, w = preview_data.shape
        y0, y1 = int(h * 0.05), int(h * 0.95)
        x0, x1 = int(w * 0.05), int(w * 0.87)
        roi = preview_data[y0:y1, x0:x1]

        step = max(1, max(roi.shape) // 360)
        small = roi[::step, ::step]

        bg_local = uniform_filter(small, size=15)
        highpass = small - bg_local

        mad = float(np.median(np.abs(highpass - np.median(highpass)))) + 1e-5

        local_max = (highpass == maximum_filter(highpass, size=5)) & (highpass > 18.0 * mad)
        star_dilated = maximum_filter(local_max.astype(np.float32), size=5) > 0

        mask = (highpass > 2.0 * mad) & (~star_dilated)
        line_img = np.where(mask, np.clip(highpass / mad, 0, 15.0), 0.0).astype(np.float32)

        sh, sw = line_img.shape
        min_active_on_line = min(sh, sw) * 0.18

        for angle in range(0, 180, 5):
            if angle == 0:
                rot = line_img
            elif angle == 90:
                rot = line_img.T
            else:
                rot = rotate(line_img, angle, reshape=True, order=1)

            active_counts = np.sum(rot > 1.8, axis=1).astype(np.float32)
            peak_cnt = float(np.max(active_counts))
            if peak_cnt < min_active_on_line:
                continue

            med_cnt = float(np.median(active_counts))
            std_cnt = float(np.std(active_counts)) + 0.5
            z_score = (peak_cnt - med_cnt) / std_cnt

            if z_score > 4.2:
                return True

        return False

    def measure_cloud_metrics(self, preview_data, bg_median):
        h, w = preview_data.shape
        roi = preview_data[:, :int(w * 0.88)]
        rh, rw = roi.shape
        grid_n = 8
        tile_h = max(1, rh // grid_n)
        tile_w = max(1, rw // grid_n)

        tile_medians = []
        for gy in range(grid_n):
            for gx in range(grid_n):
                tile = roi[gy * tile_h:(gy + 1) * tile_h, gx * tile_w:(gx + 1) * tile_w]
                if tile.size > 0:
                    tile_medians.append(float(np.median(tile)))

        tile_medians = np.array(tile_medians)
        tile_iqr = float(np.percentile(tile_medians, 90) - np.percentile(tile_medians, 10))
        inhomogeneity = tile_iqr / max(bg_median, 1.0)

        p995 = float(np.percentile(roi, 99.5))
        star_contrast = max(0.0, (p995 - bg_median) / max(bg_median, 1.0))

        return round(inhomogeneity, 4), round(star_contrast, 4)

    def measure_background_noise(self, preview_data):
        roi = preview_data[:, :int(preview_data.shape[1] * 0.88)]
        grid_n = 8
        tile_h = max(1, roi.shape[0] // grid_n)
        tile_w = max(1, roi.shape[1] // grid_n)
        tile_noise = []

        for gy in range(grid_n):
            for gx in range(grid_n):
                tile = roi[gy * tile_h:(gy + 1) * tile_h, gx * tile_w:(gx + 1) * tile_w]
                if tile.size == 0:
                    continue
                finite_tile = tile[np.isfinite(tile)]
                if finite_tile.size == 0:
                    continue
                tile_median = float(np.median(finite_tile))
                tile_mad = float(np.median(np.abs(finite_tile - tile_median)))
                tile_noise.append(tile_mad * 1.4826)

        if not tile_noise:
            return 0.0
        return round(float(np.median(tile_noise)), 3)

    def compute_stf_params(self, data):
        med = float(np.median(data))
        mad = float(np.median(np.abs(data - med)))
        if mad < 1e-6:
            mad = float(np.std(data)) + 1e-6
        shadow = max(0.0, med - 2.8 * mad)
        peak = float(np.max(data))
        return shadow, med, peak

    def apply_stf_with_params(self, data, shadow, med, peak):
        c0 = max(1e-5, (med - shadow))
        denom = max(1e-5, peak - shadow)
        normalized = np.clip((data - shadow) / denom, 0, 1)
        m = np.clip(c0 / denom, 1e-5, 0.9999)
        stretched = (m - 1.0) * normalized / ((2.0 * m - 1.0) * normalized - m + 1e-5)
        stretched = np.clip(stretched, 0, 1) * 255.0
        return stretched.astype(np.uint8)

    def evaluate_fits(self, filepath):
        try:
            with fits.open(filepath) as hdul:
                header = hdul[0].header
                raw_filter = header.get("FILTER", "Unknown")

                filter_name = normalize_filter_name(raw_filter)
                angle = extract_rotation_angle(header, os.path.basename(filepath))

                selected_prefilter = self.active_filter
                normalized_prefilter = normalize_filter_name(selected_prefilter) if selected_prefilter != "ALLE FILTER" else "ALLE FILTER"

                if normalized_prefilter != "ALLE FILTER" and filter_name.upper() != normalized_prefilter.upper():
                    return None

                data = hdul[0].data.astype(np.float32)
                if data.ndim == 3:
                    data = np.mean(data, axis=0)

                date_obs = header.get("DATE-OBS")
                date_obs = str(date_obs).strip() if date_obs else None
                if date_obs == "":
                    date_obs = None

                h, w = data.shape
                step = max(1, max(h, w) // 1024)
                preview_data = data[::step, ::step]

                bg_median = float(np.median(data[:, :int(w * 0.88)]))
                blurred = gaussian_filter(preview_data, sigma=1)
                lap_var = float(np.var(laplace(blurred)))

                has_streak = self.detect_streaks(preview_data)
                hfr, roundness, star_count, regional_metrics = self.measure_stars_hfr_and_roundness(data)
                inhomogeneity, star_contrast = self.measure_cloud_metrics(preview_data, bg_median)
                background_noise = self.measure_background_noise(preview_data)

                stf_params = self.compute_stf_params(preview_data)
                stretched_8bit = self.apply_stf_with_params(preview_data, *stf_params)
                pil_preview = Image.fromarray(stretched_8bit)

                return {
                    "bg": bg_median,
                    "sharpness": lap_var,
                    "filter": filter_name,
                    "has_streak": has_streak,
                    "hfr": hfr,
                    "roundness": roundness,
                    "star_count": star_count,
                    "regional_metrics": regional_metrics,
                    "inhomogeneity": inhomogeneity,
                    "star_contrast": star_contrast,
                    "background_noise": background_noise,
                    "date_obs": date_obs,
                    "preview_data": preview_data,
                    "stf_params": stf_params,
                    "stretched_8bit": stretched_8bit,
                    "pil_preview": pil_preview,
                    "angle": angle
                }
        except Exception:
            return None

    def start_analysis_thread(self):
        self.stop_event.clear()
        self.current_ref_path = None
        self.active_filter = self.combo_filter.currentText()
        self.btn_analyze.setEnabled(False)
        self.btn_select.setEnabled(False)
        self.btn_load_csv.setEnabled(False)
        self.combo_filter.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.analysis_thread = threading.Thread(target=self.analyze_images, daemon=True)
        self.analysis_thread.start()

    def cancel_analysis(self):
        self.stop_event.set()
        self.lbl_progress.setText("Abbruch angefordert...")

    def analyze_images(self):
        fits_files = glob.glob(os.path.join(self.folder_path, "*.fit")) + \
                     glob.glob(os.path.join(self.folder_path, "*.fits"))

        if not fits_files:
            self.analysis_signals.finished.emit([], False, "Keine FITS-Dateien gefunden.", "Keine FITS-Dateien gefunden.")
            return

        selected_prefilter = self.active_filter

        valid_target_files = []
        for file in fits_files:
            if selected_prefilter == "ALLE FILTER":
                valid_target_files.append(file)
            else:
                try:
                    with fits.open(file) as hdul:
                        raw_f = hdul[0].header.get("FILTER", "Unknown")
                        f_norm = normalize_filter_name(raw_f)
                        target_norm = normalize_filter_name(selected_prefilter)
                        if f_norm.upper() == target_norm.upper():
                            valid_target_files.append(file)
                except Exception:
                    pass

        total_files = len(valid_target_files)
        if total_files == 0:
            self.analysis_signals.finished.emit(
                [], False, f"Keine Bilder für Filter [{selected_prefilter}] gefunden.", ""
            )
            return

        results = []

        for idx, file in enumerate(valid_target_files, start=1):
            if self.stop_event.is_set():
                break

            filename = os.path.basename(file)
            pct = int((idx / total_files) * 100)
            self.analysis_signals.progress.emit(
                pct, f"Analysiere {idx}/{total_files} ({pct}%): {filename}"
            )

            res = self.evaluate_fits(file)
            if res is not None:
                res.update({
                    "path": file,
                    "filename": filename,
                    "sharp_pct": 100.0,
                    "bg_pct": 100.0,
                    "hfr_pct": 100.0,
                    "cloud_score": 0.0,
                    "cloud_label": "☀️ Klar",
                    "hfr_state": "ok",
                    "round_state": "ok",
                    "bg_state": "ok",
                    "halo_pct": None,
                    "halo_diff": 0.0,
                    "reasons": [],
                    "status": "OFFEN"
                })
                results.append(res)

        if not results:
            status_txt = "Analyse abgebrochen." if self.stop_event.is_set() else "Keine passenden Bilder gefunden."
        else:
            status_txt = ""
        self.analysis_signals.finished.emit(results, self.stop_event.is_set(), status_txt, "")

    def update_progress(self, val, text):
        self.progress_bar.setValue(val)
        self.lbl_progress.setText(text)

    def _analysis_completed(self, results, cancelled, status, warning):
        self.halo_calculated = False
        self.halo_reference_paths.clear()
        self.halo_reference_values.clear()
        self.clear_review_markings()
        self.all_results = results
        self._update_halo_calculation_button()
        preferred_filter = self.active_filter if self.active_filter != "ALLE FILTER" else None
        self.timeline_panel.set_results(self.all_results, preferred_filter)
        self.reset_ui_buttons()
        if warning:
            QMessageBox.warning(self, "Fehler", warning)
        if status:
            self.lbl_progress.setText(status)
        elif cancelled:
            self.lbl_progress.setText(f"Abgebrochen ({len(self.all_results)} Bilder analysiert).")
        else:
            self.lbl_progress.setText(f"Analyse abgeschlossen ({len(self.all_results)} Bilder).")
        if self.all_results:
            self.btn_save_csv.setEnabled(True)
            self.reevaluate_scores()
        else:
            self.update_tree_view()

    def reset_ui_buttons(self):
        self.btn_analyze.setEnabled(True)
        self.btn_select.setEnabled(True)
        self.btn_load_csv.setEnabled(True)
        self.combo_filter.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def reevaluate_scores(self):
        self._update_circle_status_label()
        self._update_halo_calculation_button()
        if not self.all_results:
            return

        max_hfr_increase = self.slider_hfr.value() / 100.0
        min_roundness = float(self.slider_roundness.value())
        max_bg_increase = self.slider_bg.value() / 100.0
        cloud_sens = self.slider_cloud.value()
        streak_malus = self.slider_streak.value() / 100.0

        filter_groups = {}
        for r in self.all_results:
            filter_groups.setdefault(r["filter"], []).append(r)

        self.best_images_by_filter = {}
        halo_reference_changed = False

        for filter_name, group in filter_groups.items():
            bg_vals = [r["bg"] for r in group]
            sharp_vals = [r["sharpness"] for r in group]
            valid_hfrs = [r["hfr"] for r in group if r["hfr"] > 0]

            max_sharp = max(sharp_vals) if max(sharp_vals) > 0 else 1.0
            min_bg = min(bg_vals)
            max_bg = max(bg_vals) - min_bg if (max(bg_vals) - min_bg) > 0 else 1.0
            min_hfr = min(valid_hfrs) if valid_hfrs else 2.0

            for r in group:
                norm_sharp = r["sharpness"] / max_sharp
                norm_bg = 1.0 - ((r["bg"] - min_bg) / max_bg)
                norm_hfr = min(1.0, min_hfr / r["hfr"]) if r["hfr"] > 0 else 0.3
                norm_round = min(1.0, r["roundness"] / 100.0) if r["roundness"] > 0 else 0.3

                base_score = (norm_hfr * 0.35 + norm_sharp * 0.25 + norm_bg * 0.25 + norm_round * 0.15) * 100.0
                if r["has_streak"]:
                    base_score *= (1.0 - streak_malus)
                r["base_score"] = round(base_score, 1)
                r["score"] = r["base_score"]

            clean_candidates = [item for item in group if not item["has_streak"] and item["hfr"] > 0]
            if not clean_candidates:
                clean_candidates = [item for item in group if not item["has_streak"]]
            best_in_group = max(clean_candidates, key=lambda x: x["score"]) if clean_candidates else max(group, key=lambda x: x["score"])
            self.best_images_by_filter[filter_name] = best_in_group

            ref_sharp = max(best_in_group["sharpness"], 1e-5)
            ref_bg = max(best_in_group["bg"], 1e-5)
            ref_hfr = best_in_group["hfr"] if best_in_group["hfr"] > 0 else min_hfr
            ref_contrast = max(best_in_group.get("star_contrast", 0.1), 1e-5)
            ref_inhom = max(best_in_group.get("inhomogeneity", 0.01), 1e-5)
            ref_stars = max(best_in_group.get("star_count", 1), 1)

            halo_cache_valid = (
                self.halo_calculated and self.var_use_halo_circles.isChecked()
            )
            if (
                halo_cache_valid
                and not self.halo_calculation_in_progress
                and self.halo_reference_paths.get(filter_name) != best_in_group["path"]
            ):
                halo_reference_changed = True
                halo_cache_valid = False

            if halo_cache_valid:
                ref_halo_val = self.halo_reference_values.get(filter_name)
                for r in group:
                    u_halo = r.get("halo_pct")
                    r["halo_diff"] = (
                        round(u_halo - ref_halo_val, 2)
                        if u_halo is not None and ref_halo_val is not None
                        else 0.0
                    )
            else:
                ref_halo_val = None
                for r in group:
                    r["halo_pct"] = None
                    r["halo_diff"] = 0.0

            for r in group:
                r["sharp_pct"] = round((r["sharpness"] / ref_sharp) * 100.0, 0)
                r["bg_pct"] = round((r["bg"] / ref_bg) * 100.0, 0)
                r["hfr_pct"] = round((r["hfr"] / ref_hfr) * 100.0, 0) if (r["hfr"] > 0 and ref_hfr > 0) else 100.0

                bg_rise = max(0.0, (r["bg"] / ref_bg) - 1.0)
                contrast_drop = max(0.0, 1.0 - (r.get("star_contrast", ref_contrast) / ref_contrast))
                inhom_rise = max(0.0, (r.get("inhomogeneity", ref_inhom) / ref_inhom) - 1.0)
                star_loss = max(0.0, 1.0 - (r.get("star_count", ref_stars) / ref_stars))

                halo_active = (r.get("halo_pct") is not None) and (ref_halo_val is not None)
                halo_excess = max(0.0, r.get("halo_diff", 0.0)) if halo_active else 0.0
                halo_thresh = 8.0 + cloud_sens * 2.5
                has_user_halo = halo_active and (halo_excess > halo_thresh)
                if not halo_active:
                    r["halo_state"] = "neutral"
                elif has_user_halo:
                    r["halo_state"] = "bad"
                elif halo_excess > halo_thresh * 0.65:
                    r["halo_state"] = "warn"
                else:
                    r["halo_state"] = "ok"

                cloud_index = (
                    (bg_rise * 180.0)
                    + (contrast_drop * 110.0)
                    + (inhom_rise * 45.0)
                    + (star_loss * 50.0)
                )
                r["cloud_score"] = round(cloud_index, 1)

                cloud_warn_thresh = 15.0 + cloud_sens * 4.5
                cloud_heavy_thresh = cloud_warn_thresh * 1.75
                has_reliable_stars = r["hfr"] > 0 and r.get("star_count", 0) >= 5

                if cloud_index >= cloud_heavy_thresh or (r.get("star_count", 0) < 5 and bg_rise > 0.15):
                    r["cloud_label"] = "☁️ Wolken!"
                elif not has_reliable_stars:
                    r["cloud_label"] = "⚠️ Unsicher"
                elif cloud_index >= cloud_warn_thresh or has_user_halo:
                    r["cloud_label"] = "🌫️ Dunst"
                else:
                    r["cloud_label"] = "☀️ Klar"

                is_cloudy_heavy = r["cloud_label"] in ("☁️ Wolken!", "⚠️ Unsicher")
                hfr_increase_raw = (r["hfr"] / ref_hfr) - 1.0 if (r["hfr"] > 0 and ref_hfr > 0) else 0.0

                if is_cloudy_heavy:
                    r["hfr_state"] = "none"
                    r["round_state"] = "none"
                else:
                    if hfr_increase_raw > max_hfr_increase:
                        r["hfr_state"] = "bad"
                    elif hfr_increase_raw > max_hfr_increase * 0.65:
                        r["hfr_state"] = "warn"
                    else:
                        r["hfr_state"] = "ok"

                    if r["roundness"] > 0 and r["roundness"] < min_roundness:
                        r["round_state"] = "bad"
                    elif r["roundness"] > 0 and r["roundness"] < min_roundness + 5.0:
                        r["round_state"] = "warn"
                    else:
                        r["round_state"] = "ok"

                bg_increase = (r["bg"] / ref_bg) - 1.0
                if bg_increase > max_bg_increase:
                    r["bg_state"] = "bad"
                elif bg_increase > max_bg_increase * 0.65:
                    r["bg_state"] = "warn"
                else:
                    r["bg_state"] = "ok"

                adjusted_score = r["base_score"]
                if r["cloud_label"] == "☁️ Wolken!":
                    adjusted_score *= 0.50
                elif r["cloud_label"] == "🌫️ Dunst":
                    adjusted_score *= 0.80
                elif r["cloud_label"] == "⚠️ Unsicher":
                    adjusted_score *= 0.50
                if hfr_increase_raw > max_hfr_increase and r["hfr"] > 0:
                    adjusted_score *= max(0.5, 1.0 - (hfr_increase_raw - max_hfr_increase))
                r["score"] = round(adjusted_score, 1)

                if r["status"] in ["BEHALTEN", "AUSSORTIERT"]:
                    continue

                reasons = []
                if r == best_in_group and not r["has_streak"] and has_reliable_stars:
                    reasons.append(f"🏆 REFERENZBILD [{filter_name}]: HFR {r['hfr']:.2f} px | Rundheit {r['roundness']:.0f}% | Himmel klar.")
                    r["status"] = "BESTES"
                else:
                    flags = []
                    if r["has_streak"]:
                        reasons.append(f"⚠️ Satelliten-/Flugzeugspur erkannt (-{int(streak_malus * 100)}% Abzug).")
                        flags.append("SPUR")

                    if not has_reliable_stars and r["cloud_label"] != "☁️ Wolken!":
                        reasons.append(f"⚠️ MESSUNG UNSICHER: nur {r.get('star_count', 0)} auswertbare Sterne; manuell prüfen.")
                        flags.append("MESSUNG")

                    if r["cloud_label"] == "☁️ Wolken!":
                        reasons.append(f"☁️ WOLKEN ERKANNT: Hintergrund +{int(bg_rise * 100)}%, Sternkontrast -{int(contrast_drop * 100)}% (Index: {r['cloud_score']}).")
                        flags.append("WOLKEN")
                    elif r["cloud_label"] == "🌫️ Dunst":
                        if has_user_halo:
                            reasons.append(f"🌫️ HALO ERKANNT (Kreise): {r['halo_pct']:.1f}% (Ref: {ref_halo_val:.1f}%, Diff {r['halo_diff']:+.1f}%).")
                        else:
                            reasons.append(f"🌫️ DUNST ERKANNT: Kontrast -{int(contrast_drop * 100)}%, Hintergrund +{int(bg_rise * 100)}% (Index: {r['cloud_score']}).")
                        flags.append("DUNST")

                    if not is_cloudy_heavy:
                        if hfr_increase_raw > max_hfr_increase:
                            reasons.append(f"🔭 FOKUSDRIFT: HFR {r['hfr']:.2f} px (+{int(hfr_increase_raw * 100)}% größer als Referenz {ref_hfr:.2f} px).")
                            flags.append("FOKUS")

                        if r["roundness"] > 0 and r["roundness"] < min_roundness:
                            reasons.append(f"🥚 GUIDING / EIERSTERNE: Stern-Rundheit nur {r['roundness']:.0f}% (Minimum: {int(min_roundness)}%).")
                            flags.append("GUIDING")

                    if bg_increase > max_bg_increase and "WOLKEN" not in flags:
                        reasons.append(f"• Hintergrund heller als Referenz (+{int(bg_increase * 100)}% Helligkeit).")
                        flags.append("HINTERGR.")

                    if not reasons:
                        reasons.append(f"✓ Einwandfrei: Fokus OK (HFR {r['hfr']:.2f} px), Rundheit {r['roundness']:.0f}%, Himmel klar.")
                        r["status"] = "EMPFOHLEN"
                    else:
                        r["status"] = "PRÜFEN: " + "/".join(flags[:2])

                r["reasons"] = reasons

        if halo_reference_changed:
            self._invalidate_halo_calculation()
            self.reevaluate_scores()
            return

        self._update_halo_calculation_button()
        self.update_tree_view()
        if hasattr(self, "timeline_panel"):
            self.timeline_panel.refresh_available_metrics()
            self.timeline_panel.plot.update()

    @staticmethod
    def _badge(state):
        return {"ok": "[OK]", "warn": "[~]", "bad": "[!]"}.get(state, "")

    def update_tree_view(self):
        self.table_model.removeRows(0, self.table_model.rowCount())

        def key_func(result):
            value = result.get(self.sort_column)
            if self.sort_column == "date_obs":
                value = parse_observation_time(value)
            return value is None, value if value is not None else ""

        self.filtered_results = sorted(self.all_results, key=key_func, reverse=self.sort_reverse)

        tag_colors = {
            "ok": "#16794B",
            "warn": "#B54708",
            "bad": "#B42318",
            "uncertain": "#8A5A00",
            "kept": "#276B9A",
            "neutral": self.ui["text"],
        }
        for idx, r in enumerate(self.filtered_results):
            cloud_label = r.get("cloud_label", "☀️ Klar")
            is_cloudy = cloud_label == "☁️ Wolken!" or r.get("hfr", 0) == 0
            if is_cloudy:
                hfr_str = "—"
                round_str = "—"
            else:
                hfr_str = f"{self._badge(r.get('hfr_state', 'ok'))} {r['hfr']:.2f}px"
                round_str = f"{self._badge(r.get('round_state', 'ok'))} {int(r['roundness'])}%" if r.get("roundness", 0) > 0 else "—"

            bg_str = f"{self._badge(r.get('bg_state', 'ok'))} {int(r.get('bg_pct', 100))}%"

            halo_state = r.get("halo_state", "neutral")
            if r.get("halo_pct") is not None:
                halo_str = f"{self._badge(halo_state)} {r['halo_pct']:.1f}% ({r.get('halo_diff', 0.0):+.1f}%)"
            else:
                halo_str = "—"

            cloud_state = {
                "☀️ Klar": "ok",
                "🌫️ Dunst": "warn",
                "☁️ Wolken!": "bad",
                "⚠️ Unsicher": "uncertain",
            }.get(cloud_label, "neutral")
            status = r["status"]
            status_state = "bad" if status.startswith("PRÜFEN") else "ok" if status in ("BESTES", "EMPFOHLEN") else "kept" if status == "BEHALTEN" else "neutral"
            cell_states = {
                "date_obs": "neutral",
                "filter": "neutral",
                "score": "neutral",
                "hfr": "uncertain" if r.get("hfr_state") == "none" else r.get("hfr_state", "neutral"),
                "roundness": "uncertain" if r.get("round_state") == "none" else r.get("round_state", "neutral"),
                "bg_pct": "uncertain" if r.get("bg_state") == "none" else r.get("bg_state", "neutral"),
                "halo": halo_state,
                "clouds": cloud_state,
            }
            has_bad_value = any(state == "bad" for state in cell_states.values()) or r.get("has_streak", False)
            if status.startswith("PRÜFEN"):
                status_state = "bad" if has_bad_value else "warn"
            elif status in ("BESTES", "EMPFOHLEN"):
                status_state = "ok"
            elif status == "BEHALTEN":
                status_state = "kept"
            else:
                status_state = "neutral"
            cell_states["status"] = status_state
            filename_state = "bad" if has_bad_value else "neutral"
            values = {
                "filename": r["filename"],
                "date_obs": format_observation_time(r.get("date_obs")),
                "filter": r["filter"],
                "score": f"{r['score']}",
                "hfr": hfr_str,
                "roundness": round_str,
                "bg_pct": bg_str,
                "halo": halo_str,
                "clouds": cloud_label,
                "status": status,
            }
            cell_states["filename"] = filename_state
            items = []
            for column in self.column_keys:
                item = QStandardItem(values[column])
                item.setForeground(QBrush(QColor(tag_colors.get(cell_states[column], self.ui["text"]))))
                if r.get("path") in self.review_marked_paths:
                    item.setBackground(QBrush(QColor("#FFF2CC")))
                if column == "filename":
                    item.setToolTip(
                        f"Datei: {r['filename']}\nPfad: {r.get('path', values[column])}\n"
                        f"DATE-OBS: {r.get('date_obs') or 'nicht vorhanden'}"
                    )
                elif column == "date_obs":
                    item.setToolTip("Aufnahmezeit aus FITS DATE-OBS, als UTC dargestellt.")
                else:
                    item.setToolTip(values[column])
                items.append(item)
            self.table_model.appendRow(items)

    def save_csv(self):
        if not self.all_results:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "CSV speichern", "", "CSV Dateien (*.csv)"
        )
        if save_path:
            with open(save_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "filename", "path", "filter", "score", "hfr", "roundness", "bg_pct",
                    "halo_pct", "halo_diff", "cloud_score", "cloud_label", "status", "bg", "sharpness",
                    "star_count", "inhomogeneity", "star_contrast", "has_streak", "angle",
                    "date_obs", "background_noise", "regional_metrics"
                ])
                for r in self.all_results:
                    writer.writerow([
                        r["filename"], r["path"], r["filter"], r["score"],
                        r.get("hfr", 0), r.get("roundness", 0), r.get("bg_pct", 100),
                        r.get("halo_pct", ""), r.get("halo_diff", 0.0),
                        r.get("cloud_score", 0), r.get("cloud_label", "☀️ Klar"),
                        r["status"], r["bg"], r["sharpness"],
                        r.get("star_count", 0), r.get("inhomogeneity", 0),
                        r.get("star_contrast", 0), r.get("has_streak"), r.get("angle", ""),
                        r.get("date_obs") or "", r.get("background_noise", ""),
                        json.dumps(r.get("regional_metrics", {}), ensure_ascii=False)
                    ])
            QMessageBox.information(
                self, "Gespeichert",
                f"Analyseergebnisse erfolgreich in {os.path.basename(save_path)} gespeichert."
            )

    def load_csv(self):
        csv_path, _ = QFileDialog.getOpenFileName(self, "CSV laden", "", "CSV Dateien (*.csv)")
        if csv_path:
            try:
                self.halo_calculated = False
                self.halo_reference_paths.clear()
                self.halo_reference_values.clear()
                self.review_marked_paths.clear()
                self.timeline_panel.set_review_mark_count(0)
                self.all_results = []
                self._update_halo_calculation_button()
                self.current_ref_path = None
                with open(csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        angle_val = None
                        if row.get("angle") not in [None, "", "None"]:
                            try:
                                angle_val = float(row["angle"])
                            except ValueError:
                                pass
                        if angle_val is None:
                            angle_val = extract_rotation_angle({}, row["filename"])

                        background_noise = None
                        if row.get("background_noise") not in [None, "", "None"]:
                            try:
                                background_noise = float(row["background_noise"])
                            except ValueError:
                                pass

                        regional_metrics = {}
                        if row.get("regional_metrics"):
                            regional_metrics = json.loads(row["regional_metrics"])
                            if not isinstance(regional_metrics, dict):
                                regional_metrics = {}

                        halo_val = None
                        if row.get("halo_pct") not in [None, "", "None"]:
                            try:
                                halo_val = float(row["halo_pct"])
                            except ValueError:
                                pass

                        self.all_results.append({
                            "filename": row["filename"],
                            "path": row["path"],
                            "filter": normalize_filter_name(row["filter"]),
                            "score": float(row["score"]),
                            "hfr": float(row.get("hfr", 0.0)),
                            "roundness": float(row.get("roundness", 0.0)),
                            "bg_pct": float(row.get("bg_pct", 100.0)),
                            "sharp_pct": 100.0,
                            "cloud_score": float(row.get("cloud_score", 0.0)),
                            "cloud_label": row.get("cloud_label", "☀️ Klar"),
                            "status": row["status"],
                            "bg": float(row["bg"]),
                            "sharpness": float(row["sharpness"]),
                            "star_count": int(float(row.get("star_count", 20))),
                            "regional_metrics": regional_metrics,
                            "inhomogeneity": float(row.get("inhomogeneity", 0.05)),
                            "star_contrast": float(row.get("star_contrast", 0.5)),
                            "background_noise": background_noise,
                            "date_obs": row.get("date_obs") or None,
                            "has_streak": row["has_streak"] == "True",
                            "angle": angle_val,
                            "preview_data": None,
                            "stf_params": None,
                            "stretched_8bit": None,
                            "pil_preview": None,
                            "halo_pct": halo_val,
                            "halo_diff": float(row.get("halo_diff", 0.0)),
                            "reasons": []
                        })
                if self.all_results:
                    self.folder_path = os.path.dirname(self.all_results[0]["path"])
                    self.lbl_folder.setText(f"CSV: {os.path.basename(csv_path)}")
                    self.btn_save_csv.setEnabled(True)
                    self.timeline_panel.set_results(self.all_results)
                    self.reevaluate_scores()
                else:
                    self.timeline_panel.set_results([])
            except Exception as e:
                QMessageBox.critical(self, "Fehler", f"CSV konnte nicht geladen werden: {e}")

    def ensure_preview_loaded(self, item):
        if item.get("pil_preview") is None and os.path.exists(item["path"]):
            res = self.evaluate_fits(item["path"])
            if res is not None:
                item["pil_preview"] = res["pil_preview"]
                item["preview_data"] = res["preview_data"]
                item["stf_params"] = res["stf_params"]
                item["stretched_8bit"] = res["stretched_8bit"]
                if item.get("angle") is None:
                    item["angle"] = res["angle"]

    def on_select_item(self, event):
        selected_items = [index.row() for index in self.tree.selectionModel().selectedRows()]
        if not selected_items:
            self.lbl_selection_count.setText("Keine Auswahl")
            return

        count = len(selected_items)
        if count == 1:
            self.lbl_selection_count.setText("1 Bild ausgewählt")
        else:
            self.lbl_selection_count.setText(f"📌 {count} Bilder ausgewählt (Mehrfachauswahl)")

        first_idx = selected_items[0]
        r = self.filtered_results[first_idx]
        current_filter = r["filter"]

        best_item = self.best_images_by_filter.get(current_filter)
        ref_angle = None
        ref_stf = None
        if best_item:
            self.ensure_preview_loaded(best_item)
            ref_angle = best_item.get("angle")
            ref_stf = best_item.get("stf_params")
            if best_item.get("pil_preview"):
                if self.current_ref_path != best_item["path"] or self.canvas_best.image_raw is None:
                    self.canvas_best.set_image(best_item["pil_preview"], preserve_view=False)
                    self.current_ref_path = best_item["path"]
                title = (
                    f"🏆 Referenz [{current_filter}]: {best_item['filename']} "
                    f"(HFR: {best_item.get('hfr', 0):.2f}px)"
                )
                self.lbl_best_title.setText(title)
                self.lbl_best_title.setToolTip(title)

        self.ensure_preview_loaded(r)

        rot_info = ""
        if r.get("pil_preview"):
            if self.var_lock_stf.isChecked() and ref_stf is not None and r.get("preview_data") is not None:
                stretched_locked = self.apply_stf_with_params(r["preview_data"], *ref_stf)
                preview_to_show = Image.fromarray(stretched_locked)
            else:
                preview_to_show = r["pil_preview"]

            sel_angle = r.get("angle")
            if self.var_auto_rotate.isChecked() and ref_angle is not None and sel_angle is not None:
                diff = (sel_angle - ref_angle) % 360.0
                if 165.0 <= diff <= 195.0:
                    preview_to_show = preview_to_show.rotate(180, expand=False)
                    rot_info = " [🔄 180° Meridian-Flip]"
                elif 15.0 < diff < 345.0:
                    preview_to_show = preview_to_show.rotate(diff, resample=Image.Resampling.BILINEAR, expand=False)
                    rot_info = f" [🔄 {round(diff, 1)}° gedreht]"

            self.canvas_selected.set_image(preview_to_show, preserve_view=True)

        title = f"🔍 Ausgewählt [{current_filter}]: {r['filename']} (Score: {r['score']}){rot_info}"
        self.lbl_selected_title.setText(title)
        self.lbl_selected_title.setToolTip(title)

        if count > 1:
            self.txt_reasons.setPlainText(
                f"📌 {count} BILDER AUSGEWÄHLT.\nAktionen ('Enter' = Behalten, 'Entf' = Aussortieren) gelten für alle markierten Dateien gleichzeitig."
            )
        else:
            is_cloudy = (r.get("cloud_label") == "☁️ Wolken!") or (r.get("hfr", 0) == 0)
            hfr_disp = "— (keine belastbare Sternmessung)" if is_cloudy else f"{self._badge(r.get('hfr_state', 'ok'))} {r.get('hfr', 0):.2f} px ({int(r.get('hfr_pct', 100))}%)"
            round_disp = "—" if is_cloudy else f"{self._badge(r.get('round_state', 'ok'))} {r.get('roundness', 0):.1f}%"
            bg_disp = f"{self._badge(r.get('bg_state', 'ok'))} {int(r.get('bg_pct', 100))}% ({r['bg']:.0f} ADU)"
            halo_disp = f"{r['halo_pct']:.1f}% ({r['halo_diff']:+.1f}%)" if r.get("halo_pct") is not None else "aus"
            noise_value = r.get("background_noise")
            noise_disp = f"{noise_value:.2f} ADU (Vorschau-MAD, nur Diagnose)" if noise_value is not None else "nicht verfügbar"
            metrics_line = (
                f"📊 Fokus (HFR): {hfr_disp}  |  "
                f"Rundheit: {round_disp}  |  "
                f"Hintergrund: {bg_disp}  |  "
                f"Halo: {halo_disp}  |  "
                f"Himmel: {r.get('cloud_label', '☀️ Klar')} (Index: {r.get('cloud_score', 0)}, Sterne: {r.get('star_count', 0)})  |  "
                f"Rauschen: {noise_disp}\n"
            )
            regional_metrics = r.get("regional_metrics") or {}
            region_labels = (
                ("oben_links", "OL"),
                ("oben_rechts", "OR"),
                ("unten_links", "UL"),
                ("unten_rechts", "UR"),
            )
            region_values = []
            for key, label in region_labels:
                region = regional_metrics.get(key)
                if not isinstance(region, dict):
                    continue
                try:
                    region_values.append(
                        f"{label}: HFR {float(region['hfr']):.2f}px / Rundheit "
                        f"{float(region['roundness']):.1f}% (n={int(region['star_count'])})"
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            region_line = (
                "Sternmessung je Bildviertel (ab 3 Sternen): " + " | ".join(region_values)
                if region_values
                else "Sternmessung je Bildviertel: zu wenige messbare Sterne."
            )
            self.txt_reasons.setPlainText(
                metrics_line + region_line + "\n" + "\n".join(r["reasons"])
            )

    def select_next_item(self, last_selected_idx):
        if self.table_model.rowCount() == 0:
            return

        next_idx = min(last_selected_idx + 1, self.table_model.rowCount() - 1)
        index = self.table_model.index(next_idx, 0)
        selection = self.tree.selectionModel()
        selection.clearSelection()
        selection.select(
            index,
            QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows,
        )
        self.tree.setCurrentIndex(index)
        self.tree.scrollTo(index)

    def keep_image(self):
        selected_items = [index.row() for index in self.tree.selectionModel().selectedRows()]
        if not selected_items:
            return

        last_idx = selected_items[-1]

        for idx in selected_items:
            result = self.filtered_results[idx]
            result["status"] = "BEHALTEN"
            self.review_marked_paths.discard(result.get("path"))

        self.timeline_panel.set_review_mark_count(len(self.review_marked_paths))
        self.update_tree_view()
        self.select_next_item(last_idx)

    def reject_image(self):
        selected_items = [index.row() for index in self.tree.selectionModel().selectedRows()]
        if not selected_items:
            return

        last_idx = selected_items[-1]

        reject_dir = os.path.join(self.folder_path, "_REJECTED")
        os.makedirs(reject_dir, exist_ok=True)

        for idx in selected_items:
            r = self.filtered_results[idx]
            if r["status"] == "AUSSORTIERT":
                continue

            old_path = r["path"]
            new_path = os.path.join(reject_dir, r["filename"])
            try:
                if os.path.exists(old_path):
                    shutil.move(old_path, new_path)
                    r["path"] = new_path
                    r["status"] = "AUSSORTIERT"
                    self.review_marked_paths.discard(old_path)
            except Exception as e:
                QMessageBox.critical(
                    self, "Fehler", f"Datei {r['filename']} konnte nicht verschoben werden: {e}"
                )

        self.timeline_panel.set_review_mark_count(len(self.review_marked_paths))
        self.update_tree_view()
        self.select_next_item(last_idx)


if __name__ == "__main__":
    app = QApplication([])
    icon_path = resource_path("favicon.ico")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    window = RBFitsInspectorGUI()
    window.show()
    app.exec()