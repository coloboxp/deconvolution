"""Desktop app for interactive color deconvolution."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from color_deconvolution import ColorDeconvolution

RGBTuple = Tuple[float, float, float]


# ---------------------------------------------------------------------------
# Utility helpers


def array_to_qimage(arr: np.ndarray) -> QtGui.QImage:
    """Convert an RGB NumPy array (H, W, 3) into a QImage."""
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected RGB array with shape (H, W, 3)")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr_c = np.ascontiguousarray(arr)
    h, w = arr_c.shape[:2]
    bytes_per_line = 3 * w
    return QtGui.QImage(arr_c.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888).copy()


def qimage_from_patch(arr: np.ndarray, scale: int = 8) -> QtGui.QPixmap:
    """Create a magnified pixmap from a small RGB patch."""
    qimage = array_to_qimage(arr)
    size = QtCore.QSize(qimage.width() * scale, qimage.height() * scale)
    pixmap = QtGui.QPixmap.fromImage(qimage).scaled(
        size,
        QtCore.Qt.KeepAspectRatio,
        QtCore.Qt.FastTransformation,
    )
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, False)
    pen = QtGui.QPen(QtGui.QColor("red"))
    pen.setWidth(1)
    painter.setPen(pen)
    center_x = pixmap.width() // 2
    center_y = pixmap.height() // 2
    painter.drawLine(center_x, 0, center_x, pixmap.height())
    painter.drawLine(0, center_y, pixmap.width(), center_y)
    painter.end()
    return pixmap


def extract_patch(image: np.ndarray, row: int, col: int, size: int) -> np.ndarray:
    """Return a square patch centered on (row, col), padded as needed."""
    half = size // 2
    h, w = image.shape[:2]

    r0 = row - half
    r1 = row + half + 1
    c0 = col - half
    c1 = col + half + 1

    pad_top = max(0, -r0)
    pad_left = max(0, -c0)
    pad_bottom = max(0, r1 - h)
    pad_right = max(0, c1 - w)

    r0 = max(0, r0)
    c0 = max(0, c0)
    r1 = min(h, r1)
    c1 = min(w, c1)

    patch = image[r0:r1, c0:c1]
    if any((pad_top, pad_bottom, pad_left, pad_right)):
        patch = np.pad(
            patch,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="edge",
        )
    return patch


# ---------------------------------------------------------------------------
# Interactive widgets


class ImageLabel(QtWidgets.QLabel):
    """Label that displays an image and emits coordinates for mouse events."""

    mouseMoved = QtCore.pyqtSignal(int, int)
    mouseClicked = QtCore.pyqtSignal(int, int)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._image_array: Optional[np.ndarray] = None
        self.setMouseTracking(True)

    def set_image_array(self, image: np.ndarray) -> None:
        self._image_array = image
        qimage = array_to_qimage(image)
        pixmap = QtGui.QPixmap.fromImage(qimage)
        self.setPixmap(pixmap)
        self.adjustSize()

    def image_array(self) -> Optional[np.ndarray]:
        return self._image_array

    # ----------------------------- events ---------------------------------

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if self._image_array is None:
            return
        x = int(event.pos().x())
        y = int(event.pos().y())
        if 0 <= x < self._image_array.shape[1] and 0 <= y < self._image_array.shape[0]:
            self.mouseMoved.emit(y, x)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802
        if self._image_array is None:
            return
        if event.button() == QtCore.Qt.LeftButton:
            x = int(event.pos().x())
            y = int(event.pos().y())
            if 0 <= x < self._image_array.shape[1] and 0 <= y < self._image_array.shape[0]:
                self.mouseClicked.emit(y, x)
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# Main application window


@dataclass
class ColorDisplay:
    label: QtWidgets.QLabel
    value_label: QtWidgets.QLabel

    def set_color(self, rgb: Optional[RGBTuple]) -> None:
        if rgb is None:
            self.label.setStyleSheet("background-color: #666; border: 1px solid #333;")
            self.value_label.setText("(not set)")
            return
        r, g, b = [int(round(v)) for v in rgb]
        self.label.setStyleSheet(
            f"background-color: rgb({r}, {g}, {b}); border: 1px solid #222;"
        )
        self.value_label.setText(f"({r}, {g}, {b})")


class MainWindow(QtWidgets.QMainWindow):
    MAGNIFIER_PATCH = 15

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Color Deconvolution Tool")
        self.resize(1200, 700)

        self.original_image: Optional[np.ndarray] = None
        self.processed_image: Optional[np.ndarray] = None
        self.image_path: Optional[Path] = None
        self.sampled_colors: Dict[str, Optional[RGBTuple]] = {
            "paper": None,
            "undesired": None,
            "desired": None,
        }
        self.component_images: Dict[str, Optional[np.ndarray]] = {
            "processed": None,
            "components_both": None,
            "components_desired": None,
            "components_undesired": None,
        }

        self._setup_ui()
        self._connect_signals()
        self._update_state_widgets()

    # ----------------------------- UI setup --------------------------------

    def _setup_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(12)

        # Left column - original image
        left_layout = QtWidgets.QVBoxLayout()
        left_layout.setSpacing(6)
        original_title = QtWidgets.QLabel("Original Image")
        original_title.setStyleSheet("font-weight: bold;")
        left_layout.addWidget(original_title)
        self.original_label = ImageLabel()
        self.original_label.setFrameShape(QtWidgets.QFrame.Box)
        self.original_label.setAlignment(QtCore.Qt.AlignCenter)
        self.original_label.setCursor(QtCore.Qt.CrossCursor)
        original_scroll = QtWidgets.QScrollArea()
        original_scroll.setWidgetResizable(False)
        original_scroll.setWidget(self.original_label)
        original_scroll.setMouseTracking(True)
        original_scroll.viewport().setMouseTracking(True)
        original_scroll.viewport().setCursor(QtCore.Qt.CrossCursor)
        left_layout.addWidget(original_scroll, stretch=1)
        main_layout.addLayout(left_layout, stretch=3)

        # Middle column - control panel
        controls_column = QtWidgets.QVBoxLayout()
        controls_column.setSpacing(6)

        controls_group = QtWidgets.QGroupBox("Controls")
        controls_layout = QtWidgets.QGridLayout(controls_group)
        controls_layout.setContentsMargins(8, 12, 8, 12)
        row = 0

        self.load_button = QtWidgets.QPushButton("Load Image…")
        self.save_button = QtWidgets.QPushButton("Save Result…")
        controls_layout.addWidget(self.load_button, row, 0, 1, 1)
        controls_layout.addWidget(self.save_button, row, 1, 1, 1)
        row += 1

        controls_layout.addWidget(QtWidgets.QLabel("Sampling target:"), row, 0)
        self.sample_group = QtWidgets.QButtonGroup(self)
        sample_layout = QtWidgets.QHBoxLayout()
        self.paper_radio = QtWidgets.QRadioButton("Paper / Background")
        self.undesired_radio = QtWidgets.QRadioButton("Undesired Ink")
        self.desired_radio = QtWidgets.QRadioButton("Desired Ink")
        self.sample_group.addButton(self.paper_radio)
        self.sample_group.addButton(self.undesired_radio)
        self.sample_group.addButton(self.desired_radio)
        sample_layout.addWidget(self.paper_radio)
        sample_layout.addWidget(self.undesired_radio)
        sample_layout.addWidget(self.desired_radio)
        controls_layout.addLayout(sample_layout, row, 1)
        row += 1

        controls_layout.addWidget(QtWidgets.QLabel("Sample size (px):"), row, 0)
        self.sample_size_spin = QtWidgets.QSpinBox()
        self.sample_size_spin.setRange(1, 31)
        self.sample_size_spin.setSingleStep(2)
        self.sample_size_spin.setValue(3)
        controls_layout.addWidget(self.sample_size_spin, row, 1)
        row += 1

        controls_layout.addWidget(QtWidgets.QLabel("Removal mode:"), row, 0)
        self.remove_combo = QtWidgets.QComboBox()
        self.remove_combo.addItems(["undesired", "desired"])
        controls_layout.addWidget(self.remove_combo, row, 1)
        row += 1

        controls_layout.addWidget(QtWidgets.QLabel("Display mode:"), row, 0)
        self.display_mode_combo = QtWidgets.QComboBox()
        self.display_mode_combo.addItem("Processed image", "processed")
        self.display_mode_combo.addItem("Components (cyan/magenta)", "components_both")
        self.display_mode_combo.addItem("Desired component", "components_desired")
        self.display_mode_combo.addItem("Undesired component", "components_undesired")
        self.display_mode_combo.setEnabled(False)
        controls_layout.addWidget(self.display_mode_combo, row, 1)
        row += 1

        # Color displays
        self.paper_display = self._make_color_display("Paper")
        self.undesired_display = self._make_color_display("Undesired")
        self.desired_display = self._make_color_display("Desired")
        for label_widget, display in (
            (QtWidgets.QLabel("Paper color:"), self.paper_display),
            (QtWidgets.QLabel("Undesired color:"), self.undesired_display),
            (QtWidgets.QLabel("Desired color:"), self.desired_display),
        ):
            controls_layout.addWidget(label_widget, row, 0)
            swatch_layout = QtWidgets.QHBoxLayout()
            swatch_layout.addWidget(display.label)
            swatch_layout.addWidget(display.value_label)
            controls_layout.addLayout(swatch_layout, row, 1)
            row += 1

        self.apply_button = QtWidgets.QPushButton("Apply Deconvolution")
        controls_layout.addWidget(self.apply_button, row, 0, 1, 2)
        row += 1

        self.status_label = QtWidgets.QLabel("Pick sample colors from the original image.")
        self.status_label.setWordWrap(True)
        controls_layout.addWidget(self.status_label, row, 0, 1, 2)
        row += 1

        controls_layout.addWidget(QtWidgets.QLabel("Magnifier:"), row, 0)
        self.magnifier_label = QtWidgets.QLabel("Move cursor over the image")
        self.magnifier_label.setFixedSize(160, 160)
        self.magnifier_label.setFrameShape(QtWidgets.QFrame.Box)
        self.magnifier_label.setAlignment(QtCore.Qt.AlignCenter)
        controls_layout.addWidget(self.magnifier_label, row, 1)

        controls_column.addWidget(controls_group)
        main_layout.addLayout(controls_column, stretch=2)

        # Right column - processed image
        right_layout = QtWidgets.QVBoxLayout()
        right_layout.setSpacing(6)
        processed_title = QtWidgets.QLabel("Processed Image")
        processed_title.setStyleSheet("font-weight: bold;")
        right_layout.addWidget(processed_title)
        self.processed_label = QtWidgets.QLabel("Load an image to get started")
        self.processed_label.setFrameShape(QtWidgets.QFrame.Box)
        self.processed_label.setAlignment(QtCore.Qt.AlignCenter)
        processed_scroll = QtWidgets.QScrollArea()
        processed_scroll.setWidgetResizable(False)
        processed_scroll.setWidget(self.processed_label)
        right_layout.addWidget(processed_scroll, stretch=1)
        main_layout.addLayout(right_layout, stretch=3)

    def _make_color_display(self, title: str) -> ColorDisplay:
        swatch = QtWidgets.QLabel()
        swatch.setFixedSize(40, 20)
        value = QtWidgets.QLabel("(not set)")
        value.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        return ColorDisplay(label=swatch, value_label=value)

    def _connect_signals(self) -> None:
        self.load_button.clicked.connect(self._load_image)
        self.save_button.clicked.connect(self._save_image)
        self.apply_button.clicked.connect(self._run_deconvolution)
        self.sample_size_spin.valueChanged.connect(self._enforce_odd_sample)
        self.display_mode_combo.currentIndexChanged.connect(lambda _: self._refresh_displayed_image())
        self.original_label.mouseMoved.connect(self._handle_mouse_move)
        self.original_label.mouseClicked.connect(self._handle_mouse_click)
        self.sample_group.buttonClicked.connect(lambda _: self._update_state_widgets())

    # ----------------------------- helpers --------------------------------

    def _enforce_odd_sample(self, value: int) -> None:
        if value % 2 == 0:
            self.sample_size_spin.blockSignals(True)
            self.sample_size_spin.setValue(value + 1)
            self.sample_size_spin.blockSignals(False)

    def _update_state_widgets(self) -> None:
        for key, display in (
            ("paper", self.paper_display),
            ("undesired", self.undesired_display),
            ("desired", self.desired_display),
        ):
            display.set_color(self.sampled_colors[key])

        all_set = all(self.sampled_colors[key] is not None for key in self.sampled_colors)
        has_image = self.original_image is not None
        self.apply_button.setEnabled(has_image and all_set)

        if not has_image:
            self.status_label.setText("Load an image to begin sampling colors.")
        elif not all_set:
            self.status_label.setText(
                "Select the sampling target and click on the original image to set each color."
            )
        else:
            self.status_label.setText(
                "All colors selected. Adjust options as needed and click 'Apply Deconvolution'."
            )

        has_result = self.processed_image is not None
        self.save_button.setEnabled(has_result)
        self.display_mode_combo.blockSignals(True)
        if not has_result:
            self.display_mode_combo.setCurrentIndex(0)
        self.display_mode_combo.setEnabled(has_result)
        self.display_mode_combo.blockSignals(False)

        if has_result:
            self._refresh_displayed_image()
        else:
            self.processed_label.setPixmap(QtGui.QPixmap())
            self.processed_label.setText("Processed image will appear here.")


    def _refresh_displayed_image(self) -> None:
        if self.processed_image is None:
            self.processed_label.setPixmap(QtGui.QPixmap())
            self.processed_label.setText("Processed image will appear here.")
            return
        mode = self.display_mode_combo.currentData()
        key = mode if isinstance(mode, str) else "processed"
        image = self.component_images.get(key)
        if image is None:
            return
        pixmap = QtGui.QPixmap.fromImage(array_to_qimage(image))
        self.processed_label.setPixmap(pixmap)
        self.processed_label.adjustSize()

    def _current_target(self) -> Optional[str]:
        mapping = {
            self.paper_radio: "paper",
            self.undesired_radio: "undesired",
            self.desired_radio: "desired",
        }
        for radio, key in mapping.items():
            if radio.isChecked():
                return key
        return None

    def _handle_mouse_move(self, row: int, col: int) -> None:
        if self.original_image is None:
            return
        pixel = self.original_image[row, col]
        self.status_label.setText(f"Cursor: (row {row}, col {col}) RGB{tuple(int(x) for x in pixel)}")
        patch = extract_patch(self.original_image, row, col, self.MAGNIFIER_PATCH)
        pixmap = qimage_from_patch(patch, scale=8)
        pixmap = pixmap.scaled(
            self.magnifier_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation
        )
        self.magnifier_label.setPixmap(pixmap)

    def _handle_mouse_click(self, row: int, col: int) -> None:
        target = self._current_target()
        if target is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Sampling target not selected",
                "Choose which reference color you are sampling (paper, undesired, desired).",
            )
            return
        if self.original_image is None:
            return
        sample_size = self.sample_size_spin.value()
        color = ColorDeconvolution.sample_color(self.original_image, (row, col), sample_size)
        self.sampled_colors[target] = color
        self._update_state_widgets()

    # ----------------------------- actions --------------------------------

    def _load_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Image",
            str(self.image_path.parent if self.image_path else Path.cwd()),
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
            arr = np.array(image)
        except Exception as exc:  # pragma: no cover - UI dependent
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to load image:\n{exc}")
            return

        self.image_path = Path(path)
        self.original_image = arr
        self.processed_image = None
        self.component_images = {key: None for key in self.component_images}
        self.sampled_colors = {key: None for key in self.sampled_colors}
        self.original_label.set_image_array(arr)
        self.processed_label.setPixmap(QtGui.QPixmap())
        self.processed_label.setText("Processed image will appear here.")
        self.setWindowTitle(f"Color Deconvolution Tool - {self.image_path.name}")
        self.paper_radio.setChecked(True)
        self._update_state_widgets()

    def _save_image(self) -> None:
        if self.processed_image is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Processed Image",
            str(self.image_path.parent if self.image_path else Path.cwd() / "processed.png"),
            "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif)",
        )
        if not path:
            return
        try:
            Image.fromarray(self.processed_image).save(path)
        except Exception as exc:  # pragma: no cover - UI dependent
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to save image:\n{exc}")

    def _run_deconvolution(self) -> None:
        if self.original_image is None:
            return
        if not all(self.sampled_colors[key] is not None for key in self.sampled_colors):
            QtWidgets.QMessageBox.warning(
                self,
                "Missing colors",
                "Please sample paper, undesired, and desired colors before processing.",
            )
            return

        paper = self.sampled_colors["paper"]
        undesired = self.sampled_colors["undesired"]
        desired = self.sampled_colors["desired"]
        try:
            cd = ColorDeconvolution(paper, undesired, desired)
            result = cd.remove(self.original_image, remove=self.remove_combo.currentText())
            components_both = cd.component_image(self.original_image, component="both")
            components_desired = cd.component_image(self.original_image, component="d")
            components_undesired = cd.component_image(self.original_image, component="u")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Processing error", str(exc))
            return

        def ensure_rgb(arr: np.ndarray) -> np.ndarray:
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=2)
            arr = np.ascontiguousarray(arr)
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return arr

        self.processed_image = ensure_rgb(result)
        self.component_images = {
            "processed": self.processed_image,
            "components_both": ensure_rgb(components_both),
            "components_desired": ensure_rgb(components_desired),
            "components_undesired": ensure_rgb(components_undesired),
        }
        self.display_mode_combo.blockSignals(True)
        self.display_mode_combo.setCurrentIndex(0)
        self.display_mode_combo.blockSignals(False)
        self._update_state_widgets()
        self.status_label.setText("Processing complete. You can save the result or resample colors.")


# ---------------------------------------------------------------------------
# Entrypoint


def ensure_virtualenv() -> None:
    in_venv = (getattr(sys, "base_prefix", sys.prefix) != sys.prefix) or bool(os.environ.get("VIRTUAL_ENV"))
    if not in_venv:
        sys.stderr.write("This application must be run inside a Python virtual environment.\n")
        sys.stderr.write("Activate a venv (e.g. 'python -m venv .venv' and 'source .venv/bin/activate') before launching.\n")
        raise SystemExit(2)


def run() -> None:
    ensure_virtualenv()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Color Deconvolution Tool")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()
