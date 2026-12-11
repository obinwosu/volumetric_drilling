#!/usr/bin/env python3
"""Place the landmarks of an MRI-only retrosigmoid volume by hand.

    python3 scripts/retrosigmoid/localize_clicks.py <work folder>

Click any view to move the crosshair, scroll to change slice, press Enter to place the current
landmark. Points are saved to <work>/clicks.json (LPS mm) after every placement.
Needs <work>/click_views.npz from prepare_click_views.py. System Python (PyQt5, numpy).
"""
import json
import pathlib
import sys

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QListWidget, QMainWindow, QPushButton,
                             QShortcut, QVBoxLayout, QWidget)

VIEW_PX = 430
BASE_SCALE = 1.6  # screen pixels per 0.4 mm voxel at zoom 1
SERIES = {"t2": "T2 SPACE", "t1_ax": "Post-contrast T1, axial", "t1_cor": "Post-contrast T1, coronal"}
LANDMARKS = [
    ("inner_ear", "Inner ear", "t2", "Center of the vestibule."),
    ("porus", "Porus", "t2", "Center of the porus acusticus, at the medial end of the IAC."),
    ("fundus", "Fundus", "t2", "Lateral end of the IAC."),
    ("sigmoid", "Sigmoid", "t1_ax", "Center of the sigmoid sinus, at about the level of the IAC."),
    ("jugular_bulb", "Jugular bulb", "t1_cor", "Top of the jugular bulb dome."),
]


class SliceView(QLabel):
    """One plane. u is the image column, v the row; rows run head-up on coronal and sagittal."""

    def __init__(self, owner, axis, title):
        super().__init__()
        self.owner, self.axis, self.title = owner, axis, title
        self.setFixedSize(VIEW_PX, VIEW_PX)

    def plane(self):
        volume, (z, y, x) = self.owner.volume(), self.owner.cross
        nz = volume.shape[0]
        if self.axis == 0:
            return volume[z], x, y
        if self.axis == 1:
            return volume[:, y][::-1], x, nz - 1 - z
        return volume[:, :, x][::-1], y, nz - 1 - z

    def scale(self):
        return BASE_SCALE * self.owner.zoom

    def refresh(self):
        image, cu, cv = self.plane()
        grid = (np.arange(VIEW_PX) - VIEW_PX / 2) / self.scale()
        us, vs = np.round(cu + grid).astype(int), np.round(cv + grid).astype(int)
        shown = image[np.ix_(np.clip(vs, 0, image.shape[0] - 1), np.clip(us, 0, image.shape[1] - 1))]
        shown = np.where(((vs < 0) | (vs >= image.shape[0]))[:, None] | ((us < 0) | (us >= image.shape[1]))[None, :], 0, shown)
        data = np.ascontiguousarray(shown.astype(np.uint8))
        pixmap = QPixmap.fromImage(QImage(data.data, VIEW_PX, VIEW_PX, VIEW_PX, QImage.Format_Grayscale8).copy())
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor(255, 210, 0, 150), 1))
        middle = VIEW_PX // 2
        painter.drawLine(middle, 0, middle, middle - 8)
        painter.drawLine(middle, middle + 8, middle, VIEW_PX)
        painter.drawLine(0, middle, middle - 8, middle)
        painter.drawLine(middle + 8, middle, VIEW_PX, middle)
        painter.setPen(QColor(120, 220, 255))
        painter.drawText(6, 16, self.title)
        if self.axis in (0, 1):
            painter.drawText(6, VIEW_PX - 6, "patient right")
        painter.setPen(QColor(90, 255, 120))
        for key, point in self.owner.points.items():
            index = self.owner.to_index(point)
            if abs(index[self.axis] - self.owner.cross[self.axis]) > 3:
                continue
            u, v = {0: (index[2], index[1]), 1: (index[2], image.shape[0] - 1 - index[0]),
                    2: (index[1], image.shape[0] - 1 - index[0])}[self.axis]
            px, py = int((u - cu) * self.scale() + VIEW_PX / 2), int((v - cv) * self.scale() + VIEW_PX / 2)
            painter.drawEllipse(px - 4, py - 4, 8, 8)
            painter.drawText(px + 6, py - 6, self.owner.names[key])
        painter.end()
        self.setPixmap(pixmap)

    def mousePressEvent(self, event):
        image, cu, cv = self.plane()
        u = int(round(cu + (event.x() - VIEW_PX / 2) / self.scale()))
        v = int(round(cv + (event.y() - VIEW_PX / 2) / self.scale()))
        u, v = int(np.clip(u, 0, image.shape[1] - 1)), int(np.clip(v, 0, image.shape[0] - 1))
        z, y, x = self.owner.cross
        nz = self.owner.volume().shape[0]
        self.owner.cross = {0: [z, v, u], 1: [nz - 1 - v, y, u], 2: [nz - 1 - v, u, x]}[self.axis]
        self.owner.refresh()

    def wheelEvent(self, event):
        step = 1 if event.angleDelta().y() > 0 else -1
        limit = self.owner.volume().shape[self.axis] - 1
        self.owner.cross[self.axis] = int(np.clip(self.owner.cross[self.axis] + step, 0, limit))
        self.owner.refresh()


class ClickWindow(QMainWindow):
    def __init__(self, work):
        super().__init__()
        self.work = pathlib.Path(work)
        data = np.load(self.work / "click_views.npz")
        self.volumes = {key: data[key] for key in SERIES}
        self.origin, self.spacing = np.array(data["origin"], float), float(data["spacing"])
        self.names = {key: name for key, name, _, _ in LANDMARKS}
        self.path = self.work / "clicks.json"
        self.points = json.loads(self.path.read_text()) if self.path.is_file() else {}
        self.series, self.zoom, self.current = "t2", 2, 0
        shape = self.volumes["t2"].shape
        self.cross = [shape[0] // 2, shape[1] // 2, shape[2] // 4]  # start on the patient's right
        self.setWindowTitle("Retrosigmoid landmarks")
        self.views = [SliceView(self, 0, "Axial"), SliceView(self, 1, "Coronal"), SliceView(self, 2, "Sagittal")]
        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        self.prompt.setMinimumHeight(64)
        self.items = QListWidget()
        self.items.currentRowChanged.connect(self.select)
        self.series_box = QComboBox()
        for key, label in SERIES.items():
            self.series_box.addItem(label, key)
        self.series_box.currentIndexChanged.connect(self.pick_series)
        self.zoom_box = QComboBox()
        self.zoom_box.addItems(["Zoom 1x", "Zoom 2x", "Zoom 4x", "Zoom 6x"])
        self.zoom_box.setCurrentIndex(1)
        self.zoom_box.currentIndexChanged.connect(self.pick_zoom)
        self.place_button = QPushButton("Place landmark (Enter)")
        self.place_button.clicked.connect(self.place)
        for key in (Qt.Key_Return, Qt.Key_Enter):  # works whichever control has focus
            QShortcut(QKeySequence(key), self, activated=self.place)
        self.done_button = QPushButton("Done")
        self.done_button.clicked.connect(self.close)
        side = QVBoxLayout()
        for widget in (self.prompt, self.items, self.series_box, self.zoom_box, self.place_button, self.done_button):
            side.addWidget(widget)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(VIEW_PX)
        top, bottom, column = QHBoxLayout(), QHBoxLayout(), QVBoxLayout()
        top.addWidget(self.views[0])
        top.addWidget(self.views[1])
        bottom.addWidget(self.views[2])
        bottom.addWidget(panel)
        column.addLayout(top)
        column.addLayout(bottom)
        root = QWidget()
        root.setLayout(column)
        self.setCentralWidget(root)
        self.update_items()
        first = next((i for i, item in enumerate(LANDMARKS) if item[0] not in self.points), 0)
        self.items.setCurrentRow(first)

    def volume(self):
        return self.volumes[self.series]

    def to_index(self, point):
        x, y, z = np.round((np.array(point) - self.origin) / self.spacing).astype(int)
        return [int(z), int(y), int(x)]

    def to_point(self):
        z, y, x = self.cross
        return (self.origin + np.array([x, y, z]) * self.spacing).round(2).tolist()

    def update_items(self):
        row = self.current
        self.items.blockSignals(True)
        self.items.clear()
        for key, name, _, _ in LANDMARKS:
            self.items.addItem(("[placed]  " if key in self.points else "[ ]  ") + name)
        self.items.setCurrentRow(row)
        self.items.blockSignals(False)
        self.done_button.setEnabled(all(item[0] in self.points for item in LANDMARKS))

    def select(self, row):
        if row < 0:
            return
        self.current = row
        key, name, series, text = LANDMARKS[row]
        self.prompt.setText(f"<b>{name}</b><br>{text}")
        self.series_box.setCurrentIndex(list(SERIES).index(series))
        if key in self.points:
            self.cross = self.to_index(self.points[key])
        self.refresh()

    def pick_series(self, index):
        self.series = self.series_box.itemData(index)
        self.refresh()

    def pick_zoom(self, index):
        self.zoom = (1, 2, 4, 6)[index]
        self.refresh()

    def place(self):
        key = LANDMARKS[self.current][0]
        self.points[key] = self.to_point()
        self.path.write_text(json.dumps(self.points, indent=2))
        following = next((i for i, item in enumerate(LANDMARKS) if item[0] not in self.points), self.current)
        self.current = following
        self.update_items()
        self.select(following)

    def refresh(self):
        if hasattr(self, "views"):
            for view in self.views:
                view.refresh()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    app = QApplication(sys.argv[:1])
    window = ClickWindow(sys.argv[1])
    window.show()
    window.setFocus()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
