"""Launcher tab "Review & edit": check a segmentation on its scans before it goes to the Skull Base Viewer.

A case (built in Add a volume: a CT, a CT + registered MRI, or an MRI run through the VS-SEG pipeline) is
shown like 3D Slicer's segment editor: axial / coronal / sagittal views of any of its series (CT,
T2, contrast T1, ...; all registered, so the structures stay put whichever is underneath), every
structure overlaid with its own colour, show / hide and opacity, volumes and tumor diameters, a
ruler (right-drag). Each structure can be marked as checked. Then the case goes on:
  Add to simulator    a drillable anatomy from the case (needs its CT): Ding's labels + the tumor + review
                      corrections (scripts/segmentation/case_to_volume.py), added to the anatomy list
  Publish             the 3D viewer (browser / iPad), which shows which structures were checked

The data come from the skull base viewer repo (~/vs-skullbase-pipeline): its scripts/review_bundle.py
resamples a case's series and structures onto one grid (<case>/review/), run in that repo's
environment the first time a case is opened (a few seconds). Checks go to <case>/review/review.json.
"""
from __future__ import annotations

import datetime
import getpass
import json
import os
import pathlib
import shlex

import numpy as np
from PyQt5 import QtWidgets
from PyQt5.QtCore import QProcess, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QDesktopServices, QImage, QPainter, QPen, QPixmap

VIEWER_REPO = pathlib.Path(os.environ.get("SKULLBASE_VIEWER_REPO", pathlib.Path.home() / "vs-skullbase-pipeline"))
CASES = VIEWER_REPO / "data" / "cases"
VIEWER_URL = os.environ.get("SKULLBASE_VIEWER_URL", "http://127.0.0.1:8770")
PREFIXES = ("FIVRS_", "IMPORT_", "VSSEG")
CASE_TO_VOLUME = pathlib.Path(__file__).resolve().parents[1] / "segmentation" / "case_to_volume.py"
CT_WINDOWS = {"Bone": (-400, 2000), "Soft tissue": (-160, 240), "Wide": (-1000, 3000)}


def hex_rgb(color: str) -> np.ndarray:
    c = color.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


def outline(m: np.ndarray) -> np.ndarray:
    """Edge pixels of a 2D mask (4-neighbourhood)."""
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]
    inner[:-1, :] &= m[1:, :]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return m & ~inner


def compose(gray: np.ndarray, overlays, fill: float, edges: bool) -> np.ndarray:
    """gray (0..1) + [(mask, rgb)] -> RGB uint8."""
    rgb = np.repeat(gray[..., None], 3, -1)
    for m, color in overlays:
        if not m.any():
            continue
        if fill > 0:
            rgb[m] = rgb[m] * (1 - fill) + color * fill
        if edges:
            rgb[outline(m)] = color
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def list_cases() -> list[tuple[str, str, dict]]:
    """(folder name, label, case_info) of the viewer repo's cases: imports newest first, then VS-SEG."""
    out = []
    if not CASES.is_dir():
        return out
    for d in CASES.iterdir():
        if not d.name.startswith(PREFIXES) or not ((d / "t2.nii.gz").exists() or (d / "ct" / "labels.nii.gz").exists()):
            continue
        try:
            info = json.loads((d / "case_info.json").read_text())
        except (OSError, ValueError):
            info = {}
        kind = "CT" if (d / "ct").is_dir() else "MRI"
        if kind == "CT" and info.get("mri"):
            kind = "CT + MRI"
        state = "published" if (d / "viewer.html").exists() else "not published"
        checked = ""
        rj = d / "review" / "review.json"
        if rj.exists():
            try:
                n = sum(1 for v in json.loads(rj.read_text()).get("structures", {}).values() if v.get("checked"))
                checked = f", {n} checked" if n else ""
            except (OSError, ValueError):
                pass
        label = f"{info.get('name') or d.name}  |  {kind}  |  {state}{checked}"
        out.append((d.name, label, info))
    imports = sorted([c for c in out if not c[0].startswith("VSSEG")], key=lambda c: c[2].get("published", ""),
                     reverse=True)
    return imports + sorted([c for c in out if c[0].startswith("VSSEG")])


class ReviewView(QtWidgets.QLabel):
    """One plane. Left click: move the crosshair; wheel: slices; right-drag: ruler."""

    clicked = pyqtSignal(float, float, bool)  # column, row, Shift held
    edited = pyqtSignal(float, float, bool, bool)  # edit mode: column, row, Shift held, press (else drag)
    scrolled = pyqtSignal(int)
    ruler = pyqtSignal(object)  # (c0, r0, c1, r1) in plane pixels, or None

    def __init__(self, title):
        super().__init__()
        self.title = title
        self.setMinimumSize(260, 240)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: black;")
        self.image = None
        self.cross = None
        self.marks = ("", "")
        self.line = None  # ruler (c0, r0, c1, r1)
        self.line_text = ""
        self._scale, self._offset = 1.0, (0, 0)
        self._drag = None

    def show_rgb(self, rgb, cross, marks):
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.cross, self.marks = cross, marks
        self._redraw()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._redraw()

    def _redraw(self):
        if self.image is None:
            return
        target = self.size()
        pix = QPixmap.fromImage(self.image).scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._scale = pix.width() / self.image.width()
        self._offset = ((target.width() - pix.width()) / 2, (target.height() - pix.height()) / 2)
        painter = QPainter(pix)
        if self.cross is not None:
            c, r = (v * self._scale for v in self.cross)
            painter.setPen(QPen(QColor(255, 200, 0, 110), 1, Qt.DashLine))
            painter.drawLine(int(c), 0, int(c), pix.height())
            painter.drawLine(0, int(r), pix.width(), int(r))
        if self.line is not None:
            c0, r0, c1, r1 = (v * self._scale for v in self.line)
            painter.setPen(QPen(QColor(255, 255, 0), 2))
            painter.drawLine(int(c0), int(r0), int(c1), int(r1))
            painter.drawText(int(c1) + 6, int(r1) - 6, self.line_text)
        painter.setPen(QColor(120, 200, 255))
        painter.drawText(6, 16, self.title)
        if self.marks[0]:
            painter.drawText(6, pix.height() // 2, self.marks[0])
        if self.marks[1]:
            painter.drawText(pix.width() - 14, pix.height() // 2, self.marks[1])
        painter.end()
        self.setPixmap(pix)

    def _where(self, event):
        if self.image is None:
            return None
        c = (event.x() - self._offset[0]) / self._scale
        r = (event.y() - self._offset[1]) / self._scale
        return (c, r) if 0 <= c < self.image.width() and 0 <= r < self.image.height() else None

    def wheelEvent(self, event):
        steps = event.angleDelta().y() // 120
        if steps:
            self.scrolled.emit(int(steps))

    def mousePressEvent(self, event):
        where = self._where(event)
        if where is None:
            return
        if event.button() == Qt.RightButton:
            self._drag = where
            self.line = (*where, *where)
            self.ruler.emit(self.line)
        elif getattr(self, "edit_mode", False):
            self.edited.emit(where[0], where[1], bool(event.modifiers() & Qt.ShiftModifier), True)
        else:
            self.clicked.emit(where[0], where[1], bool(event.modifiers() & Qt.ShiftModifier))

    def mouseMoveEvent(self, event):
        where = self._where(event)
        if where is None:
            return
        if self._drag is not None and event.buttons() & Qt.RightButton:
            self.line = (*self._drag, *where)
            self.ruler.emit(self.line)
        elif event.buttons() & Qt.LeftButton and getattr(self, "edit_mode", False):
            self.edited.emit(where[0], where[1], False, False)
        elif event.buttons() & Qt.LeftButton:
            self.clicked.emit(where[0], where[1], False)

    def mouseReleaseEvent(self, event):
        self._drag = None


class EditVolumePanel(QtWidgets.QWidget):
    published = pyqtSignal(str)

    def __init__(self, ui=None):
        super().__init__()
        self.ui = ui
        self.case = None
        self.bundle = None
        self.vols = {}  # series key -> int16 zyx
        self.masks = {}  # structure key -> bool zyx (unpacked when first shown)
        self._packed = None
        self.cursor = None  # (z, y, x)
        self.review = {}
        self._job = None
        self._out = ""
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._sim = QProcess(self)
        self._sim.setProcessChannelMode(QProcess.MergedChannels)
        self._sim.readyReadStandardOutput.connect(self._sim_read)
        self._sim.finished.connect(self._sim_finished)
        self._sim_out = ""
        self.edit = None                 # the structure being edited (see _edit_begin)
        self._ew = QProcess(self)        # nnInteractive / save worker (viewer repo env), started on demand
        self._ew.setProcessChannelMode(QProcess.SeparateChannels)
        self._ew.readyReadStandardOutput.connect(self._ew_read)
        self._ew_buf, self._ew_queue = "", []
        self._build()
        self.refresh_cases()

    # ------------------------------------------------------------ layout

    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Case"))
        self.case_combo = QtWidgets.QComboBox()
        self.case_combo.setMinimumWidth(420)
        self.case_combo.activated.connect(lambda i: self.open_case(self.case_combo.itemData(i)))
        top.addWidget(self.case_combo, 1)
        refresh = QtWidgets.QPushButton("Refresh")
        refresh.setToolTip("List the cases again (new imports, publishes).")
        refresh.clicked.connect(self.refresh_cases)
        top.addWidget(refresh)
        top.addSpacing(16)
        top.addWidget(QtWidgets.QLabel("Series"))
        self.series_combo = QtWidgets.QComboBox()
        self.series_combo.setMinimumWidth(260)
        self.series_combo.setToolTip("The image under the structures. All series are registered to each other,\n"
                                     "so the structures stay where they are.")
        self.series_combo.currentIndexChanged.connect(self._series_changed)
        top.addWidget(self.series_combo)
        self.window_combo = QtWidgets.QComboBox()
        for name in CT_WINDOWS:
            self.window_combo.addItem(f"{name} window", name)
        self.window_combo.currentIndexChanged.connect(self._window_preset)
        top.addWidget(self.window_combo)
        top.addWidget(QtWidgets.QLabel("Contrast"))
        self.low_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.high_slider = QtWidgets.QSlider(Qt.Horizontal)
        for s, tip in ((self.low_slider, "Black level"), (self.high_slider, "White level")):
            s.setFixedWidth(110)
            s.setToolTip(tip)
            s.valueChanged.connect(self._update_views)
            top.addWidget(s)
        layout.addLayout(top)

        body = QtWidgets.QHBoxLayout()
        views = QtWidgets.QVBoxLayout()
        row = QtWidgets.QHBoxLayout()
        self.axial, self.coronal, self.sagittal = ReviewView("Axial"), ReviewView("Coronal"), ReviewView("Sagittal")
        for plane, view in (("axial", self.axial), ("coronal", self.coronal), ("sagittal", self.sagittal)):
            row.addWidget(view)
            view.clicked.connect(lambda c, r, shift, p=plane: self._clicked(p, c, r))
            view.ruler.connect(lambda line, p=plane, v=view: self._ruler(p, v, line))
            view.edited.connect(lambda c, r, shift, press, p=plane: self._edit_event(p, c, r, shift, press))
            view.setToolTip("Click: move the crosshair (the other views follow).\nMouse wheel: move through the "
                            "slices.\nRight-drag: measure a distance.")
        self.axial.scrolled.connect(lambda n: self._move(0, n))
        self.coronal.scrolled.connect(lambda n: self._move(1, -n))
        self.sagittal.scrolled.connect(lambda n: self._move(2, n))
        views.addLayout(row, 1)
        self.position_label = QtWidgets.QLabel("")
        self.position_label.setStyleSheet("color: gray;")
        views.addWidget(self.position_label)
        body.addLayout(views, 3)

        side = QtWidgets.QVBoxLayout()
        self.table = QtWidgets.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Show", "Structure", "Volume", "Checked", "Source"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumWidth(430)
        self.table.itemChanged.connect(self._table_changed)
        self.table.cellDoubleClicked.connect(lambda r, _c: self._go_to(r))
        self.table.setToolTip("Double-click a structure: go to it.\nShow: overlay on / off. Checked: you looked at it "
                              "on the scans and it is right.")
        side.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Fill"))
        self.fill_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.fill_slider.setRange(0, 100)
        self.fill_slider.setValue(35)
        self.fill_slider.setToolTip("Overlay opacity (0: outlines only).")
        self.fill_slider.valueChanged.connect(self._update_views)
        row.addWidget(self.fill_slider, 1)
        self.edge_check = QtWidgets.QCheckBox("Outlines")
        self.edge_check.setChecked(True)
        self.edge_check.toggled.connect(self._update_views)
        row.addWidget(self.edge_check)
        self.hide_all = QtWidgets.QCheckBox("Hide all (H)")
        self.hide_all.setToolTip("Flick the overlays off and on to compare with the scan underneath.")
        self.hide_all.toggled.connect(self._update_views)
        row.addWidget(self.hide_all)
        side.addLayout(row)
        self.measure_label = QtWidgets.QLabel("")
        self.measure_label.setWordWrap(True)
        self.measure_label.setTextFormat(Qt.RichText)
        side.addWidget(self.measure_label)
        side.addWidget(self._build_editor())
        body.addLayout(side, 2)
        layout.addLayout(body, 1)

        bottom = QtWidgets.QHBoxLayout()
        self.review_label = QtWidgets.QLabel("")
        bottom.addWidget(self.review_label, 1)
        self.rebuild_button = QtWidgets.QPushButton("Reload from the case")
        self.rebuild_button.setToolTip("Rebuild the review data (after a correction or a pipeline rerun).")
        self.rebuild_button.clicked.connect(lambda: self.open_case(self.case, rebuild=True))
        bottom.addWidget(self.rebuild_button)
        layout.addLayout(bottom)

        out = QtWidgets.QGroupBox("When it is right: send it on")
        bottom = QtWidgets.QHBoxLayout(out)
        bottom.addWidget(QtWidgets.QLabel("Simulator anatomy"))
        self.sim_name = QtWidgets.QLineEdit()
        self.sim_name.setPlaceholderText("name in the anatomy list")
        bottom.addWidget(self.sim_name, 1)
        self.sim_factor = QtWidgets.QComboBox()
        self.sim_factor.addItem("0.2 mm voxels (like Anatomy A-I)", 2)
        self.sim_factor.addItem("0.1 mm voxels (full model resolution)", 1)
        bottom.addWidget(self.sim_factor)
        self.sim_start = QtWidgets.QCheckBox("then start the simulator")
        bottom.addWidget(self.sim_start)
        self.sim_button = QtWidgets.QPushButton("Add to simulator")
        self.sim_button.setStyleSheet("font-weight: bold; padding: 6px;")
        self.sim_button.setToolTip("A drillable anatomy from this case: the CT model's labels, the tumor and your "
                                   "corrections. Needs a CT.")
        self.sim_button.clicked.connect(self._add_to_simulator)
        bottom.addWidget(self.sim_button)
        bottom.addSpacing(18)
        self.publish_button = QtWidgets.QPushButton("Publish to Skull Base Viewer")
        self.publish_button.setStyleSheet("font-weight: bold; padding: 6px;")
        self.publish_button.clicked.connect(self._publish)
        bottom.addWidget(self.publish_button)
        self.open_button = QtWidgets.QPushButton("Open viewer")
        self.open_button.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl(f"{VIEWER_URL}/{self.case}/viewer.html")))
        bottom.addWidget(self.open_button)
        layout.addWidget(out)
        self.status = QtWidgets.QLabel("")
        self.status.setStyleSheet("color: gray;")
        layout.addWidget(self.status)
        QtWidgets.QShortcut(Qt.Key_H, self, activated=self.hide_all.toggle)
        self._set_enabled()

    def _set_enabled(self):
        busy = self._process.state() != QProcess.NotRunning
        have = self.bundle is not None
        for w in (self.publish_button, self.rebuild_button):
            w.setEnabled(have and not busy)
        sim_busy = self._sim.state() != QProcess.NotRunning
        has_ct = have and self.bundle.get("kind") == "ct"
        self.sim_button.setEnabled(has_ct and not sim_busy)
        self.sim_button.setToolTip("" if has_ct or not have else "This case has no CT: a simulator anatomy needs the "
                                   "temporal bone CT.")
        self.open_button.setEnabled(bool(self.case) and (CASES / str(self.case) / "viewer.html").exists())
        self.case_combo.setEnabled(not busy)
        if hasattr(self, "edit_button"):
            self._edit_enabled()

    # ------------------------------------------------------------ cases

    def refresh_cases(self):
        current = self.case
        self.case_combo.blockSignals(True)
        self.case_combo.clear()
        self.case_combo.addItem("Choose a case...", None)
        for name, label, _info in list_cases():
            self.case_combo.addItem(label, name)
        i = self.case_combo.findData(current) if current else 0
        self.case_combo.setCurrentIndex(max(i, 0))
        self.case_combo.blockSignals(False)
        if not CASES.is_dir():
            self.status.setText(f"Skull base viewer cases not found in {CASES}")

    def open_case(self, name, rebuild=False):
        """Show a case (folder name in the viewer repo's data/cases); builds its review data if needed."""
        if not name:
            return
        self.case = name
        i = self.case_combo.findData(name)
        if i < 0:
            self.refresh_cases()
            i = self.case_combo.findData(name)
        if i >= 0:
            self.case_combo.setCurrentIndex(i)
        bundle = CASES / name / "review" / "bundle.json"
        if rebuild or not bundle.exists() or self._stale(CASES / name, bundle):
            self.status.setText(f"Preparing {name} for review...")
            self._run("bundle", ["python", "-u", "scripts/review_bundle.py", str(CASES / name)])
        else:
            self._load(bundle)

    @staticmethod
    def _stale(d: pathlib.Path, bundle: pathlib.Path) -> bool:
        """Any segmentation or series newer than the review data."""
        t = bundle.stat().st_mtime
        for pattern in ("*.nii.gz", "ct/*.nii.gz", "tumor/*.nii.gz", "inner_ear/*.nii.gz", "venous/*.nii.gz",
                        "structures/*.nii.gz", "corrections/*.nii.gz", "mri/*.nii.gz"):
            if any(f.stat().st_mtime > t for f in d.glob(pattern)):
                return True
        return False

    def _load(self, bundle_file, keep_view=False):
        keep = (list(self.cursor) if self.cursor else None, self.series_combo.currentData()) if keep_view else None
        b = json.loads(pathlib.Path(bundle_file).read_text())
        folder = pathlib.Path(bundle_file).parent
        self.bundle, self.folder = b, folder
        self.vols, self.masks = {}, {}
        self._packed = np.load(folder / "masks.npz")
        self.size_zyx = tuple(b["grid"]["size"][::-1])
        self.spacing = float(b["grid"]["spacing"][0])
        rj = folder / "review.json"
        self.review = json.loads(rj.read_text()) if rj.exists() else {"structures": {}}
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        for s in b["series"]:
            self.series_combo.addItem(s["label"], s["key"])
        self.series_combo.blockSignals(False)
        self._fill_table()
        self.cursor = None
        self.ruler_text = ""
        for view in (self.axial, self.coronal, self.sagittal):
            view.line = None
        self._series_changed()
        keys = [s["key"] for s in b["structures"]]
        start = next((k for k in ("tumor", "labyrinth") if k in keys), keys[0] if keys else None)
        if keep and keep[0]:
            i = self.series_combo.findData(keep[1])
            if i >= 0:
                self.series_combo.setCurrentIndex(i)
            self.cursor = keep[0]
            self._update_views()
        elif start is not None:
            self._go_to(keys.index(start))
        self._show_measurements()
        self._update_review_label()
        if not self.sim_name.text().strip() or self.sim_name.property("case") != self.case:
            self.sim_name.setText(b["title"] + (" + tumor" if any(x["key"] == "tumor" for x in b["structures"]) else ""))
            self.sim_name.setProperty("case", self.case)
        self.status.setText(f"{b['title']}: {len(b['series'])} series, {len(b['structures'])} structures, "
                            f"{self.spacing:.2f} mm display grid.")
        self._set_enabled()

    # ------------------------------------------------------------ structures

    def _fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        checks = self.review.get("structures", {})
        for row, s in enumerate(self.bundle["structures"]):
            self.table.insertRow(row)
            show = QtWidgets.QTableWidgetItem()
            show.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            show.setCheckState(Qt.Checked if s["visible"] else Qt.Unchecked)
            self.table.setItem(row, 0, show)
            name = QtWidgets.QTableWidgetItem(s["name"])
            name.setForeground(QColor(s["color"]))
            name.setData(Qt.UserRole, s["key"])
            self.table.setItem(row, 1, name)
            ml = s["volume_ml"]
            text = f"{ml:.2f} mL" if ml >= 0.1 else f"{ml * 1000:.0f} µL" if ml >= 0.001 else "< 1 µL"
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(text))
            checked = QtWidgets.QTableWidgetItem()
            checked.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            checked.setCheckState(Qt.Checked if checks.get(s["key"], {}).get("checked") else Qt.Unchecked)
            self.table.setItem(row, 3, checked)
            self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(s["source"]))
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def _table_changed(self, item):
        if item.column() == 0:
            self._update_views()
        elif item.column() == 3:
            key = self.bundle["structures"][item.row()]["key"]
            entry = {"checked": item.checkState() == Qt.Checked, "by": getpass.getuser(),
                     "at": datetime.datetime.now().isoformat(timespec="seconds"),
                     "series_viewed": self.series_combo.currentData()}
            self.review.setdefault("structures", {})[key] = entry
            self._save_review()

    def _save_review(self):
        self.review["case"] = self.case
        (self.folder / "review.json").write_text(json.dumps(self.review, indent=2))
        self._update_review_label()

    def _update_review_label(self):
        structs = self.bundle["structures"] if self.bundle else []
        checks = self.review.get("structures", {})
        n = sum(1 for s in structs if checks.get(s["key"], {}).get("checked"))
        tumor = any(s["key"] == "tumor" for s in structs)
        tumor_ok = checks.get("tumor", {}).get("checked")
        warn = "  <b style='color:#c60'>Tumor not checked yet.</b>" if tumor and not tumor_ok else ""
        self.review_label.setText(f"{n} of {len(structs)} structures checked.{warn}")
        self.review_label.setTextFormat(Qt.RichText)

    def _mask(self, key):
        if key not in self.masks:
            n = int(np.prod(self.size_zyx))
            self.masks[key] = np.unpackbits(self._packed[key])[:n].reshape(self.size_zyx).astype(bool)
        return self.masks[key]

    def _visible(self):
        if self.hide_all.isChecked():
            return []
        out = []
        for row, s in enumerate(self.bundle["structures"]):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                out.append((s["key"], hex_rgb(s["color"])))
        return out

    def _go_to(self, row):
        key = self.bundle["structures"][row]["key"]
        idx = np.argwhere(self._mask(key)[::2, ::2, ::2]) * 2
        if len(idx):
            self.cursor = [int(v) for v in np.median(idx, 0)]
            self.table.selectRow(row)
            self._update_views()

    # ------------------------------------------------------------ series and views

    def _series_changed(self, *_):
        if self.bundle is None:
            return
        key = self.series_combo.currentData()
        meta = next(s for s in self.bundle["series"] if s["key"] == key)
        if key not in self.vols:
            self.vols[key] = np.load(self.folder / meta["file"], mmap_mode="r")
        ct = meta["modality"] == "CT"
        self.window_combo.setVisible(ct)
        lo_range, hi_range = (-1024, 3071) if ct else (0, 3000)
        for s in (self.low_slider, self.high_slider):
            s.blockSignals(True)
            s.setRange(lo_range, hi_range)
        self.low_slider.setValue(meta["window"][0])
        self.high_slider.setValue(meta["window"][1])
        for s in (self.low_slider, self.high_slider):
            s.blockSignals(False)
        if self.cursor is None:
            self.cursor = [n // 2 for n in self.size_zyx]
        self._update_views()

    def _window_preset(self, *_):
        lo, hi = CT_WINDOWS[self.window_combo.currentData()]
        self.low_slider.setValue(lo)
        self.high_slider.setValue(hi)

    def _move(self, axis, steps):
        if self.cursor is None:
            return
        self.cursor[axis] = int(np.clip(self.cursor[axis] + steps, 0, self.size_zyx[axis] - 1))
        self._update_views()

    def _clicked(self, plane, c, r):
        if self.cursor is None:
            return
        z, y, x = self.cursor
        depth = self.size_zyx[0]
        if plane == "axial":
            x, y = c, r
        elif plane == "coronal":
            x, z = c, depth - 1 - r
        else:
            y, z = c, depth - 1 - r
        self.cursor = [int(np.clip(v, 0, n - 1)) for v, n in zip((z, y, x), self.size_zyx)]
        self._update_views()

    def _ruler(self, plane, view, line):
        c0, r0, c1, r1 = line
        mm = float(np.hypot(c1 - c0, r1 - r0)) * self.spacing
        view.line_text = f"{mm:.1f} mm"
        for other in (self.axial, self.coronal, self.sagittal):
            if other is not view:
                other.line = None
                other._redraw()
        view._redraw()
        self.ruler_text = f"Ruler ({plane}): {mm:.1f} mm"
        self._show_measurements()

    def _update_views(self, *_):
        if self.bundle is None or self.cursor is None:
            return
        vol = self.vols.get(self.series_combo.currentData())
        if vol is None:
            return
        lo, hi = self.low_slider.value(), max(self.high_slider.value(), self.low_slider.value() + 1)
        fill = self.fill_slider.value() / 100.0
        edges = self.edge_check.isChecked()
        z, y, x = self.cursor
        visible = [(self._mask(k), c) for k, c in self._visible()]
        gray = lambda a: np.clip((np.asarray(a, np.float32) - lo) / (hi - lo), 0, 1)  # noqa: E731
        # radiological: the patient's right on the screen's left (LPS x grows to the patient's left)
        self.axial.show_rgb(compose(gray(vol[z]), [(m[z], c) for m, c in visible], fill, edges), (x, y), ("R", "L"))
        self.coronal.show_rgb(compose(gray(vol[::-1, y]), [(m[::-1, y], c) for m, c in visible], fill, edges),
                              (x, self.size_zyx[0] - 1 - z), ("R", "L"))
        self.sagittal.show_rgb(compose(gray(vol[::-1, :, x]), [(m[::-1, :, x], c) for m, c in visible], fill, edges),
                               (y, self.size_zyx[0] - 1 - z), ("A", "P"))
        origin = np.array(self.bundle["grid"]["origin"])
        lps = origin + np.array([x, y, z]) * self.spacing
        here = [s["name"] for s in self.bundle["structures"] if self._mask(s["key"])[z, y, x]]
        self.position_label.setText(f"Crosshair at LPS {lps[0]:.1f}, {lps[1]:.1f}, {lps[2]:.1f} mm"
                                    + (f"  —  inside: {', '.join(here)}" if here else ""))

    def _show_measurements(self):
        m = (self.bundle or {}).get("measurements", {}).get("tumor")
        text = ""
        if m:
            e = m["extent_mm"]
            text = (f"<b>Tumor</b>: {m['volume_ml']:.2f} mL; largest diameter {m['max_diameter_mm']:.1f} mm "
                    f"(axial plane {m['max_axial_diameter_mm']:.1f} mm); extent {e['left_right']:.0f} L-R × "
                    f"{e['ant_post']:.0f} A-P × {e['sup_inf']:.0f} S-I mm.<br>Check it against your own "
                    "measurement: right-drag in a view.")
        ruler = getattr(self, "ruler_text", "")
        self.measure_label.setText(text + (f"<br><b>{ruler}</b>" if ruler else ""))

    # ------------------------------------------------------------ jobs in the viewer repo

    def _run(self, job, args):
        cmd = f"source env/activate.local.sh >/dev/null 2>&1; exec {' '.join(shlex.quote(a) for a in args)}"
        self._job, self._out, self._result, self._error = job, "", None, None
        self._process.setWorkingDirectory(str(VIEWER_REPO))
        self._process.start("bash", ["-c", cmd])
        self._set_enabled()

    def _read(self):
        self._out += bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._out = self._out.split("\n")
        for line in lines:
            if line.startswith("@progress "):
                self.status.setText(line.split(" ", 2)[2] + "...")
            elif line.startswith("@result "):
                self._result = json.loads(line[len("@result "):])
            elif line.startswith("@error "):
                self._error = line[len("@error "):]

    def _finished(self, code, _status):
        job, self._job = self._job, None
        if job == "bundle":
            if code == 0 and self._result:
                self._load(self._result["bundle"], keep_view=getattr(self, "_keep_view", False))
                self._keep_view = False
            else:
                self.status.setText(f"Could not prepare {self.case}: {self._error or f'exit code {code}'}")
        elif job == "publish":
            if code == 0:
                self.status.setText(f"Published {self.case}: on the viewer's case page ({VIEWER_URL}).")
                self.bundle["published"] = True
                self.published.emit(self.case)
                self.refresh_cases()
            else:
                self.status.setText(f"Publishing failed (exit code {code}): {self._out[-300:]}")
        self._set_enabled()

    def _publish(self):
        checks = self.review.get("structures", {})
        if any(s["key"] == "tumor" for s in self.bundle["structures"]) and not checks.get("tumor", {}).get("checked"):
            answer = QtWidgets.QMessageBox.question(
                self, "Tumor not checked", "The tumor has not been marked as checked. Publish anyway?")
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.status.setText(f"Building the 3D viewer for {self.case}...")
        self._run("publish", ["python", "-u", "scripts/make_viewer.py", str(CASES / self.case)])

    # ------------------------------------------------------------ add to simulator (tbone venv)

    def _tbone_python(self):
        import add_volume_tab
        cfg = getattr(getattr(self.ui, "gui_configuration", None), "yaml_data", {}) or {}
        tbone = pathlib.Path(cfg.get("tbone_seg_dir") or add_volume_tab.DEFAULT_TBONE_DIR).expanduser()
        return tbone / ".venv" / "bin" / "python"

    def _add_to_simulator(self):
        name = self.sim_name.text().strip()
        if not name:
            self.status.setText("Give the anatomy a name first.")
            return
        checks = self.review.get("structures", {})
        if any(s["key"] == "tumor" for s in self.bundle["structures"]) and not checks.get("tumor", {}).get("checked"):
            if QtWidgets.QMessageBox.question(self, "Tumor not checked", "The tumor has not been marked as checked. "
                                              "Add to the simulator anyway?") != QtWidgets.QMessageBox.Yes:
                return
        self._sim_out, self._sim_result, self._sim_error = "", None, None
        self.status.setText(f"Making the simulator anatomy '{name}'...")
        self._sim.setWorkingDirectory(str(CASE_TO_VOLUME.parents[2]))
        self._sim.start(str(self._tbone_python()), ["-I", str(CASE_TO_VOLUME), str(CASES / self.case), "--name", name,
                                                    "--factor", str(self.sim_factor.currentData())])
        self._set_enabled()

    def _sim_read(self):
        self._sim_out += bytes(self._sim.readAllStandardOutput()).decode(errors="replace")
        *lines, self._sim_out = self._sim_out.split("\n")
        for line in lines:
            if line.startswith("@progress "):
                self.status.setText("Simulator anatomy: " + line.split(" ", 2)[2] + "...")
            elif line.startswith("@result "):
                self._sim_result = json.loads(line[len("@result "):])
            elif line.startswith("@error "):
                self._sim_error = line[len("@error "):]

    def _sim_finished(self, code, _status):
        r = self._sim_result
        if not r or code != 0:
            self.status.setText(f"Adding to the simulator failed: {self._sim_error or f'exit code {code}'}")
            self._set_enabled()
            return
        import add_volume_tab
        name = r["name"]
        tumor = f", tumor {r['tumor_in_volume_ml']:.2f} mL" if "tumor_in_volume_ml" in r else ""
        description = (f"{name}: {r['laterality']} ear, CT by tbone nnU-Net{tumor} ({self.case}, "
                       f"{r['voxel_mm']:.3f} mm), {datetime.date.today().isoformat()}.")
        key = add_volume_tab.register_volume(add_volume_tab.HERE / "gui_setup.yaml", name, pathlib.Path(r["adf"]),
                                             pathlib.Path(r["icon"]), description)
        add = getattr(self.ui, "add_volume", None)
        if add is not None:
            add(name, r["adf"], r["icon"], description)
        text = f"Added '{name}' to the anatomy list ({key}){tumor}."
        if r.get("tumor_outside_box_ml"):
            text += f" {r['tumor_outside_box_ml']:.2f} mL of tumor lies outside the CT box and is not in it."
        self.status.setText(text)
        start = getattr(self.ui, "start_simulation_on_selected_volume", None)
        if self.sim_start.isChecked() and start is not None:
            message = start()
            if message:
                self.status.setText(text + " " + message)
        self._set_enabled()

    # ------------------------------------------------------------ editing
    # The working mask lives on the review grid (the views' grid), so an edit lines up whatever series is
    # shown. Smart click = nnInteractive on a region around the structure (scripts/edit_worker.py in the
    # viewer repo env); brush / eraser paint a disc on the shown slice. Save writes corrections/<key>.nii.gz,
    # which the review data, the 3D viewer and "Add to simulator" use in place of the model's structure.

    def _build_editor(self):
        box = QtWidgets.QGroupBox("Edit")
        grid = QtWidgets.QGridLayout(box)
        self.edit_button = QtWidgets.QPushButton("Edit selected structure")
        self.edit_button.clicked.connect(self._edit_selected)
        self.new_button = QtWidgets.QPushButton("New structure...")
        self.new_button.setToolTip("Draw a structure the models do not give (named and coloured by you).")
        self.new_button.clicked.connect(self._edit_new)
        grid.addWidget(self.edit_button, 0, 0, 1, 2)
        grid.addWidget(self.new_button, 0, 2, 1, 2)
        self.tool_group = QtWidgets.QButtonGroup(self)
        self.tools = {}
        for col, (key, text, tip) in enumerate((
                ("smart", "Smart click", "nnInteractive: click inside to add, Shift+click to remove"),
                ("brush", "Brush", "Drag on a view: paint on the shown slice"),
                ("eraser", "Eraser", "Drag on a view: erase on the shown slice"))):
            b = QtWidgets.QRadioButton(text)
            b.setToolTip(tip)
            self.tool_group.addButton(b, col)
            self.tools[key] = b
            grid.addWidget(b, 1, col)
        self.tools["smart"].setChecked(True)
        self.brush_size = QtWidgets.QDoubleSpinBox()
        self.brush_size.setRange(0.3, 8.0)
        self.brush_size.setSingleStep(0.5)
        self.brush_size.setValue(1.5)
        self.brush_size.setSuffix(" mm")
        self.brush_size.setToolTip("Brush / eraser radius")
        grid.addWidget(self.brush_size, 1, 3)
        self.undo_button = QtWidgets.QPushButton("Undo")
        self.undo_button.clicked.connect(self._edit_undo)
        self.reset_button = QtWidgets.QPushButton("Reset")
        self.reset_button.setToolTip("Back to the structure as it was when editing began.")
        self.reset_button.clicked.connect(self._edit_reset)
        self.save_button = QtWidgets.QPushButton("Save")
        self.save_button.setStyleSheet("font-weight: bold;")
        self.save_button.clicked.connect(self._edit_save)
        self.cancel_edit = QtWidgets.QPushButton("Cancel")
        self.cancel_edit.clicked.connect(self._edit_cancel)
        for col, w in enumerate((self.undo_button, self.reset_button, self.save_button, self.cancel_edit)):
            grid.addWidget(w, 2, col)
        self.edit_status = QtWidgets.QLabel("Select a structure and press Edit, or draw a new one.")
        self.edit_status.setWordWrap(True)
        grid.addWidget(self.edit_status, 3, 0, 1, 4)
        self._edit_enabled()
        return box

    def _edit_enabled(self):
        on = self.edit is not None
        have = getattr(self, "bundle", None) is not None
        self.edit_button.setEnabled(have and not on)
        self.new_button.setEnabled(have and not on)
        for w in list(self.tools.values()) + [self.brush_size, self.cancel_edit]:
            w.setEnabled(on)
        self.undo_button.setEnabled(on and bool(self.edit and self.edit["history"]))
        self.reset_button.setEnabled(on)
        self.save_button.setEnabled(on and bool(self.edit and self.edit["changed"]))
        for view in (self.axial, self.coronal, self.sagittal):
            view.edit_mode = on
            view.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        for name in ("case_combo", "rebuild_button", "publish_button", "sim_button"):   # no leaving mid-edit
            w = getattr(self, name, None)
            if w is not None:
                w.setEnabled(w.isEnabled() and not on)

    def _edit_begin(self, key, name, color, mask, new=False):
        self.edit = {"key": key, "name": name, "color": color, "new": new, "mask": mask,
                     "original": mask.copy(), "history": [], "clicks": [], "strokes": 0, "changed": False,
                     "roi": None, "nni_ready": False, "series": None}
        self.masks[key] = mask                        # the overlay shows the working mask
        row = next(i for i, s in enumerate(self.bundle["structures"]) if s["key"] == key)
        self.table.item(row, 0).setCheckState(Qt.Checked)
        self.table.selectRow(row)
        self.edit_status.setText(f"Editing <b>{name}</b>. Smart click: click inside to add, Shift+click to remove. "
                                 "Brush / Eraser: drag on a view (the shown slice).")
        self.edit_status.setTextFormat(Qt.RichText)
        self._edit_enabled()
        self._update_views()

    def _edit_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.edit_status.setText("Select a structure in the list first.")
            return
        s = self.bundle["structures"][rows[0].row()]
        if not s.get("editable", True):
            self.edit_status.setText(f"{s['name']} is a pipeline stage, not editable.")
            return
        self._edit_begin(s["key"], s["name"], s["color"], self._mask(s["key"]).copy())

    def _edit_new(self):
        import re
        name, ok = QtWidgets.QInputDialog.getText(self, "New structure", "Name (e.g. aberrant vessel):")
        if not ok or not name.strip():
            return
        color = QtWidgets.QColorDialog.getColor(QColor("#ffcc33"), self, "Colour")
        if not color.isValid():
            return
        key = "drawn_" + (re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "structure")
        if any(s["key"] == key for s in self.bundle["structures"]):
            self.edit_status.setText(f"There is already a structure called {name}: edit that one.")
            return
        self.bundle["structures"].append({"key": key, "name": name.strip(), "color": color.name(), "visible": True,
                                          "source": "drawn (not saved)", "editable": True, "volume_ml": 0.0})
        self._fill_table()
        self._edit_begin(key, name.strip(), color.name(), np.zeros(self.size_zyx, bool), new=True)

    def _plane_zyx(self, plane, c, r):
        z, y, x = self.cursor
        depth = self.size_zyx[0]
        if plane == "axial":
            x, y = c, r
        elif plane == "coronal":
            x, z = c, depth - 1 - r
        else:
            y, z = c, depth - 1 - r
        return [int(np.clip(round(v), 0, n - 1)) for v, n in zip((z, y, x), self.size_zyx)]

    def _push_history(self):
        e = self.edit
        e["history"].append(np.packbits(e["mask"].ravel()))
        del e["history"][:-30]

    def _edit_event(self, plane, c, r, shift, press):
        e = self.edit
        if e is None or self.cursor is None:
            return
        zyx = self._plane_zyx(plane, c, r)
        if self.tools["smart"].isChecked():
            if press:
                self.cursor = zyx
                self._smart_click(zyx, positive=not shift)
            return
        if press:
            self._push_history()
            e["strokes"] += 1
        self._paint(plane, zyx, erase=self.tools["eraser"].isChecked())

    def _paint(self, plane, zyx, erase):
        e = self.edit
        rad = max(0.5, self.brush_size.value() / self.spacing)
        n = int(np.ceil(rad))
        a, b = np.mgrid[-n:n + 1, -n:n + 1]
        disc = a * a + b * b <= rad * rad
        z, y, x = zyx
        axes = {"axial": (1, 2), "coronal": (0, 2), "sagittal": (0, 1)}[plane]
        idx = [z, y, x]
        sl = [slice(None)] * 3
        lo = [idx[ax] - n for ax in axes]
        for k, ax in enumerate(axes):
            sl[ax] = slice(max(0, lo[k]), min(self.size_zyx[ax], idx[ax] + n + 1))
        fixed = ({0, 1, 2} - set(axes)).pop()
        sl[fixed] = idx[fixed]
        d = disc[sl[axes[0]].start - lo[0]:sl[axes[0]].stop - lo[0], sl[axes[1]].start - lo[1]:sl[axes[1]].stop - lo[1]]
        region = e["mask"][tuple(sl)]
        if erase:
            region[d] = False
        else:
            region[d] = True
        e["changed"] = True
        e["nni_ready"] = False                   # nnInteractive restarts from the painted mask
        self._update_views()
        self._edit_enabled()

    def _roi_for(self, zyx):
        """Region for nnInteractive: the structure (and the click) + 12 mm, at most ~70 mm a side."""
        m = self.edit["mask"]
        margin = int(round(12.0 / self.spacing))
        cap = int(round(70.0 / self.spacing))
        if m.any():
            idx = np.argwhere(m[::2, ::2, ::2]) * 2
            lo, hi = np.minimum(idx.min(0), zyx), np.maximum(idx.max(0) + 2, np.array(zyx) + 1)
        else:
            lo, hi = np.array(zyx), np.array(zyx) + 1
        lo, hi = np.maximum(lo - margin, 0), np.minimum(hi + margin, self.size_zyx)
        for k in range(3):                       # too big: centre on the click
            if hi[k] - lo[k] > cap:
                lo[k] = max(0, zyx[k] - cap // 2)
                hi[k] = min(self.size_zyx[k], lo[k] + cap)
        return lo.astype(int).tolist(), hi.astype(int).tolist()

    def _smart_click(self, zyx, positive):
        import tempfile
        e = self.edit
        series = self.series_combo.currentData()
        roi = e["roi"]
        inside = roi is not None and all(roi[0][k] <= zyx[k] < roi[1][k] for k in range(3))
        if not self._ew_start():
            return
        if not (e["nni_ready"] and inside and e["series"] == series):
            lo, hi = self._roi_for(zyx)
            f = pathlib.Path(tempfile.gettempdir()) / f"review_edit_{os.getpid()}.npy"
            np.save(f, e["mask"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
            e.update(roi=(lo, hi), series=series, nni_ready=True)
            self._ew_send({"cmd": "begin", "bundle": str(self.folder), "series": series, "lo": lo, "hi": hi,
                           "mask": str(f)}, None)
            self.edit_status.setText("Smart click: preparing this region (the first time loads nnInteractive, ~10 s)...")
        self._push_history()
        e["clicks"].append({"positive": bool(positive), "zyx": [int(v) for v in zyx], "series": series})
        self._ew_send({"cmd": "click", "zyx": [int(v) for v in zyx], "positive": bool(positive)}, self._smart_done)

    def _smart_done(self, r):
        e = self.edit
        if e is None:
            return
        lo, hi = r["lo"], r["hi"]
        roi = np.load(r["mask"]).astype(bool)
        e["mask"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = roi
        e["changed"] = True
        n = len(e["clicks"])
        self.edit_status.setText(f"Editing <b>{e['name']}</b>: {n} click{'s' if n != 1 else ''}, "
                                 f"{self._ml(e['mask']):.2f} mL.")
        self._update_views()
        self._edit_enabled()

    def _ml(self, m):
        return float(m.sum()) * self.spacing ** 3 / 1000

    def _edit_undo(self):
        e = self.edit
        if e and e["history"]:
            n = int(np.prod(self.size_zyx))
            e["mask"][...] = np.unpackbits(e["history"].pop())[:n].reshape(self.size_zyx).astype(bool)
            if e["clicks"]:
                e["clicks"].pop()
            e["nni_ready"] = False
            e["changed"] = bool(e["history"]) or e["new"]
            self._update_views()
            self._edit_enabled()

    def _edit_reset(self):
        e = self.edit
        if e:
            e["mask"][...] = e["original"]
            e["history"].clear()
            e["clicks"].clear()
            e["strokes"], e["changed"], e["nni_ready"] = 0, False, False
            self._update_views()
            self._edit_enabled()

    def _edit_cancel(self):
        e = self.edit
        if e is None:
            return
        if e["changed"] and QtWidgets.QMessageBox.question(self, "Discard the edit?", f"Discard the changes to "
                                                           f"{e['name']}?") != QtWidgets.QMessageBox.Yes:
            return
        self.masks[e["key"]] = e["original"]
        if e["new"]:
            self.bundle["structures"] = [s for s in self.bundle["structures"] if s["key"] != e["key"]]
            self._fill_table()
        self.edit = None
        self.edit_status.setText("Edit discarded.")
        self._edit_enabled()
        self._update_views()
        self._set_enabled()

    def _edit_save(self):
        import tempfile
        e = self.edit
        if e is None or not self._ew_start():
            return
        f = pathlib.Path(tempfile.gettempdir()) / f"review_save_{os.getpid()}.npy"
        np.save(f, e["mask"])
        meta = {"series": self.series_combo.currentData(), "clicks": e["clicks"], "brush_strokes": e["strokes"],
                "by": getpass.getuser(), "name": e["name"], "color": e["color"],
                "volume_before_ml": round(self._ml(e["original"]), 4), "volume_after_ml": round(self._ml(e["mask"]), 4)}
        self.edit_status.setText("Saving...")
        self._ew_send({"cmd": "save", "bundle": str(self.folder), "key": e["key"], "mask": str(f), "meta": meta},
                      self._saved)

    def _saved(self, r):
        e = self.edit
        self.edit = None
        self._edit_enabled()
        self.edit_status.setText(f"Saved {e['name']} ({r['volume_ml']:.2f} mL) as a correction: the 3D viewer and the "
                                 "simulator use it. Refreshing the review data...")
        self._keep_view = True
        self.open_case(self.case, rebuild=True)

    # worker plumbing
    def _ew_start(self):
        if self._ew.state() != QProcess.NotRunning:
            return True
        script = VIEWER_REPO / "scripts" / "edit_worker.py"
        if not script.is_file():
            self.edit_status.setText(f"Editing worker not found: {script}")
            return False
        self._ew.setWorkingDirectory(str(VIEWER_REPO))
        self._ew.start("bash", ["-c", "source env/activate.local.sh >/dev/null 2>&1; exec python -u scripts/edit_worker.py"])
        self._ew_buf, self._ew_queue = "", []
        return True

    def _ew_send(self, command, callback):
        self._ew_queue.append(callback)
        self._ew.write((json.dumps(command) + "\n").encode())

    def _ew_read(self):
        self._ew_buf += bytes(self._ew.readAllStandardOutput()).decode(errors="replace")
        *lines, self._ew_buf = self._ew_buf.split("\n")
        for line in lines:
            if not line.startswith("@"):
                continue
            kind, _, payload = line.partition(" ")
            callback = self._ew_queue.pop(0) if self._ew_queue else None
            data = json.loads(payload) if payload else {}
            if kind == "@error":
                self.edit_status.setText(f"Edit failed: {data.get('error')}")
                if self.edit is not None:
                    self.edit["nni_ready"] = False
            elif callback is not None:
                callback(data)

    def shutdown(self):
        if self._ew.state() != QProcess.NotRunning:
            self._ew.write(b'{"cmd": "quit"}\n')
            self._ew.waitForFinished(2000)
            self._ew.kill()
