"""Launcher tab "Add a volume": scans in, segmented case out; checked and sent on in "Review & edit".

1. Scans and registration. One DICOM folder (any nesting; "Add another folder..." for a second
   export): every series is found and sorted. CT, T2 and contrast T1 are each optional and preset to
   the best candidates (thin bone CT; CISS / FIESTA / SPACE; post-contrast T1). With a CT and an MRI,
   the MRI is registered to the CT here (register_mri_tab.RegisterMriPanel, embedded) and checked.
2. CT segmentation (with a CT): the tbone nnU-Net (Ding) on a 50 mm box around the ear
   (scripts/segmentation/tbone_worker.py run --no-volume, in that repo's venv).
3. MRI segmentation (with an MRI): which series the tumor comes from (contrast T1, T2, both, none)
   and, without a CT, the anatomy (labyrinth, sigmoid sinus / jugular bulb, brainstem / cerebellum, bone);
   with a CT only the jugular bulb comes from the MRI (the CT model gives the rest).
4. Build the case: the skull base viewer repo (~/vs-skullbase-pipeline) runs the MRI models and puts
   everything in one case (scripts/import_mri.py or publish_fivrs.py, --draft), which opens in Review &
   edit. There it is checked and edited, then added to the simulator and / or published to the viewer.

Only the CT box is ever segmented: a whole head at 0.1 mm would not fit in GPU memory. Folds: one is the
default; each extra fold is another model in the ensemble (more time and host memory).
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import shlex

import numpy as np
from PyQt5 import QtWidgets
from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap

import register_mri_tab
import skullbase_publish  # noqa: F401  (Prepare / MRI boxes of the previous layout; VIEWER_REPO)

HERE = pathlib.Path(__file__).resolve().parent
VIEWER_REPO = skullbase_publish.VIEWER_REPO
REPO = HERE.parent.parent
WORKER = REPO / "scripts" / "segmentation" / "tbone_worker.py"
DEFAULT_TBONE_DIR = REPO.parent / "tbone-seg-nnunetv2"
WORK_ROOT = REPO / "resources" / "intermediate_volumes" / "segmentation"  # git-ignored
MODEL_SPACING_MM = 0.098
CROP_LOG = REPO / "scripts" / "segmentation" / "crop_log.jsonl"  # no patient data: for an auto-crop later
WINDOW = (-400.0, 2000.0)  # HU shown black .. white (bone window)


# ---------------------------------------------------------------- gui_setup.yaml


def register_volume(yaml_path: pathlib.Path, name: str, adf: pathlib.Path, icon: pathlib.Path,
                    description: str) -> str:
    """Add a volumeN entry and list it under volumes:, editing only those lines so the rest of
    the file keeps its order and comments. Returns the key. Re-adding the same ADF reuses its key."""
    text = yaml_path.read_text()
    lines = text.splitlines()
    base = yaml_path.parent

    def rel(path):
        """Paths as the other entries write them: ./assets/x.png, ../../ADF/x.yaml."""
        path = pathlib.Path(path).resolve()
        if path.is_relative_to(base.resolve()):
            return "./" + path.relative_to(base.resolve()).as_posix()
        if path.is_relative_to(REPO):
            return "../../" + path.relative_to(REPO).as_posix()
        return str(path)

    adf_rel, icon_rel = rel(adf), rel(icon)
    keys = [int(m.group(1)) for m in re.finditer(r"^volume(\d+):", text, re.M)]
    existing = re.search(rf"^(volume\d+):\n  adf_path: {re.escape(adf_rel)}\n", text, re.M)
    key = existing.group(1) if existing else f"volume{max(keys, default=0) + 1}"
    quoted = description.replace("'", "''")
    block = [f"{key}:", f"  adf_path: {adf_rel}", f"  icon_path: {icon_rel}", f"  name: {json.dumps(name)}",
             f"  description: '{quoted}'"]
    if existing:  # replace the old block
        start = lines.index(f"{key}:")
        end = start + 1
        while end < len(lines) and lines[end].startswith("  "):
            end += 1
        lines[start:end] = block
    else:
        list_start = lines.index("volumes:")
        insert_at = list_start + 1
        while insert_at < len(lines) and lines[insert_at].startswith("- "):
            insert_at += 1
        lines[insert_at:insert_at] = [f"- {key}"]
        lines[list_start:list_start] = block  # entry just above the list
    yaml_path.write_text("\n".join(lines) + "\n")
    return key


def rename_volume(yaml_path: pathlib.Path, adf: pathlib.Path, name: str) -> str | None:
    """Change the name: line of the volumeN entry whose adf_path is adf. Only that line changes.
    Returns the key, or None if no entry uses that ADF."""
    yaml_path = pathlib.Path(yaml_path).resolve()
    lines = yaml_path.read_text().splitlines()
    target = pathlib.Path(adf).resolve()
    key = None
    for index, line in enumerate(lines):
        match = re.match(r"^(volume\d+):\s*$", line)
        if match:
            key, block_start = match.group(1), index
            continue
        if not line.startswith("  "):
            key = None  # left the volumeN block
            continue
        if key is not None and line.startswith("  adf_path:"):
            path = pathlib.Path(line.split(":", 1)[1].strip()).expanduser()
            if not path.is_absolute():
                path = yaml_path.parent / path
            if path.resolve() != target:
                continue
            end = block_start + 1
            while end < len(lines) and lines[end].startswith("  "):
                end += 1
            for row in range(block_start + 1, end):
                if lines[row].startswith("  name:"):
                    lines[row] = f"  name: {json.dumps(name)}"
                    break
            else:
                lines.insert(block_start + 1, f"  name: {json.dumps(name)}")
            yaml_path.write_text("\n".join(lines) + "\n")
            return key
    return None


# ---------------------------------------------------------------- slice views


class SliceView(QtWidgets.QLabel):
    """One plane of the preview with the crop box. Clicking moves the box center in this plane."""

    clicked = pyqtSignal(float, float)  # column, row in preview voxels of this plane
    scrolled = pyqtSignal(int)  # wheel steps: move the box through this plane

    def __init__(self, title):
        super().__init__()
        self.title = title
        self.setMinimumSize(260, 260)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: black;")
        self.image = None
        self.box = None  # (col, row, half_cols, half_rows)
        self.marks = ("", "")  # left / right edge letters
        self._scale = 1.0
        self._offset = (0, 0)

    def show_plane(self, plane: np.ndarray, box, marks=("", "")):
        low, high = WINDOW
        gray = (np.clip((plane.astype(np.float32) - low) / (high - low), 0, 1) * 255).astype(np.uint8)
        gray = np.ascontiguousarray(gray)
        self.image = QImage(gray.data, gray.shape[1], gray.shape[0], gray.shape[1], QImage.Format_Grayscale8).copy()
        self.box, self.marks = box, marks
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
        if self.box:
            col, row, half_c, half_r = (v * self._scale for v in self.box)
            painter.setPen(QPen(QColor(255, 200, 0), 2))
            painter.drawRect(int(col - half_c), int(row - half_r), int(2 * half_c), int(2 * half_r))
            painter.setPen(QPen(QColor(255, 200, 0, 140), 1, Qt.DashLine))
            painter.drawLine(int(col), 0, int(col), pix.height())
            painter.drawLine(0, int(row), pix.width(), int(row))
        painter.setPen(QColor(120, 200, 255))
        painter.drawText(6, 18, self.title)
        if self.marks[0]:
            painter.drawText(6, pix.height() // 2, self.marks[0])
        if self.marks[1]:
            painter.drawText(pix.width() - 14, pix.height() // 2, self.marks[1])
        painter.end()
        self.setPixmap(pix)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() // 120
        if steps:
            self.scrolled.emit(int(steps))

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:  # drag the box
            self.mousePressEvent(event)

    def mousePressEvent(self, event):
        if self.image is None:
            return
        col = (event.x() - self._offset[0]) / self._scale
        row = (event.y() - self._offset[1]) / self._scale
        if 0 <= col < self.image.width() and 0 <= row < self.image.height():
            self.clicked.emit(col, row)


# ---------------------------------------------------------------- the tab


class AddVolumePanel(QtWidgets.QWidget):
    def __init__(self, ui, tbone_dir=None, slicer_path=None, save=None, tumor_python=None):
        """ui: the launcher (study_gui.Ui); a built case is shown with ui.open_review(case)."""
        super().__init__()
        self.ui = ui
        self.tbone_dir = pathlib.Path(tbone_dir or DEFAULT_TBONE_DIR).expanduser()
        self.python = self.tbone_dir / ".venv" / "bin" / "python"
        self.series = []      # CT series (CT list order)
        self.mr_series = []   # MR series found
        self.meta = None      # the loaded CT (tbone_worker load)
        self.preview = None
        self.center = None    # crop box centre, LPS mm
        self.work = None      # the CT's work folder
        self.ct_done = None   # CT segmentation result
        self._job = None
        self._stdout = ""
        self._result = self._error = None
        self._process = QProcess(self)
        self._process.setProcessChannelMode(QProcess.MergedChannels)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.finished.connect(self._finished)
        self._case_out = ""
        self._case_result = self._case_error = None
        self._case_process = QProcess(self)
        self._case_process.setProcessChannelMode(QProcess.MergedChannels)
        self._case_process.readyReadStandardOutput.connect(self._case_read)
        self._case_process.finished.connect(self._case_finished)
        self.reg = register_mri_tab.RegisterMriPanel(ui, tbone_dir, slicer_path=slicer_path, save=save,
                                                     tumor_python=tumor_python, embedded=True)
        self.reg.tumor.setVisible(False)       # tumor: the models in step 3, edits in Review & edit
        self.mri_panel = self.reg              # (older name, used by study_gui)
        self._build()
        self._check_install()

    # ------------------------------------------------------------ layout

    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)

        scans = QtWidgets.QGroupBox("1. Scans and registration")
        grid = QtWidgets.QGridLayout(scans)
        self.folder_button = QtWidgets.QPushButton("Choose DICOM folder...")
        self.folder_button.setToolTip("One patient's export, nested any way: every series in it is found and sorted.")
        self.folder_button.clicked.connect(self._choose_folder)
        self.more_button = QtWidgets.QPushButton("Add another folder...")
        self.more_button.setToolTip("When the CT and the MRI came as separate exports.")
        self.more_button.clicked.connect(self._choose_more)
        self.folder_label = QtWidgets.QLabel("No folder chosen")
        self.folder_label.setWordWrap(True)
        grid.addWidget(self.folder_button, 0, 0)
        grid.addWidget(self.more_button, 0, 1)
        grid.addWidget(self.folder_label, 0, 2)
        self.ct_combo, self.t2_combo, self.t1c_combo = QtWidgets.QComboBox(), QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for row, (label, combo, tip) in enumerate((
                ("CT", self.ct_combo, "Temporal bone CT (thin bone reconstruction first). Optional."),
                ("MRI: T2", self.t2_combo, "Heavily T2-weighted 3D series (CISS / FIESTA / SPACE): inner ear, nerves, "
                                           "the reference grid of the MRI. Optional."),
                ("MRI: contrast T1", self.t1c_combo, "Post-contrast T1: tumor, veins. Optional.")), start=1):
            grid.addWidget(QtWidgets.QLabel(label), row, 0)
            combo.setToolTip(tip)
            combo.setMinimumWidth(420)
            grid.addWidget(combo, row, 1, 1, 2)
        self.ct_combo.activated.connect(self._ct_changed)
        self.t2_combo.activated.connect(self._mri_changed)
        self.t1c_combo.activated.connect(self._mri_changed)
        self.scan_note = QtWidgets.QLabel("")
        self.scan_note.setWordWrap(True)
        grid.addWidget(self.scan_note, 4, 0, 1, 3)
        self.reg_box = QtWidgets.QGroupBox("Registration: MRI to CT (the contrast T1 follows the T2 within the MRI)")
        reg_layout = QtWidgets.QVBoxLayout(self.reg_box)
        reg_layout.addWidget(self.reg)
        self.reg_box.setVisible(False)
        grid.addWidget(self.reg_box, 5, 0, 1, 3)
        grid.setColumnStretch(2, 1)
        layout.addWidget(scans)
        self.reg.registered.connect(lambda _work: self._set_enabled())

        self.ct_group = QtWidgets.QGroupBox("2. CT segmentation: temporal bone model (Ding tbone nnU-Net)")
        ct_layout = QtWidgets.QVBoxLayout(self.ct_group)
        row = QtWidgets.QHBoxLayout()
        self.laterality_label = QtWidgets.QLabel("Ear: load a CT")
        self.laterality_label.setStyleSheet("font-weight: bold;")
        row.addWidget(self.laterality_label)
        self.side_group = QtWidgets.QButtonGroup(self)
        self.radio_left = QtWidgets.QRadioButton("Left")
        self.radio_right = QtWidgets.QRadioButton("Right")
        for index, radio in enumerate((self.radio_left, self.radio_right)):
            self.side_group.addButton(radio, index)
            row.addWidget(radio)
        self.side_group.buttonClicked.connect(self._side_changed)
        self.change_side = QtWidgets.QPushButton("Change")
        self.change_side.setToolTip("Only if the series name or scan position got the side wrong.")
        self.change_side.clicked.connect(lambda: self._show_side_choice(True))
        row.addWidget(self.change_side)
        row.addStretch(1)
        row.addWidget(QtWidgets.QLabel("Box"))
        self.size_spin = QtWidgets.QSpinBox()
        self.size_spin.setRange(30, 60)
        self.size_spin.setValue(50)
        self.size_spin.setSuffix(" mm")
        self.size_spin.setToolTip("The model was trained on 48-53 mm cubes around one temporal bone.")
        self.size_spin.valueChanged.connect(self._update_views)
        row.addWidget(self.size_spin)
        self.reset_box = QtWidgets.QPushButton("Reset box")
        self.reset_box.clicked.connect(self._reset_box)
        row.addWidget(self.reset_box)
        ct_layout.addLayout(row)
        info = QtWidgets.QHBoxLayout()
        self.position_label = QtWidgets.QLabel("")
        self.box_label = QtWidgets.QLabel("")
        info.addWidget(self.position_label, 1)
        info.addWidget(self.box_label)
        ct_layout.addLayout(info)
        views = QtWidgets.QHBoxLayout()
        self.axial, self.coronal, self.sagittal = SliceView("Axial"), SliceView("Coronal"), SliceView("Sagittal")
        for plane, view in (("axial", self.axial), ("coronal", self.coronal), ("sagittal", self.sagittal)):
            views.addWidget(view)
            view.clicked.connect(lambda c, r, p=plane: self._clicked(p, c, r))
            view.setToolTip("Click or drag: move the box in this plane.\nMouse wheel: move it through this plane, 1 mm a step.")
        self.axial.scrolled.connect(lambda n: self._nudge(2, n))
        self.coronal.scrolled.connect(lambda n: self._nudge(1, -n))
        self.sagittal.scrolled.connect(lambda n: self._nudge(0, n * self._lateral_sign()))
        ct_layout.addLayout(views, 1)
        row = QtWidgets.QHBoxLayout()
        self.folds_combo = QtWidgets.QComboBox()
        self.folds_combo.addItem("1 fold (recommended)", [0])
        self.folds_combo.addItem("3 folds (ensemble, more memory)", [0, 1, 2])
        self.folds_combo.addItem("5 folds (full ensemble, most memory)", [0, 1, 2, 3, 4])
        row.addWidget(self.folds_combo)
        self.mirror_check = QtWidgets.QCheckBox("Test-time mirroring (more accurate, ~8x slower)")
        self.mirror_check.setChecked(True)
        row.addWidget(self.mirror_check)
        row.addStretch(1)
        self.go_button = QtWidgets.QPushButton("Segment the CT")
        self.go_button.setStyleSheet("font-weight: bold; padding: 6px;")
        self.go_button.clicked.connect(self._run_ct)
        row.addWidget(self.go_button)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        row.addWidget(self.cancel_button)
        ct_layout.addLayout(row)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("")
        ct_layout.addWidget(self.progress)
        self.ct_status = QtWidgets.QLabel("")
        ct_layout.addWidget(self.ct_status)
        self.ct_group.setVisible(False)
        layout.addWidget(self.ct_group, 1)
        self._show_side_choice(False)

        self.mri_group = QtWidgets.QGroupBox("3. MRI segmentation (VS-SEG skull base pipeline)")
        grid = QtWidgets.QGridLayout(self.mri_group)
        grid.addWidget(QtWidgets.QLabel("Tumor from"), 0, 0)
        self.tumor_group = QtWidgets.QButtonGroup(self)
        self.tumor_buttons = {}
        for col, (key, text, tip) in enumerate((
                ("t1c", "Contrast T1", "KCL VS-SEG nnU-Net on the contrast T1"),
                ("t2", "T2", "KCL VS-SEG nnU-Net on the T2"),
                ("both", "Both", "The contrast T1, T2 and T1 + T2 models, averaged"),
                ("none", "No tumor", "A case without a tumor (choose the ear below)"))):
            b = QtWidgets.QRadioButton(text)
            b.setToolTip(tip)
            self.tumor_group.addButton(b, col)
            self.tumor_buttons[key] = b
            grid.addWidget(b, 0, 1 + col)
        self._tumor_pref = None   # the user's own choice; else the best available (both > T1c > T2 > none)
        self.tumor_group.buttonClicked.connect(lambda b: setattr(self, "_tumor_pref", next(
            k for k, x in self.tumor_buttons.items() if x is b)))
        self.tumor_group.buttonClicked.connect(self._set_enabled)
        self.anatomy_label = QtWidgets.QLabel("Anatomy")
        grid.addWidget(self.anatomy_label, 1, 0)
        self.anatomy = {}
        for i, (key, text, tip) in enumerate((
                ("inner_ear", "Labyrinth", "IEVNet on the T2, refined with nnInteractive"),
                ("venous", "Sigmoid sinus + jugular bulb", "From SuperSynth's veins"),
                ("supersynth", "Brainstem + cerebellum", "SuperSynth"),
                ("bone", "Temporal bone", "T2 + nnInteractive shell, SuperSynth around the canal, labyrinth, apex"))):
            b = QtWidgets.QCheckBox(text)
            b.setToolTip(tip)
            b.setChecked(True)
            b.toggled.connect(self._set_enabled)
            self.anatomy[key] = b
            grid.addWidget(b, 1 + i // 2, 1 + 2 * (i % 2), 1, 2)
        self.ear_combo = QtWidgets.QComboBox()
        self.ear_combo.addItem("Ear: the tumor's side", "")
        self.ear_combo.addItem("Left ear", "L")
        self.ear_combo.addItem("Right ear", "R")
        grid.addWidget(self.ear_combo, 3, 1, 1, 2)
        self.mri_note = QtWidgets.QLabel("")
        self.mri_note.setWordWrap(True)
        self.mri_note.setStyleSheet("color: gray;")
        grid.addWidget(self.mri_note, 4, 0, 1, 5)
        grid.setColumnStretch(4, 1)
        self.mri_group.setVisible(False)
        layout.addWidget(self.mri_group)

        build = QtWidgets.QGroupBox("4. Build the case, then check it in Review && edit")
        row = QtWidgets.QHBoxLayout(build)
        row.addWidget(QtWidgets.QLabel("Name"))
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setPlaceholderText("case name (no patient names)")
        row.addWidget(self.name_edit, 1)
        self.mf_check = QtWidgets.QCheckBox("Middle fossa case")
        self.mf_check.setToolTip("Extend the bone up the squama (above the 50 mm box) and add the middle fossa "
                                 "craniotomy planner to the viewer. Needs a CT that covers the squama.")
        row.addWidget(self.mf_check)
        self.build_button = QtWidgets.QPushButton("Build the case and open it in Review && edit")
        self.build_button.setStyleSheet("font-weight: bold; padding: 6px;")
        self.build_button.clicked.connect(self._build_case)
        row.addWidget(self.build_button)
        self.build_status = QtWidgets.QLabel("")
        self.build_status.setWordWrap(True)
        layout.addWidget(build)
        layout.addWidget(self.build_status)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)
        layout.addWidget(self.log)
        self._set_enabled()

    def _check_install(self):
        model = self.tbone_dir / "nnUNet_results" / "Dataset101_TemporalBone"
        if not self.python.is_file():
            self._say(f"Segmentation Python not found: {self.python}\n"
                      "Set tbone_seg_dir in gui_setup.yaml to the tbone-seg-nnunetv2 checkout.")
        elif not model.is_dir():
            self._say(f"Model not found in {model}.")
        if not (VIEWER_REPO / "scripts" / "import_mri.py").is_file():
            self._say(f"Skull base viewer repo not found in {VIEWER_REPO}: steps 3-4 need it.")

    def _say(self, text):
        self.log.appendPlainText(text)

    # ------------------------------------------------------------ state

    def _chosen(self, combo, items):
        uid = combo.currentData()
        return next((s for s in items if s["uid"] == uid), None)

    def _ct(self):
        return self._chosen(self.ct_combo, self.series)

    def _t2(self):
        return self._chosen(self.t2_combo, self.mr_series)

    def _t1c(self):
        return self._chosen(self.t1c_combo, self.mr_series)

    def _mri(self):
        """The MRI series registered to the CT: the T2, else the contrast T1."""
        return self._t2() or self._t1c()

    def _tumor_models(self):
        key = next(k for k, b in self.tumor_buttons.items() if b.isChecked())
        return {"t1c": ["t1c"], "t2": ["t2"], "both": ["t1c", "t2", "t1t2"], "none": []}[key]

    def _set_enabled(self, *_):
        if not hasattr(self, "build_button"):     # still building the layout
            return
        busy = self._process.state() != QProcess.NotRunning
        building = self._case_process.state() != QProcess.NotRunning
        ct, mri = self._ct(), self._mri()
        for w in (self.folder_button, self.more_button, self.ct_combo, self.t2_combo, self.t1c_combo):
            w.setEnabled(not busy and not building)
        self.go_button.setEnabled(not busy and self.meta is not None and self._laterality() != "")
        self.cancel_button.setEnabled(busy)
        has_t1c, has_t2 = self._t1c() is not None, self._t2() is not None
        self.tumor_buttons["t1c"].setEnabled(has_t1c)
        self.tumor_buttons["t2"].setEnabled(has_t2)
        self.tumor_buttons["both"].setEnabled(has_t1c and has_t2)
        for key in ([self._tumor_pref] if self._tumor_pref else []) + ["both", "t1c", "t2", "none"]:
            if self.tumor_buttons[key].isEnabled():
                if not self.tumor_buttons[key].isChecked():
                    self.tumor_buttons[key].setChecked(True)
                break
        mri_only = mri is not None and ct is None
        for key, box in self.anatomy.items():
            box.setVisible(mri_only or key == "venous")
            box.setEnabled(has_t2 or key == "venous")
        self.anatomy["bone"].setEnabled(mri_only and has_t2 and self.anatomy["inner_ear"].isChecked())
        self.ear_combo.setVisible(mri_only)
        if ct is not None and mri is not None:
            self.mri_note.setText("With the CT, the temporal bone model gives the labyrinth, nerves, IAC and bone; the "
                                  "MRI adds the tumor and the jugular bulb.")
        elif mri_only:
            self.mri_note.setText("No CT: everything comes from the MRI (a few minutes on the GPU). The case can go to "
                                  "the Skull Base Viewer; a simulator anatomy needs a CT.")
        # step 4: what is still missing
        missing = []
        if ct is None and mri is None:
            missing.append("choose a CT and / or an MRI")
        if ct is not None and self.ct_done is None:
            missing.append("segment the CT (step 2)")
        if ct is not None and mri is not None and self.reg.result is None:
            missing.append("register the MRI to the CT (step 1)")
        if mri_only and not has_t2:
            missing.append("choose the T2 (the MRI pipeline's reference)")
        if mri_only and not self._tumor_models() and not self.ear_combo.currentData():
            missing.append("choose the ear (no tumor)")
        self.build_button.setEnabled(not missing and not building and not busy)
        if not building and missing:
            self.build_status.setText("To build the case: " + "; ".join(missing) + ".")
        elif not building and self.build_status.text().startswith("To build"):
            self.build_status.setText("")

    # ------------------------------------------------------------ worker (tbone venv)

    def _start(self, job, args):
        self._job, self._stdout, self._result, self._error = job, "", None, None
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self._process.setProcessEnvironment(env)
        self._process.setWorkingDirectory(str(WORK_ROOT.parent if WORK_ROOT.parent.is_dir() else REPO))
        extra = ["--tbone-dir", str(self.tbone_dir)] if job == "run" else []
        self._process.start(str(self.python), ["-I", str(WORKER), *args, *extra])
        self._set_enabled()

    def _read_output(self):
        self._stdout += bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._stdout = self._stdout.replace("\r", "\n").split("\n")
        for line in lines:
            self._handle_line(line)

    def _handle_line(self, line):
        if line.startswith("@progress "):
            _, fraction, text = line.split(" ", 2)
            self.progress.setValue(int(float(fraction) * 1000))
            self.progress.setFormat(text)
        elif line.startswith("@result "):
            self._result = json.loads(line[len("@result "):])
        elif line.startswith("@error "):
            self._error = line[len("@error "):]
        elif line.strip() and "it/s]" not in line and "s/it]" not in line:
            self.log.appendPlainText(line)

    def _finished(self, code, _status):
        if self._stdout:
            self._handle_line(self._stdout)
            self._stdout = ""
        job, self._job = self._job, None
        result, error = self._result, self._error
        if error or code != 0 or result is None:
            self._say(f"Failed: {error or f'exit code {code}'}")
            self.progress.setFormat("Failed")
        elif job in ("scan", "scan_more"):
            self._scanned(result["series"], added=job == "scan_more")
        elif job == "load":
            self._loaded(result)
        elif job == "run":
            self._ct_segmented(result)
        self._set_enabled()

    def _cancel(self):
        if self._process.state() != QProcess.NotRunning:
            self._process.kill()
            self._say("Cancelled.")

    # ------------------------------------------------------------ 1. scans

    def _choose_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "DICOM folder", str(pathlib.Path.home() / "Downloads"))
        if folder:
            self.open_folder(folder)

    def open_folder(self, folder):
        self.folder_label.setText(folder)
        self.series, self.mr_series, self.meta, self.preview, self.ct_done = [], [], None, None, None
        self.reg.result = None
        self.name_edit.clear()                     # named after the new folder once it is scanned
        self._tumor_pref = None                    # a new patient: the best tumor source again
        self._fill_combos()
        self.progress.setFormat("Looking for DICOM series...")
        self._start("scan", ["scan", folder])

    def _choose_more(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Another DICOM folder", str(pathlib.Path.home() / "Downloads"))
        if folder:
            self._start("scan_more", ["scan", folder])

    def _series_label(self, s):
        label = f"{s.get('description') or '(no name)'}  |  {s['slices']} slices"
        if s.get("slice_thickness"):
            label += f", {float(s['slice_thickness']):g} mm"
        where = self._where(s)
        return label + (f"  |  {where}" if where else "")

    def _where(self, s):
        """The subfolder of the chosen folder a series sits in (helps tell same-named series apart)."""
        try:
            rel = pathlib.Path(s["folder"]).relative_to(self.folder_label.text())
        except (ValueError, KeyError):
            return pathlib.Path(s.get("folder", "")).name
        return "/".join(rel.parts[:2]) if rel.parts else ""

    @staticmethod
    def _sort_cts(cts):
        """Thin (<= 1 mm) reconstructions first, then the most slices: the temporal bone recon."""
        def rank(s):
            try:
                thin = float(s.get("slice_thickness") or 99) <= 1.0
            except ValueError:
                thin = False
            return (not thin, -s["slices"])
        return sorted(cts, key=rank)

    @staticmethod
    def _t2_rank(s):
        text = (s.get("description") or "").lower()
        return (not re.search(r"ciss|fiesta|space|spc|cube|drive|t2", text), bool(re.search(r"mpr|cor|sag", text)),
                -s["slices"])

    @staticmethod
    def _t1c_rank(s):
        text = (s.get("description") or "").lower()
        return (not (re.search(r"c\+|\+c|post|gad|contrast", text)
                     and not re.search(r"ciss|fiesta|space|spc|cube|t2", text)), -s["slices"])

    def _usable(self, series):
        """(CT, MR) series worth listing; the rest (scouts, dose pages, reports) only logged."""
        skipped = [s for s in series if s.get("skip")]
        if skipped:
            self._say(f"Left out {len(skipped)} series: " + "; ".join(
                f"{s.get('description') or '(no name)'} ({s['skip']})" for s in skipped[:6])
                + (" ..." if len(skipped) > 6 else ""))
        keep = [s for s in series if not s.get("skip")]
        return [s for s in keep if s.get("modality") == "CT"], [s for s in keep if s.get("modality") == "MR"]

    def _scanned(self, series, added=False):
        cts, mrs = self._usable(series)
        before = (self.ct_combo.currentData(), self.t2_combo.currentData(), self.t1c_combo.currentData())
        known = {s["uid"] for s in self.series + self.mr_series}
        self.series = self._sort_cts(self.series + [s for s in cts if s["uid"] not in known])
        self.mr_series += [s for s in mrs if s["uid"] not in known]
        self._fill_combos(before)
        self.progress.setFormat("")
        self._say(f"Found {len(cts)} CT and {len(mrs)} MR series" + (" more." if added else "."))
        if not self.name_edit.text().strip():
            self.name_edit.setText(pathlib.Path(self.folder_label.text()).name.replace("_dicom", ""))
        self._ct_changed()

    def _fill_combos(self, before=(None, None, None)):
        """CT: thin bone recon first; T2: CISS / FIESTA / SPACE first; T1: post-contrast first. Each list has None;
        the best candidate is chosen unless the user chose before (or it does not look like that kind)."""
        def fill(combo, items, rank, keep, auto):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("None", None)
            ordered = sorted(items, key=rank) if rank else items
            for s in ordered:
                combo.addItem(self._series_label(s), s["uid"])
            i = combo.findData(keep) if keep else (1 if ordered and auto(ordered[0]) else 0)
            combo.setCurrentIndex(max(i, 0))
            combo.blockSignals(False)
        fill(self.ct_combo, self.series, None, before[0], lambda s: True)
        fill(self.t2_combo, self.mr_series, self._t2_rank, before[1], lambda s: not self._t2_rank(s)[0])
        fill(self.t1c_combo, self.mr_series, self._t1c_rank, before[2], lambda s: not self._t1c_rank(s)[0])
        if not self.mr_series and not self.series:
            self.ct_combo.setItemText(0, "None (no series yet)")

    def _ct_changed(self, *_):
        ct = self._ct()
        self.ct_group.setVisible(ct is not None)
        if ct is not None and (self.meta is None or self.meta.get("series_uid") != ct["uid"]):
            self._load_ct(ct)
        self._mri_changed()

    def _mri_changed(self, *_):
        ct, mri = self._ct(), self._mri()
        notes = []
        if mri and ct and mri.get("patient") and ct.get("patient") and mri["patient"] != ct["patient"]:
            notes.append("<b style='color:#c60'>Check: the CT and the MRI have different patient IDs.</b>")
        t2, t1c = self._t2(), self._t1c()
        if t2 and t1c and t2.get("patient") and t1c.get("patient") and t2["patient"] != t1c["patient"]:
            notes.append("<b style='color:#c60'>Check: the T2 and the contrast T1 have different patient IDs.</b>")
        if ct is None and mri is None and (self.series or self.mr_series):
            notes.append("Choose a CT and / or an MRI series.")
        self.scan_note.setText(" ".join(notes))
        self.reg_box.setVisible(ct is not None and mri is not None)
        self.reg.use_scans(ct, mri, self.mr_series)
        self.mri_group.setVisible(mri is not None)
        self._set_enabled()

    def _load_ct(self, s):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.work = WORK_ROOT / stamp
        self.work.mkdir(parents=True, exist_ok=True)
        self.meta, self.ct_done = None, None
        self.ct_status.setText("")
        self._start("load", ["load", s["folder"], s["uid"], str(self.work)])

    # ------------------------------------------------------------ 2. CT: ear and box

    def _loaded(self, meta):
        self.meta = meta
        self.meta.setdefault("series_uid", (self._ct() or {}).get("uid"))
        self.preview = np.load(pathlib.Path(meta["work"]) / "preview.npy")
        side = meta.get("laterality") or ""
        self.radio_left.setChecked(side == "left")
        self.radio_right.setChecked(side == "right")
        if side:
            self.laterality_label.setText(f"Ear: {side.upper()} (from the {meta['laterality_source']})")
            self._show_side_choice(False)
        else:
            self.side_group.setExclusive(False)
            self.radio_left.setChecked(False)
            self.radio_right.setChecked(False)
            self.side_group.setExclusive(True)
            self.laterality_label.setText("Ear: which side? The scan does not say.")
            self._show_side_choice(True)
        self.center = list(meta["ear_centers"].get(side or "right"))
        self._update_views()
        self._set_enabled()

    def _show_side_choice(self, show):
        self.radio_left.setVisible(show)
        self.radio_right.setVisible(show)
        self.change_side.setVisible(not show and self.meta is not None)

    def _laterality(self):
        return "left" if self.radio_left.isChecked() else "right" if self.radio_right.isChecked() else ""

    def _side_changed(self, *_):
        side = self._laterality()
        self.laterality_label.setText(f"Ear: {side.upper()} (chosen)")
        if self.meta:
            self.center = list(self.meta["ear_centers"][side])
            self._update_views()
        self._set_enabled()

    def _to_index(self, point):
        direction = np.array(self.meta["preview_direction"]).reshape(3, 3)
        offset = np.array(point) - np.array(self.meta["preview_origin"])
        return (direction.T @ offset) / np.array(self.meta["preview_spacing"])

    def _to_point(self, index):
        direction = np.array(self.meta["preview_direction"]).reshape(3, 3)
        return (np.array(self.meta["preview_origin"]) +
                direction @ (np.array(index) * np.array(self.meta["preview_spacing"]))).tolist()

    def _lateral_sign(self):
        return -1 if self._laterality() == "right" else 1  # LPS x grows toward the patient's left

    def _nudge(self, axis, steps):
        if self.meta is None:
            return
        self.center[axis] += float(steps)
        self._update_views()

    def _auto_center(self):
        return list(self.meta["ear_centers"][self._laterality() or "right"])

    def _reset_box(self):
        if self.meta is not None:
            self.center = self._auto_center()
            self._update_views()

    def _clicked(self, plane, col, row):
        if self.meta is None:
            return
        i, j, k = self._to_index(self.center)
        depth = self.preview.shape[0]
        if plane == "axial":
            i, j = col, row
        elif plane == "coronal":
            i, k = col, depth - 1 - row
        else:
            j, k = col, depth - 1 - row
        self.center = self._to_point([i, j, k])
        self._update_views()

    def _update_views(self, *_):
        if self.meta is None or self.preview is None:
            return
        depth, rows, cols = self.preview.shape
        i, j, k = self._to_index(self.center)
        i, j, k = (int(np.clip(round(v), 0, n - 1)) for v, n in zip((i, j, k), (cols, rows, depth)))
        size = self.size_spin.value()
        half = np.array([size / 2.0 / s for s in self.meta["preview_spacing"]])
        flipped = depth - 1 - k
        # Radiological convention: the patient's right on the left of the screen (LPS i grows to the left).
        self.axial.show_plane(self.preview[k], (i, j, half[0], half[1]), ("R", "L"))
        self.coronal.show_plane(self.preview[::-1, j, :], (i, flipped, half[0], half[2]), ("R", "L"))
        self.sagittal.show_plane(self.preview[::-1, :, i], (j, flipped, half[1], half[2]), ("A", "P"))
        self.box_label.setText(f"Model input: {int(round(size / MODEL_SPACING_MM))}\u00b3 voxels at {MODEL_SPACING_MM} mm")
        moved = np.array(self.center) - np.array(self._auto_center())
        lateral = moved[0] * self._lateral_sign()
        self.position_label.setText(
            "Box moved from the automatic spot: "
            f"{abs(lateral):.0f} mm {'lateral' if lateral >= 0 else 'medial'}, "
            f"{abs(moved[1]):.0f} mm {'posterior' if moved[1] >= 0 else 'anterior'}, "
            f"{abs(moved[2]):.0f} mm {'superior' if moved[2] >= 0 else 'inferior'}")

    def _run_ct(self):
        side = self._laterality()
        if not side:
            self._say("Choose the ear first.")
            return
        folds = self.folds_combo.currentData()
        name = self.name_edit.text().strip() or (self.meta.get("description") or "CT")
        args = ["run", self.meta["work"], "--center", *[f"{v:.3f}" for v in self.center],
                "--size", str(self.size_spin.value()), "--folds", *map(str, folds),
                "--name", name, "--laterality", side, "--no-volume"]
        if not self.mirror_check.isChecked():
            args.append("--no-mirroring")
        self._say(f"Segmenting the CT ({side} ear, {len(folds)} fold{'s' if len(folds) > 1 else ''})...")
        self.ct_done = None
        self._start("run", args)

    def _ct_segmented(self, result):
        self.ct_done = result
        self.ct_status.setText(f"Segmented in {result['seconds']:.0f} s (GPU peak {result['peak_gpu_gib']:.1f} GiB). "
                               "Next: " + ("register the MRI (step 1) and " if self._mri() and self.reg.result is None
                                           else "") + "build the case (step 4).")
        self._log_crop(result)

    def _log_crop(self, result):
        """One line per segmentation: where the automatic box was, where the proctor put it, and where the
        ossicles, labyrinth, facial nerve etc. landed. Learning data for an automatic crop (no patient data)."""
        import hashlib

        meta = self.meta or {}
        entry = {"date": datetime.datetime.now().isoformat(timespec="seconds"),
                 "work": pathlib.Path(result.get("work", "")).name,
                 "series": hashlib.sha256(meta.get("series_uid", "").encode()).hexdigest()[:16],
                 "description": meta.get("description", ""), "laterality": result["laterality"],
                 "laterality_source": meta.get("laterality_source") or "chosen", "scan_size": meta.get("size"),
                 "scan_spacing_mm": meta.get("spacing"), "scan_origin_mm": meta.get("origin"),
                 "auto_center_mm": meta.get("ear_centers", {}).get(result["laterality"]), "folds": result["folds"],
                 "mirroring": result.get("mirroring"), **result.get("crop", {})}
        try:
            with CROP_LOG.open("a") as handle:
                handle.write(json.dumps(entry) + "\n")
        except OSError as exc:
            self._say(f"Could not write the crop log: {exc}")

    # ------------------------------------------------------------ 4. build the case (viewer repo)

    def _model_args(self, with_ct):
        models = self._tumor_models()
        stages = (["tumor"] if models else [])
        if with_ct:
            stages += ["supersynth", "venous"] if self.anatomy["venous"].isChecked() else []
        else:
            if self.anatomy["supersynth"].isChecked() or self.anatomy["venous"].isChecked():
                stages.append("supersynth")
            for key in ("inner_ear", "venous", "bone"):
                if self.anatomy[key].isChecked() and self.anatomy[key].isEnabled():
                    stages.append(key)
        return ["--stages", *stages, "--tumor-models", *models]

    def _build_case(self):
        ct, mri, t2, t1c = self._ct(), self._mri(), self._t2(), self._t1c()
        name = self.name_edit.text().strip() or "case"
        if ct is not None:
            args = ["python", "-u", "scripts/publish_fivrs.py", str(self.work), "--draft", "--name", name]
            if mri is not None:
                args += ["--registration", self.reg.result["work"], *self._model_args(True)]
                if t2 is not None and t1c is not None and t1c["uid"] != t2["uid"]:
                    args += ["--t1c", t1c["folder"], "--t1c-uid", t1c["uid"]]
            else:
                args.append("--no-mri")
            if self.mf_check.isChecked():
                args.append("--middle-fossa")
        else:
            args = ["python", "-u", "scripts/import_mri.py", "--t2", t2["folder"], "--t2-uid", t2["uid"],
                    "--name", name, "--draft", *self._model_args(False)]
            if t1c is not None and t1c["uid"] != t2["uid"]:
                args += ["--t1c", t1c["folder"], "--t1c-uid", t1c["uid"]]
            if self.ear_combo.currentData():
                args += ["--side", self.ear_combo.currentData()]
        cmd = f"source env/activate.local.sh >/dev/null 2>&1; exec {' '.join(shlex.quote(a) for a in args)}"
        self._case_out, self._case_result, self._case_error = "", None, None
        self.build_status.setText("Building the case...")
        self._say("Building the case: " + " ".join(args[2:4]))
        self._case_process.setWorkingDirectory(str(VIEWER_REPO))
        self._case_process.start("bash", ["-c", cmd])
        self._set_enabled()

    def _case_read(self):
        self._case_out += bytes(self._case_process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._case_out = self._case_out.split("\n")
        for line in lines:
            if line.startswith("@progress "):
                _, f, *text = line.split(" ")
                self.build_status.setText(f"{float(f) * 100:.0f}%  {' '.join(text)}")
            elif line.startswith("@result "):
                self._case_result = json.loads(line[len("@result "):])
            elif line.startswith("@error "):
                self._case_error = line[len("@error "):]

    def _case_finished(self, code, _status):
        r = self._case_result
        if r and code == 0:
            self.build_status.setText(f"Built {r['case']} in {r['seconds']:.0f} s: opened in Review & edit.")
            self._say(f"Case {r['case']} built.")
            open_review = getattr(self.ui, "open_review", None)
            if open_review is not None:
                open_review(r["case"])
        else:
            self.build_status.setText(f"Building the case failed: {self._case_error or f'exit code {code}'}")
            self._say(self._case_out[-500:])
        self._set_enabled()
