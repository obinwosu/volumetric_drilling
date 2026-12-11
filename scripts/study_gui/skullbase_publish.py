""""Publish to Skull Base Viewer" for the launcher's Add a volume tab.

Sends a segmented temporal bone (an "Add a volume" work folder: the CT box + tbone nnU-Net labels),
optionally with a "Register MRI" folder (the registered MRI, its tumor), to the patient-specific
3D viewer in ~/vs-skullbase-pipeline. That repo's scripts/publish_fivrs.py does the work in its
own environment (it runs SuperSynth on the MRI for the jugular bulb), and the case then shows up on
the viewer's case page (scripts/serve.py, port 8770; over Tailscale on the iPad).
"""
from __future__ import annotations

import json
import os
import pathlib
import shlex

from PyQt5 import QtWidgets
from PyQt5.QtCore import QProcess, QUrl
from PyQt5.QtGui import QDesktopServices

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
SEG_ROOT = REPO / "resources" / "intermediate_volumes" / "segmentation"
REG_ROOT = REPO / "resources" / "intermediate_volumes" / "registration"
VIEWER_REPO = pathlib.Path(os.environ.get("SKULLBASE_VIEWER_REPO", pathlib.Path.home() / "vs-skullbase-pipeline"))
VIEWER_URL = os.environ.get("SKULLBASE_VIEWER_URL", "http://127.0.0.1:8770")


def _json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def segmentations():
    """(label, folder, result) for every finished segmentation, newest first."""
    out = []
    for d in sorted(SEG_ROOT.glob("*/"), reverse=True):
        r = _json(d / "result.json")
        if (d / "segmentation.nii.gz").is_file() and (d / "crop_0000.nii.gz").is_file():
            name = r.get("name") or pathlib.Path(r.get("adf", d.name)).stem.replace("volume_", "")
            out.append((f"{d.name}  ·  {name}" + ("  ·  + MRI tumor" if r.get("registration") else ""), d, r))
    return out


def registrations():
    out = []
    for d in sorted(REG_ROOT.glob("*/"), reverse=True):
        r = _json(d / "registration.json")
        if (d / "mri_to_ct.tfm").is_file() and (d / "mri.nii.gz").is_file():
            tumor = "  ·  tumor" if (d / "tumor" / "tumor_mri.nii.gz").is_file() else ""
            out.append((f"{d.name}  ·  {r.get('ct_description', '').strip()} + {r.get('mri_description', '').strip()}{tumor}",
                        d, r))
    return out


class PublishDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, current=None, registration=None):
        super().__init__(parent)
        self.current_registration = registration
        self.setWindowTitle("Publish to Skull Base Viewer")
        form = QtWidgets.QFormLayout(self)
        self.seg = QtWidgets.QComboBox()
        self.segs = segmentations()
        for label, d, _ in self.segs:
            self.seg.addItem(label, str(d))
        if current is not None:
            i = self.seg.findData(str(pathlib.Path(current)))
            if i >= 0:
                self.seg.setCurrentIndex(i)
        form.addRow("Segmented CT", self.seg)
        self.reg = QtWidgets.QComboBox()
        self.reg.addItem("None: CT only", "")
        for label, d, _ in registrations():
            self.reg.addItem(label, str(d))
        form.addRow("Registered MRI", self.reg)
        note = QtWidgets.QLabel("With an MRI: the tumor (if one was segmented) and the jugular bulb come from the MRI; "
                                "everything else from the CT. The MRI step runs SuperSynth (a few minutes).")
        note.setWordWrap(True)
        form.addRow(note)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("case name on the viewer (default: the volume name; no patient names)")
        form.addRow("Name", self.name)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Publish")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.seg.currentIndexChanged.connect(self._match_registration)
        self._match_registration()

    def _match_registration(self, *_):
        """Preselect the registration the segmentation was made with (FIVRS tumor volumes record it)."""
        i = self.seg.currentIndex()
        if i < 0:
            return
        reg = self.segs[i][2].get("registration") or self.current_registration
        j = self.reg.findData(str(pathlib.Path(reg))) if reg else 0
        self.reg.setCurrentIndex(max(j, 0))

    def values(self):
        return self.seg.currentData(), self.reg.currentData(), self.name.text().strip()


class PublishRow(QtWidgets.QWidget):
    """Button + progress line; current_work() gives the tab's latest work folder (preselected)."""

    def __init__(self, current_work=lambda: None, current_registration=lambda: None, parent=None, on_ready=None):
        """on_ready(case): the case is prepared (a draft for the Review & edit tab); None: publish directly."""
        super().__init__(parent)
        self.on_ready = on_ready
        self.extra_args = lambda: []  # e.g. the MRI model choices
        self.current_work = current_work
        self.current_registration = current_registration
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.button = QtWidgets.QPushButton("Prepare for the Skull Base Viewer...")
        self.button.setToolTip("Build the patient-specific 3D viewer (iPad / browser) from a segmented CT,\n"
                               "optionally with the registered MRI's tumor and jugular bulb.")
        self.button.clicked.connect(self._ask)
        row.addWidget(self.button)
        self.status = QtWidgets.QLabel("")
        row.addWidget(self.status, 1)
        self.open_button = QtWidgets.QPushButton("Open viewer")
        self.open_button.setVisible(False)
        self.open_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(self.url)))
        row.addWidget(self.open_button)
        self.url = VIEWER_URL
        self._out = ""
        self._result = self._error = None
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        if not (VIEWER_REPO / "scripts" / "publish_fivrs.py").is_file():
            self.button.setEnabled(False)
            self.status.setText(f"Skull base viewer not found in {VIEWER_REPO}")

    def _ask(self):
        dlg = PublishDialog(self, self.current_work(), self.current_registration())
        if not dlg.segs:
            self.status.setText("No segmented CT yet: segment one first.")
            return
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        seg, reg, name = dlg.values()
        self.start(["python", "-u", "scripts/publish_fivrs.py", seg] + (["--registration", reg] if reg else [])
                   + (["--name", name] if name else []) + (list(self.extra_args()) if reg else []))

    def start(self, args):
        if self.on_ready is not None and "--draft" not in args:
            args = list(args) + ["--draft"]
        self._start(args)

    def _start(self, args):
        """Run a script of the viewer repo in its environment; @progress lines show in the status."""
        cmd = f"source env/activate.local.sh >/dev/null 2>&1; exec {' '.join(shlex.quote(a) for a in args)}"
        self._result = self._error = None
        self._out = ""
        self.open_button.setVisible(False)
        self.button.setEnabled(False)
        self.status.setText("Preparing..." if "--draft" in args else "Publishing...")
        self.proc.setWorkingDirectory(str(VIEWER_REPO))
        self.proc.start("bash", ["-c", cmd])

    def _read(self):
        self._out += bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        *lines, self._out = self._out.split("\n")
        for line in lines:
            if line.startswith("@progress "):
                _, f, *text = line.split(" ")
                self.status.setText(f"{float(f) * 100:.0f}%  {' '.join(text)}")
            elif line.startswith("@result "):
                self._result = json.loads(line[len("@result "):])
            elif line.startswith("@error "):
                self._error = line[len("@error "):]

    def _finished(self, code, _status):
        self.button.setEnabled(True)
        if self._result and code == 0 and self._result.get("draft"):
            self.status.setText(f"{self._result['case']} is ready ({self._result['seconds']:.0f} s): check it in the "
                                "Review & edit tab, then publish it there.")
            if self.on_ready is not None:
                self.on_ready(self._result["case"])
        elif self._result and code == 0:
            self.url = f"{VIEWER_URL}/{self._result['case']}/viewer.html"
            self.status.setText(f"Published {self._result['case']} ({self._result['seconds']:.0f} s). "
                                "It is on the viewer's case page.")
            self.open_button.setVisible(True)
        else:
            self.status.setText(f"Publishing failed: {self._error or f'exit code {code}'}")


class MriImportBox(QtWidgets.QGroupBox):
    """The MRI models of the skull base viewer's pipeline (~/vs-skullbase-pipeline, vsseg/model_choices.py),
    as a checklist. MRI only: its button runs them (scripts/import_mri.py) and the case opens in Review &
    edit. With a CT: the CT model gives the inner ear and the bone; the tumor / SuperSynth / jugular bulb
    choices go with "Prepare for the Skull Base Viewer" (scripts/publish_fivrs.py)."""

    def __init__(self, parent=None):
        super().__init__("MRI models (VS-SEG skull base pipeline)", parent)
        self.on_ready = None
        self.with_ct = False
        grid = QtWidgets.QGridLayout(self)
        self.t2_label, self.t1c_label = QtWidgets.QLabel("T2"), QtWidgets.QLabel("Contrast T1")
        grid.addWidget(self.t2_label, 0, 0)
        self.t2 = QtWidgets.QComboBox()
        self.t2.setToolTip("A heavily T2-weighted 3D series (CISS / FIESTA / SPACE): inner ear, reference grid.")
        grid.addWidget(self.t2, 0, 1, 1, 4)
        grid.addWidget(self.t1c_label, 1, 0)
        self.t1c = QtWidgets.QComboBox()
        self.t1c.setToolTip("Post-contrast T1: tumor and veins. Optional.")
        self.t1c.currentIndexChanged.connect(self._sync)
        grid.addWidget(self.t1c, 1, 1, 1, 4)

        self.tumor = QtWidgets.QCheckBox("Tumor: KCL VS-SEG nnU-Nets on")
        self.tumor.setToolTip("Kujawa et al. vestibular schwannoma nnU-Nets; the chosen ones are averaged.")
        self.tumor_models = {k: QtWidgets.QCheckBox(t) for k, t in
                             (("t1c", "contrast T1"), ("t2", "T2"), ("t1t2", "T1 + T2 together"))}
        grid.addWidget(self.tumor, 2, 0, 1, 2)
        for col, box in enumerate(self.tumor_models.values()):
            box.setChecked(True)
            grid.addWidget(box, 2, 2 + col)
        self.inner_ear = QtWidgets.QCheckBox("Inner ear: IEVNet, refined with")
        self.refine = QtWidgets.QComboBox()
        for text, key in (("nnInteractive", "nninteractive"), ("classical steps", "classical"), ("nothing", "none")):
            self.refine.addItem(text, key)
        self.canals = QtWidgets.QCheckBox("canal completion")
        self.canals.setChecked(True)
        grid.addWidget(self.inner_ear, 3, 0, 1, 2)
        grid.addWidget(self.refine, 3, 2)
        grid.addWidget(self.canals, 3, 3)
        self.supersynth = QtWidgets.QCheckBox("Brain, skull and veins: SuperSynth")
        grid.addWidget(self.supersynth, 4, 0, 1, 3)
        self.venous = QtWidgets.QCheckBox("Sigmoid sinus / jugular bulb (from SuperSynth's veins)")
        grid.addWidget(self.venous, 5, 0, 1, 3)
        self.bone = QtWidgets.QCheckBox("Temporal bone on the T2: nnInteractive (needs the inner ear)")
        grid.addWidget(self.bone, 6, 0, 1, 3)
        for box in (self.tumor, self.inner_ear, self.supersynth, self.venous, self.bone):
            box.setChecked(True)
            box.toggled.connect(self._sync)
        for box in self.tumor_models.values():
            box.toggled.connect(self._sync)

        self.name_label = QtWidgets.QLabel("Name")
        grid.addWidget(self.name_label, 7, 0)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("case name on the viewer (no patient names)")
        grid.addWidget(self.name, 7, 1, 1, 2)
        self.side = QtWidgets.QComboBox()
        self.side.addItem("Ear: the tumor's side", "")
        self.side.addItem("Left ear", "L")
        self.side.addItem("Right ear", "R")
        self.side.setToolTip("Needed without the tumor models (or when they find nothing).")
        grid.addWidget(self.side, 7, 3, 1, 2)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: gray;")
        grid.addWidget(self.note, 8, 0, 1, 5)
        self.row = PublishRow(on_ready=lambda case: self.on_ready and self.on_ready(case))
        self.row.button.setText("Run the MRI models")
        self.row.button.clicked.disconnect()
        self.row.button.clicked.connect(self._run)
        grid.addWidget(self.row, 9, 0, 1, 5)
        grid.setColumnStretch(4, 1)
        self.series = []
        self._sync()

    # ------------------------------------------------------------ choices

    def set_ct(self, with_ct: bool):
        """With a CT the inner ear and bone come from the CT model, and the registered MRI is used."""
        self.with_ct = with_ct
        for w in (self.t2_label, self.t2, self.t1c_label, self.t1c, self.name_label, self.name, self.row):
            w.setVisible(not with_ct)
        self._sync()

    def _sync(self, *_):
        has_t1c = self.with_ct or self.t1c.currentData() is not None
        for key in ("t1c", "t1t2"):
            self.tumor_models[key].setEnabled(self.tumor.isChecked() and has_t1c)
        self.tumor_models["t2"].setEnabled(self.tumor.isChecked())
        for w in (self.inner_ear, self.refine, self.canals, self.bone):
            w.setEnabled(not self.with_ct)
        self.refine.setEnabled(not self.with_ct and self.inner_ear.isChecked())
        self.canals.setEnabled(not self.with_ct and self.inner_ear.isChecked())
        self.bone.setEnabled(not self.with_ct and self.inner_ear.isChecked())
        if self.with_ct:
            self.note.setText("With a CT, the temporal bone model gives the inner ear, nerves and bone; the MRI adds "
                              "the tumor and the jugular bulb. These run with \"Prepare for the Skull Base Viewer\". "
                              "A tumor saved in step 4 is used instead of the tumor models.")
        else:
            self.note.setText("Runs in the skull base viewer's environment on the GPU: tumor ~1-2 min, SuperSynth "
                              "~20 s, inner ear and veins ~1 min. Nothing is added to the simulator's anatomy list "
                              "(that needs a CT); the case opens in Review & edit.")

    def _models(self):
        return [k for k, box in self.tumor_models.items() if box.isChecked() and box.isEnabled()]

    def model_args(self) -> list[str]:
        """The checklist as scripts/import_mri.py / publish_fivrs.py options."""
        stages = []
        if self.tumor.isChecked() and self._models():
            stages.append("tumor")
        if self.supersynth.isChecked():
            stages.append("supersynth")
        if not self.with_ct and self.inner_ear.isChecked():
            stages.append("inner_ear")
        if self.venous.isChecked():
            stages.append("venous")
        if not self.with_ct and self.inner_ear.isChecked() and self.bone.isChecked():
            stages.append("bone")
        args = ["--stages", *stages, "--tumor-models", *(self._models() if "tumor" in stages else [])]
        if not self.with_ct:
            args += ["--inner-ear-refine", self.refine.currentData()]
            if not self.canals.isChecked():
                args.append("--no-canal-completion")
        return args

    def offer(self, mr_series, name=""):
        """MR series (tbone_worker.scan dicts). The best T2 and contrast T1 are chosen."""
        import re

        self.series = list(mr_series)
        low = lambda s: (s.get("description") or "").lower()  # noqa: E731
        t2_rank = lambda s: (not re.search(r"ciss|fiesta|space|spc|cube|drive|t2", low(s)),  # noqa: E731
                             bool(re.search(r"mpr|cor|sag", low(s))), -s["slices"])
        t1_rank = lambda s: (not (re.search(r"c\+|\+c|post|gad|contrast", low(s))  # noqa: E731
                                  and not re.search(r"ciss|fiesta|space|spc|cube|t2", low(s))), -s["slices"])
        label = lambda s: f"{s.get('description') or '(no name)'}  |  {s['slices']} slices"  # noqa: E731
        self.t2.clear()
        for s in sorted(self.series, key=t2_rank):
            self.t2.addItem(label(s), s)
        self.t1c.blockSignals(True)
        self.t1c.clear()
        self.t1c.addItem("None", None)
        ranked = sorted(self.series, key=t1_rank)
        for s in ranked:
            self.t1c.addItem(label(s), s)
        if ranked and t1_rank(ranked[0])[0] is False:
            self.t1c.setCurrentIndex(1)
        self.t1c.blockSignals(False)
        if name and not self.name.text().strip():
            self.name.setText(name)
        self.row.button.setEnabled(bool(self.series) and (VIEWER_REPO / "scripts" / "import_mri.py").is_file())
        self._sync()

    def _run(self):
        t2, t1c = self.t2.currentData(), self.t1c.currentData()
        if not t2:
            return
        args = ["python", "-u", "scripts/import_mri.py", "--t2", t2["folder"], "--t2-uid", t2["uid"]]
        if t1c and t1c["uid"] != t2["uid"]:
            args += ["--t1c", t1c["folder"], "--t1c-uid", t1c["uid"]]
        if self.name.text().strip():
            args += ["--name", self.name.text().strip()]
        if self.side.currentData():
            args += ["--side", self.side.currentData()]
        model_args = self.model_args()
        if "tumor" not in model_args[1:model_args.index("--tumor-models")] and not self.side.currentData():
            self.row.status.setText("Without the tumor models, choose the ear to show.")
            return
        self.row.start(args + model_args)
