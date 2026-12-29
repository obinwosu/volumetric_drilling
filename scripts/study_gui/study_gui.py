from PyQt5 import QtWidgets, uic
from PyQt5.QtGui import QPixmap, QFont
from PyQt5.QtCore import Qt, QEvent, QProcess, QProcessEnvironment, QTimer
from PyQt5.QtWidgets import QVBoxLayout, QButtonGroup, QFileDialog, QInputDialog, QMessageBox
import sys
from study_manager import StudyManager, RecordOptions
import gui_setup
from gui_setup import GUIConfiguration
from user_profiles import UserProfileStore, DEFAULT_BURR_MM, VALID_BURR_SIZES
import study_mode
import graphics_study_mode
import study_chooser
import proctor_pause
import add_volume_tab
import register_mri_tab
import edit_volume_tab
import expert_drilling_tab
import review_tab
import reviewable_session
import haptic_monitor_toggle
import haptics_preset
import structure_picker
import scrollable_tabs

import datetime
from enum import Enum
import json
import os
import pathlib
import shlex
import subprocess
import time
import re
import yaml


class DialogType(Enum):
    FILE = 0
    FOLDER = 1


def wivrn_nvidia_extension_problem():
    """WiVRn Flatpak only uses NVIDIA when its GL extension matches the host driver.

    A mismatch makes the server start on the Intel GPU. AMBF still renders on
    NVIDIA, the OpenXR submit then crashes, and the Quest stays blank.
    """
    version_file = pathlib.Path("/proc/driver/nvidia/version")
    if not version_file.is_file():
        return None
    match = re.search(r"\b(\d+\.\d+\.\d+)\b", version_file.read_text(errors="replace"))
    if not match:
        return None
    version = match.group(1)
    ext_id = "org.freedesktop.Platform.GL.nvidia-" + version.replace(".", "-")
    roots = (
        pathlib.Path("/var/lib/flatpak/runtime") / ext_id,
        pathlib.Path.home() / ".local/share/flatpak/runtime" / ext_id,
    )
    if any(path.exists() for path in roots):
        return None
    return (
        f"ERROR! WiVRn cannot use the NVIDIA GPU. Host driver is {version}, "
        f"but Flatpak runtime {ext_id} is not installed, so the server falls back "
        "to the Intel GPU, the sim crashes, and the Quest stays blank. "
        "Run this, then quit and reopen the WiVRn dashboard and reconnect the Quest:\n"
        f"  flatpak install -y flathub {ext_id}"
    )


ANATOMY_GROUPS = ["Patient cases", "Training anatomies", "Specimens and research volumes", "Tools"]


def anatomy_group(vinfo, yaml_data=None) -> str:
    """Section of the Launch tab's anatomy list: a volumeN entry's ``group:`` in gui_setup.yaml, else from its
    name and description (patient cases come from Add a volume / Review & edit: "tbone nnU-Net", "MRI", ...)."""
    for key, entry in (yaml_data or {}).items():
        if isinstance(entry, dict) and entry.get("group") and str(entry.get("adf_path", "")).endswith(
                pathlib.Path(str(vinfo.adf_path)).name):
            return entry["group"]
    name, desc = (vinfo.name or "").lower(), (vinfo.description or "").lower()
    adf = pathlib.Path(str(vinfo.adf_path)).name.lower()
    if "gaze" in adf or "marker" in name:
        return "Tools"
    if re.match(r"anatomy [a-z0-9]+$", name):
        return "Training anatomies"
    if any(w in desc for w in ("tbone nnu-net", "schwannoma", "from mri", "built from mri", "segmented from ct")):
        return "Patient cases"
    return "Specimens and research volumes"


def read_adf_laterality(adf_path):
    """Read laterality from anatomy ADF if present."""
    try:
        with open(adf_path, "r") as f:
            data = yaml.safe_load(f)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    # Prefer explicit key on volume block(s).
    for key, val in data.items():
        if isinstance(val, dict) and "laterality" in val:
            lat = str(val["laterality"]).strip().lower()
            if lat in ("left", "right"):
                return lat
    if "laterality" in data:
        lat = str(data["laterality"]).strip().lower()
        if lat in ("left", "right"):
            return lat
    return None


def canonical_views_path():
    return pathlib.Path(__file__).resolve().parent / ".." / ".." / "ADF" / "world" / "canonical_views.yaml"


def load_canonical_views():
    """Return list of dicts with id, label, laterality, valid from canonical_views.yaml."""
    path = canonical_views_path()
    try:
        with open(path, "r") as f:
            data = yaml.safe_load(f)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    views = data.get("views") or []
    out = []
    if not isinstance(views, list):
        return out
    for item in views:
        if not isinstance(item, dict):
            continue
        vid = str(item.get("id", "")).strip()
        if not vid:
            continue
        lat = str(item.get("laterality", "")).strip().lower()
        label = str(item.get("label", "")).strip() or vid
        out.append({
            "id": vid,
            "label": label,
            "laterality": lat,
            "valid": bool(item.get("valid", False)),
        })
    return out


# RTX view start-up status for the headset card (scripts/rtx_view/hud_overlay.py).
RTX_LOADING_PATH = pathlib.Path("/tmp/fivrs-rtx/rtx_loading.json")

# The skull base viewer's look (~/vs-skullbase-pipeline/scripts/viewer_template.html): midnight slate, muted
# section titles, small rounded controls, one blue accent; the primary action (Start simulation) in the accent.
MIDNIGHT_OCEAN_STYLE = """
QWidget {
    background-color: #14181d;
    color: #dde3ea;
    font-family: "Inter", "Noto Sans", "Ubuntu", "DejaVu Sans", sans-serif;
    font-size: 14px;
}
QMainWindow, QDialog { background-color: #111418; }
QTabWidget::pane {
    border: 1px solid #2b323c;
    border-radius: 8px;
    background-color: #14181d;
    top: -1px;
}
QTabBar::tab {
    background-color: transparent;
    color: #8a96a6;
    padding: 9px 18px;
    border: none;
    border-bottom: 2px solid transparent;
    margin-right: 4px;
    font-size: 13px;
    letter-spacing: 0.5px;
}
QTabBar::tab:hover { color: #c9d3df; }
QTabBar::tab:selected {
    color: #dde3ea;
    border-bottom: 2px solid #6aa9ff;
}
QGroupBox {
    background-color: #181c22;
    border: 1px solid #2b323c;
    border-radius: 8px;
    margin-top: 18px;
    padding: 12px 10px 10px 10px;
    font-weight: normal;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #8a96a6;
    font-size: 12px;
    letter-spacing: 1px;
}
QLabel { background-color: transparent; color: #dde3ea; }
QScrollArea, QAbstractScrollArea {
    background-color: #14181d;
    border: none;
}
QScrollBar:vertical, QScrollBar:horizontal { background: #14181d; border: none; width: 10px; height: 10px; }
QScrollBar::handle { background: #2b323c; border-radius: 5px; min-height: 24px; min-width: 24px; }
QScrollBar::handle:hover { background: #3a4350; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QRadioButton, QCheckBox {
    background-color: transparent;
    color: #dde3ea;
    spacing: 8px;
}
QRadioButton::indicator, QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #3a4350;
    background-color: #0f1216;
}
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QRadioButton::indicator:checked, QCheckBox::indicator:checked {
    background-color: #6aa9ff;
    border-color: #6aa9ff;
}
QRadioButton:disabled, QCheckBox:disabled, QLabel:disabled { color: #5c6673; }
QCheckBox[loggingActive="true"] { color: #ff8a8a; font-weight: bold; }
QCheckBox[loggingActive="true"]::indicator:checked { background-color: #e05555; border-color: #e05555; }
QComboBox, QTextEdit, QPlainTextEdit, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #0f1216;
    color: #dde3ea;
    border: 1px solid #2b323c;
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: #2a4f86;
    min-height: 22px;
}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #3a4350; }
QComboBox:focus, QTextEdit:focus, QPlainTextEdit:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #6aa9ff;
}
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background-color: #181c22;
    color: #dde3ea;
    selection-background-color: #2a4f86;
    border: 1px solid #2b323c;
    outline: none;
}
QPushButton {
    background-color: #2b323c;
    color: #dde3ea;
    border: 1px solid #3a4350;
    border-radius: 5px;
    padding: 6px 14px;
    min-height: 22px;
}
QPushButton:hover { background-color: #3a4350; }
QPushButton:pressed { background-color: #232931; }
QPushButton:disabled { color: #5c6673; background-color: #1e232a; border-color: #2b323c; }
QPushButton#button_start_simulation {
    background-color: #2a4f86;
    border: 1px solid #3d6db3;
    font-size: 20px;
    font-weight: bold;
    min-height: 64px;
    border-radius: 8px;
}
QPushButton#button_start_simulation:hover { background-color: #335d9c; }
QPushButton#button_start_simulation[simRunning="true"] { background-color: #8a2f2f; border-color: #c45c5c; }
QPushButton#button_start_simulation[simRunning="true"]:hover { background-color: #a03838; }
QProgressBar {
    background-color: #0f1216;
    border: 1px solid #2b323c;
    border-radius: 5px;
    text-align: center;
    color: #dde3ea;
    min-height: 18px;
}
QProgressBar::chunk { background-color: #2a4f86; border-radius: 4px; }
QSlider::groove:horizontal { height: 4px; background: #2b323c; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #6aa9ff; border-radius: 2px; }
QSlider::handle:horizontal { background: #dde3ea; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QTableWidget, QTableView, QListWidget, QTreeWidget {
    background-color: #0f1216;
    alternate-background-color: #14181d;
    gridline-color: #222830;
    border: 1px solid #2b323c;
    border-radius: 5px;
    selection-background-color: #2a4f86;
}
QTableView::indicator, QListView::indicator {
    width: 14px; height: 14px; border: 1px solid #4a5563; border-radius: 3px; background-color: #0f1216;
}
QTableView::indicator:checked, QListView::indicator:checked { background-color: #6aa9ff; border-color: #6aa9ff; }
QHeaderView::section {
    background-color: #181c22;
    color: #8a96a6;
    border: none;
    border-bottom: 1px solid #2b323c;
    padding: 5px 6px;
    font-size: 12px;
}
QToolTip { background-color: #181c22; color: #dde3ea; border: 1px solid #3a4350; padding: 5px; }
QMessageBox, QInputDialog { background-color: #181c22; color: #dde3ea; }
QMenu { background-color: #181c22; border: 1px solid #2b323c; }
QMenu::item:selected { background-color: #2a4f86; }
"""


class Ui(QtWidgets.QWidget):
    def __init__(self):
        super(Ui, self).__init__()
        uic.loadUi("layout.ui", self)
        self.setWindowTitle("FIVRS")
        self.setStyleSheet(MIDNIGHT_OCEAN_STYLE)

        self.gui_configuration = GUIConfiguration("gui_setup.yaml")
        self.study_manager = StudyManager(
            self.gui_configuration.ambf_executable.get(),
            self.gui_configuration.pupil_executable.get(),
            self.gui_configuration.recording_script.get(),
        )
        self.profile_store = UserProfileStore()
        self.active_volume_adf = ""
        self.active_volume_name = ""
        self.active_volume_info = None
        self.record_options = RecordOptions()
        self._loading_profile = False
        self._updating_log_checkbox = False

        # --- Anatomy list + preview ---
        self.scroll_area = self.findChild(QtWidgets.QScrollArea, "scrollArea")
        self.label_preview_icon = self.findChild(QtWidgets.QLabel, "label_preview_icon")
        self.label_preview_description = self.findChild(QtWidgets.QLabel, "label_preview_description")
        self.label_preview_laterality = self.findChild(QtWidgets.QLabel, "label_preview_laterality")
        self.combo_canonical_view = self.findChild(QtWidgets.QComboBox, "combo_canonical_view")
        self._canonical_views = load_canonical_views()

        self.anatomy_button_group = QButtonGroup(self)
        anatomy_container = QtWidgets.QWidget()
        anatomy_layout = QVBoxLayout(anatomy_container)
        anatomy_layout.setAlignment(Qt.AlignTop)
        self.anatomy_layout = anatomy_layout
        self.anatomy_groups = {}   # group name -> its layout, in ANATOMY_GROUPS order
        for i, vinfo in enumerate(self.gui_configuration.volumes_info):
            radio = self._add_anatomy_radio(vinfo)
            if i == 0:
                radio.setChecked(True)
        anatomy_layout.addStretch(1)
        self.scroll_area.setWidget(anatomy_container)
        self.scroll_area.setWidgetResizable(True)
        # Rename the selected anatomy (also on right-click). Saved in gui_setup.yaml.
        self.button_rename_anatomy = QtWidgets.QPushButton("Rename anatomy...")
        self.button_rename_anatomy.setToolTip("Change the selected anatomy's name in this list (gui_setup.yaml).")
        self.button_rename_anatomy.clicked.connect(lambda: self.rename_anatomy())
        list_layout = self.findChild(QtWidgets.QVBoxLayout, "anatomyListLayout")
        if list_layout is not None:
            list_layout.addWidget(self.button_rename_anatomy)
        # Saved Views: re-read canonical_views.yaml whenever the list is opened, so a view
        # just saved in the tuner or the pause menu is there without restarting the launcher.
        if self.combo_canonical_view is not None:
            self.combo_canonical_view.installEventFilter(self)

        # --- Burr radios ---
        self.radio_burr_1 = self.findChild(QtWidgets.QRadioButton, "radio_burr_1")
        self.radio_burr_2 = self.findChild(QtWidgets.QRadioButton, "radio_burr_2")
        self.radio_burr_4 = self.findChild(QtWidgets.QRadioButton, "radio_burr_4")
        self.radio_burr_6 = self.findChild(QtWidgets.QRadioButton, "radio_burr_6")
        self.burr_button_group = QButtonGroup(self)
        for btn in (self.radio_burr_1, self.radio_burr_2, self.radio_burr_4, self.radio_burr_6):
            self.burr_button_group.addButton(btn)
        self.radio_burr_1.burr_mm = 1
        self.radio_burr_2.burr_mm = 2
        self.radio_burr_4.burr_mm = 4
        self.radio_burr_6.burr_mm = 6
        self.set_starting_burr_mm(DEFAULT_BURR_MM)

        # --- Profiles ---
        self.combo_user_profile = self.findChild(QtWidgets.QComboBox, "combo_user_profile")
        self.button_new_profile = self.findChild(QtWidgets.QPushButton, "button_new_profile")
        self.button_save_profile = self.findChild(QtWidgets.QPushButton, "button_save_profile")
        self.button_new_profile.clicked.connect(self.pressed_new_profile)
        self.button_save_profile.clicked.connect(self.pressed_save_profile)
        self.combo_user_profile.currentIndexChanged.connect(self.profile_selection_changed)
        self.reload_profiles_combo()

        # --- Launch / recording ---
        self.button_start_simulation = self.findChild(QtWidgets.QPushButton, "button_start_simulation")
        self.button_start_simulation.setProperty("simRunning", False)
        self.button_start_simulation.clicked.connect(self.pressed_start_simulation)

        self.check_stream_stereo = self.findChild(QtWidgets.QCheckBox, "check_stream_stereo")
        self.check_stream_depth = self.findChild(QtWidgets.QCheckBox, "check_stream_depth")
        self.check_openvr_hmd = self.findChild(QtWidgets.QCheckBox, "check_openvr_hmd")
        self.check_openxr_eyepiece = self.findChild(QtWidgets.QCheckBox, "check_openxr_eyepiece")
        self.check_rtx_view = self.findChild(QtWidgets.QCheckBox, "check_rtx_view")
        self.check_video_record = self.findChild(QtWidgets.QCheckBox, "check_video_record")
        self.check_pupil_capture = self.findChild(QtWidgets.QCheckBox, "check_pupil_capture")
        self.check_pupil_capture.toggled.connect(self.pupil_capture_toggled)

        self.check_log_study_data = self.findChild(QtWidgets.QCheckBox, "check_log_study_data")
        self.check_log_study_data.setProperty("loggingActive", False)
        self.check_log_study_data.toggled.connect(self.log_study_data_toggled)

        # --- Advanced controls ---
        self.button_reset_drill = self.findChild(QtWidgets.QPushButton, "button_reset_drill")
        self.button_reset_drill.clicked.connect(self.study_manager.reset_drill)
        self.button_reset_volume = self.findChild(QtWidgets.QPushButton, "button_reset_volume")
        self.button_reset_volume.clicked.connect(self.study_manager.reset_volume)
        self.button_toggle_shadows = self.findChild(QtWidgets.QPushButton, "button_toggle_shadows")
        self.button_toggle_shadows.clicked.connect(self.study_manager.toggle_shadows)
        self.button_toggle_vol_smooth = self.findChild(QtWidgets.QPushButton, "button_toggle_vol_smooth")
        self.button_toggle_vol_smooth.clicked.connect(self.study_manager.toggle_volume_smoothening)
        self._build_sim_options_group()
        self._build_haptic_monitor_group()
        self._build_haptics_preset_group()

        self.textEdit_info = self.findChild(QtWidgets.QPlainTextEdit, "textEdit_info")
        self.textEdit_debug = self.findChild(QtWidgets.QPlainTextEdit, "textEdit_debug")

        self.gui_param_dialogs = {}
        self.connect_gui_param_to_dialog(
            "ambf_executable", self.gui_configuration.ambf_executable.get_id(), DialogType.FILE
        )
        self.connect_gui_param_to_dialog(
            "pupil_capture_executable", self.gui_configuration.pupil_executable.get_id(), DialogType.FILE
        )
        self.connect_gui_param_to_dialog(
            "launch_file", self.gui_configuration.launch_file.get_id(), DialogType.FILE
        )
        self.connect_gui_param_to_dialog(
            "recording_script_executable", self.gui_configuration.recording_script.get_id(), DialogType.FILE
        )
        self.connect_gui_param_to_dialog(
            "recording_base_path", self.gui_configuration.recording_base_path.get_id(), DialogType.FOLDER
        )
        self.connect_gui_param_to_dialog(
            "footpedal_device", self.gui_configuration.footpedal_device.get_id(), DialogType.FILE
        )

        self.button_save_configuration = self.findChild(QtWidgets.QPushButton, "pushButton_save_configuration")
        self.button_save_configuration.clicked.connect(self.save_configuration)
        self.button_reload_configuration = self.findChild(QtWidgets.QPushButton, "pushButton_reload_configuration")
        self.button_reload_configuration.clicked.connect(self.reload_configuration)

        self._recording_study = False
        self._ambf_process = QProcess()
        self._rtx_process = QProcess()
        self._fluid_process = QProcess()
        self._rtx_splash = None
        self._rtx_log_file = None
        self._raise_rtx_tries = 0
        # While the RTX view loads, the AMBF window is kept minimized; the
        # loading window and then the RTX window are what the user sees.
        self._ambf_minimize_timer = QTimer(self)
        self._ambf_minimize_timer.setInterval(500)
        self._ambf_minimize_timer.timeout.connect(self._minimize_ambf_window)
        self._ambf_minimize_until = 0.0
        self._rtx_process.readyReadStandardOutput.connect(self._rtx_output)
        self._rtx_process.finished.connect(self._rtx_finished)
        self._fluid_process.readyReadStandardOutput.connect(self._fluid_output)
        self._fluid_process.finished.connect(self._fluid_finished)
        self._ambf_process.readyReadStandardOutput.connect(self.handle_stdout)
        self._ambf_process.readyReadStandardError.connect(self.handle_stderr)
        self._ambf_process.finished.connect(self._simulation_closed)
        self._ambf_process.errorOccurred.connect(self._ambf_process_error)
        self._pupil_process = QProcess()
        self._recording_process = QProcess()
        self._current_args = []

        # Study tab: tutorial + timed trial for the resident study (study_mode.py).
        self.study_mode = None
        # The Expert drilling tab's launch settings, while (and after) it starts the simulator.
        self.expert_launch = None
        self.study_panel = study_mode.StudyPanel(self)
        # Graphics study: tutorial, then the same task with two renderers, NASA-TLX after each.
        self.graphics_panel = graphics_study_mode.GraphicsStudyPanel(self)
        tabs = self.findChild(QtWidgets.QTabWidget, "tabWidget")
        if tabs is not None:
            # One "Study" tab: pick the study at the top, its own panel below (study_chooser.py).
            self.study_chooser = study_chooser.StudyChooser(
                self, self.study_panel, self.graphics_panel,
                choice=self.gui_configuration.yaml_data.get(study_chooser.SETTING, "resident"),
                save=lambda key: self.gui_configuration.save_value(study_chooser.SETTING, key))
            tabs.addTab(self.study_chooser, "Study")

        # "Add a volume": DICOM -> CT segmentation -> new anatomy, with the optional MRI step
        # (registration to the CT, tumor) and Publish to Skull Base Viewer (add_volume_tab.py).
        if tabs is not None:
            self.add_volume_panel = add_volume_tab.AddVolumePanel(
                self, self.gui_configuration.yaml_data.get("tbone_seg_dir") or None,
                slicer_path=self.gui_configuration.yaml_data.get(register_mri_tab.SLICER_SETTING) or None,
                save=self.gui_configuration.save_value,
                tumor_python=self.gui_configuration.yaml_data.get("nninteractive_python") or None)
            tabs.addTab(self.add_volume_panel, "Add a volume")
            self.register_mri_panel = self.add_volume_panel.mri_panel  # the MRI step (no tab of its own)
            # "Review & edit": check a segmentation on its scans, then publish it (edit_volume_tab.py).
            self.edit_volume_panel = edit_volume_tab.EditVolumePanel(self)
            tabs.addTab(self.edit_volume_panel, "Review && edit")
            # "UR5": recorded expert drillings of the cadaveric specimens, for the robot policy.
            self.expert_panel = expert_drilling_tab.ExpertDrillingPanel(
                self, save=self.gui_configuration.save_value)
            tabs.addTab(self.expert_panel, "UR5")
            # "Review": any recorded session: video, curves, 3D. Loads when first opened.
            self.review_panel = review_tab.ReviewPanel(self)
            tabs.addTab(self.review_panel, "Recordings")
            # Workflow order: launch, make a case, check it, then the studies, recordings, research tools,
            # settings last. Tabs are found by their widget (layout.ui defines Launch and Advanced).
            order = [self.findChild(QtWidgets.QWidget, "tab_main"), self.add_volume_panel, self.edit_volume_panel,
                     self.study_chooser, self.review_panel, self.expert_panel]
            tabs.setTabText(tabs.indexOf(order[0]), "Launch")
            for target, widget in enumerate(w for w in order if w is not None and tabs.indexOf(w) >= 0):
                tabs.tabBar().moveTab(tabs.indexOf(widget), target)
            tabs.setCurrentIndex(0)
        # Launch tab's "Generate reviewable session" box.
        self.reviewable = reviewable_session.ReviewableSession(self)

        # Every tab scrolls, so the window fits any screen. Start Simulation stays visible.
        if tabs is not None:
            scrollable_tabs.make_tabs_scrollable(
                tabs, {self.findChild(QtWidgets.QWidget, "tab_main"): [self.button_start_simulation]})

        # Pops up while the participant's pause menu is open (proctor_pause.py).
        self.proctor_pause = proctor_pause.ProctorPauseWindow(self)

        self.place_on_pc_monitor(0)
        self.show()

    def eventFilter(self, obj, event):
        if (obj is self.combo_canonical_view
                and event.type() in (QEvent.MouseButtonPress, QEvent.KeyPress)):
            self.refresh_canonical_view_combo(read_adf_laterality(self.active_volume_adf)
                                              if getattr(self, "active_volume_adf", None) else None)
        return super().eventFilter(obj, event)

    def rename_anatomy(self, radio=None):
        radio = radio or self.anatomy_button_group.checkedButton()
        if radio is None:
            self.print_info("Select an anatomy to rename.")
            return
        name, ok = QInputDialog.getText(self, "Rename anatomy", "New name:", text=radio.volume_name)
        name = name.strip()
        if not ok or not name or name == radio.volume_name:
            return
        if any(b.volume_name == name for b in self.anatomy_button_group.buttons() if b is not radio):
            QMessageBox.warning(self, "Rename anatomy", f"There is already an anatomy called {name}.")
            return
        key = add_volume_tab.rename_volume(self.gui_configuration.yaml_file_path, radio.volume_adf, name)
        if key is None:
            self.print_info(f"ERROR! {radio.volume_adf} is not in gui_setup.yaml; not renamed.")
            return
        old = radio.volume_name
        self.gui_configuration.yaml_data.setdefault(key, {})["name"] = name
        radio.setText(name)
        radio.volume_name = name
        radio.volume_info.name = name
        if radio.isChecked():
            self.active_volume_name = name
        self.print_info(f"Renamed anatomy {old} to {name}.")

    def _anatomy_group_layout(self, group):
        """The list section for a group (header + its radios), created in ANATOMY_GROUPS order."""
        if group in self.anatomy_groups:
            return self.anatomy_groups[group]
        header = QtWidgets.QLabel(group.upper())
        header.setStyleSheet("color: #8a96a6; font-size: 11px; letter-spacing: 1px; padding: 10px 0 2px 2px;")
        box = QtWidgets.QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(2)
        rank = ANATOMY_GROUPS.index(group) if group in ANATOMY_GROUPS else len(ANATOMY_GROUPS)
        # insert before the first section that comes later in the order (else before the stretch at the end)
        position = self.anatomy_layout.count()
        if position and self.anatomy_layout.itemAt(position - 1).spacerItem() is not None:
            position -= 1
        for name, (lay, head, r) in sorted(self.anatomy_groups.items(), key=lambda kv: kv[1][2]):
            if r > rank:
                position = self.anatomy_layout.indexOf(head)
                break
        self.anatomy_layout.insertWidget(position, header)
        self.anatomy_layout.insertWidget(position + 1, box)
        self.anatomy_groups[group] = (layout, header, rank)
        return self.anatomy_groups[group]

    def _add_anatomy_radio(self, vinfo):
        radio = QtWidgets.QRadioButton(vinfo.name)
        if vinfo.description:
            radio.setToolTip(vinfo.description)
        radio.setContextMenuPolicy(Qt.CustomContextMenu)
        radio.customContextMenuRequested.connect(lambda pos, r=radio: self._anatomy_menu(r, pos))
        radio.volume_name = vinfo.name
        radio.volume_adf = str(vinfo.adf_path)
        radio.volume_info = vinfo
        radio.toggled.connect(self.radio_button_volume_selection)
        self.anatomy_button_group.addButton(radio)
        self._anatomy_group_layout(anatomy_group(vinfo, self.gui_configuration.yaml_data))[0].addWidget(radio)
        return radio

    def open_review(self, case):
        """Show a prepared case in the Review & edit tab."""
        panel = getattr(self, "edit_volume_panel", None)
        if panel is None:
            return
        panel.refresh_cases()
        panel.open_case(case)
        tabs = self.findChild(QtWidgets.QTabWidget, "tabWidget")
        if tabs is not None:
            for index in range(tabs.count()):
                widget = tabs.widget(index)
                if widget is panel or (hasattr(widget, "widget") and widget.widget() is panel):
                    tabs.setCurrentIndex(index)

    def add_volume(self, name, adf_path, icon_path, description=""):
        """A volume made in the "Add a volume" tab: list it (or update it) and select it."""
        adf_path = pathlib.Path(adf_path).resolve()
        for radio in self.anatomy_button_group.buttons():
            if pathlib.Path(radio.volume_adf).resolve() == adf_path:
                radio.setText(name)
                radio.volume_name = name
                radio.volume_info = gui_setup.VolumeInfo(name, adf_path, pathlib.Path(icon_path), description)
                break
        else:
            vinfo = gui_setup.VolumeInfo(name, adf_path, pathlib.Path(icon_path), description)
            self.gui_configuration.volumes_info.append(vinfo)
            radio = self._add_anatomy_radio(vinfo)
        radio.setChecked(True)
        self.radio_button_volume_selection_for(radio)
        self.print_info(f"Added volume {name}; selected it on the Launch tab.")

    def start_simulation_on_selected_volume(self):
        """From the "Add a volume" tab: start the simulator on the volume just added, with the
        Launch tab's settings. Returns a line for the tab's log."""
        if self._ambf_process.state() != QProcess.NotRunning:
            return "The simulator is already running; close it and press Start simulation to drill the new volume."
        if self.study_mode:
            return "A study is in progress; the simulator was not started."
        tabs = self.findChild(QtWidgets.QTabWidget, "tabWidget")
        if tabs is not None:
            tabs.setCurrentIndex(0)
        self.pressed_start_simulation()
        return f"Starting the simulator on {self.active_volume_name}."

    def _anatomy_menu(self, radio, pos):
        menu = QtWidgets.QMenu(self)
        menu.addAction("Rename...", lambda: self.rename_anatomy(radio))
        menu.exec_(radio.mapToGlobal(pos))

    def radio_button_volume_selection_for(self, radio):
        self.active_volume_adf = radio.volume_adf
        self.active_volume_name = radio.volume_name
        self.active_volume_info = radio.volume_info
        self.update_preview(self.active_volume_info)

    def place_on_pc_monitor(self, screen_index=0):
        """Move the study GUI onto a normal PC monitor, not the VR headset display."""
        screens = QtWidgets.QApplication.screens()
        if not screens:
            return
        idx = min(max(screen_index, 0), len(screens) - 1)
        geo = screens[idx].availableGeometry()
        x, y, width, height = scrollable_tabs.fit_to_screen(geo)
        self.resize(width, height)
        self.move(x, y)
        print(
            f"Study GUI placed on screen {idx}: {screens[idx].name()} "
            f"at ({x}, {y}) within {geo.width()}x{geo.height()}"
        )

    # ---- Profiles ----
    def reload_profiles_combo(self, select_name=None):
        self._loading_profile = True
        self.combo_user_profile.clear()
        self.combo_user_profile.addItem("(select user)", None)
        profiles = self.profile_store.list_profiles()
        selected_idx = 0
        for i, profile in enumerate(profiles, start=1):
            self.combo_user_profile.addItem(profile.name, profile)
            if select_name and profile.name == select_name:
                selected_idx = i
        self.combo_user_profile.setCurrentIndex(selected_idx)
        self._loading_profile = False
        if selected_idx > 0:
            self.profile_selection_changed(selected_idx)

    def current_profile(self):
        return self.combo_user_profile.currentData()

    def active_participant_name(self):
        profile = self.current_profile()
        return profile.name.strip() if profile else ""

    def profile_selection_changed(self, index):
        if self._loading_profile:
            return
        profile = self.combo_user_profile.itemData(index)
        if profile is None:
            return
        self.set_starting_burr_mm(profile.starting_burr_mm)
        self.print_info(f"Loaded profile '{profile.name}' (burr {profile.starting_burr_mm} mm)")

    def pressed_new_profile(self):
        name, ok = QInputDialog.getText(self, "New User Profile", "Participant / user name:")
        if not ok or not name.strip():
            return
        try:
            profile = self.profile_store.create(name.strip(), self.get_starting_burr_mm())
        except Exception as exc:
            QMessageBox.warning(self, "Profile Error", str(exc))
            return
        self.reload_profiles_combo(select_name=profile.name)
        self.print_info(f"Created profile '{profile.name}'")

    def pressed_save_profile(self):
        profile = self.current_profile()
        if profile is None:
            self.print_info("ERROR! Select or create a user profile first")
            return
        profile.starting_burr_mm = self.get_starting_burr_mm()
        self.profile_store.save(profile)
        self.print_info(
            f"Saved profile '{profile.name}' (burr {profile.starting_burr_mm} mm)"
        )

    # ---- Burr ----
    def set_starting_burr_mm(self, mm):
        if mm not in VALID_BURR_SIZES:
            mm = DEFAULT_BURR_MM
        for btn in (self.radio_burr_1, self.radio_burr_2, self.radio_burr_4, self.radio_burr_6):
            if btn.burr_mm == mm:
                btn.setChecked(True)
                return

    def get_starting_burr_mm(self):
        for btn in (self.radio_burr_1, self.radio_burr_2, self.radio_burr_4, self.radio_burr_6):
            if btn.isChecked():
                return btn.burr_mm
        return DEFAULT_BURR_MM

    # ---- Config dialogs ----
    def connect_gui_param_to_dialog(self, name, param_id, dialog_type: DialogType):
        exec_file_text_edit = self.findChild(QtWidgets.QTextEdit, "textEdit_" + name)
        exec_file_btn = self.findChild(QtWidgets.QPushButton, "pushButton_" + name)
        if dialog_type == DialogType.FILE:
            exec_file_btn.clicked.connect(lambda: self.file_dialog(exec_file_text_edit, param_id))
        elif dialog_type == DialogType.FOLDER:
            exec_file_btn.clicked.connect(lambda: self.folder_dialog(exec_file_text_edit, param_id))

        exec_file_text_edit.setText(self.gui_configuration.params[param_id].get_as_str())
        self.gui_param_dialogs[param_id] = exec_file_text_edit
        return exec_file_text_edit

    def file_dialog(self, text_edit, param_id):
        file, check = QFileDialog.getOpenFileName(
            None,
            "QFileDialog.getOpenFileName()",
            "",
            "All Files (*);;Python Files (*.py);;Text Files (*.txt)",
        )
        if check:
            self.gui_configuration.params[param_id].set(file)
            text_edit.setText(file)

    def folder_dialog(self, text_edit, param_id):
        folder = QFileDialog.getExistingDirectory(None, "QFileDialog.getExistingDirectory()", "")
        self.gui_configuration.params[param_id].set(folder)
        text_edit.setText(folder)

    def _build_sim_options_group(self):
        """Render preset, RTX quality, irrigation, dust, and suction. Read at launch; Save Configuration keeps them."""
        box = QtWidgets.QGroupBox("Rendering / Instruments", self)
        grid = QtWidgets.QGridLayout(box)

        def combo(items, tip):
            widget = QtWidgets.QComboBox(box)
            for value, label in items:
                widget.addItem(label, value)
            widget.setToolTip(tip)
            return widget

        self.combo_render_preset = combo(
            (("fastest", "Fastest"), ("balanced", "Balanced"), ("beautiful", "Most beautiful"), ("custom", "Custom")),
            "Sets the options to the right. Changing any of them makes it Custom.",
        )
        self.combo_dlss = combo(
            (("quality", "Quality"), ("balanced", "Balanced"), ("performance", "Performance"),
             ("ultra_performance", "Ultra performance")),
            "Lower levels path trace fewer pixels and upscale.",
        )
        self.combo_samples = combo(
            tuple((n, str(n)) for n in gui_setup.SAMPLE_CHOICES),
            "Path-tracing samples per pixel. More is less noisy and slower.",
        )
        self.combo_bounces = combo(
            tuple((n, "Tuner value" if n == 0 else str(n)) for n in gui_setup.BOUNCE_CHOICES),
            "Light bounces. Water refraction needs about 6-8; fewer is faster.",
        )
        self.check_irrigation = QtWidgets.QCheckBox("Irrigation", box)
        self.check_irrigation.setToolTip("Water film and jet in the RTX view. Off saves frame time.")
        self.check_bone_dust = QtWidgets.QCheckBox("Bone dust", box)
        self.check_bone_dust.setToolTip("Dust from drilling in the RTX view. Costs frame time while drilling.")
        self.check_suction = QtWidgets.QCheckBox("Suction (second Touch)", box)
        self.check_suction.setToolTip("Off: the second Touch is not used and the suction stays parked.")

        grid.addWidget(QtWidgets.QLabel("Preset:", box), 0, 0)
        grid.addWidget(self.combo_render_preset, 0, 1)
        grid.addWidget(QtWidgets.QLabel("RTX DLSS:", box), 0, 2)
        grid.addWidget(self.combo_dlss, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Samples / pixel:", box), 0, 4)
        grid.addWidget(self.combo_samples, 0, 5)
        grid.addWidget(QtWidgets.QLabel("Light bounces:", box), 0, 6)
        grid.addWidget(self.combo_bounces, 0, 7)
        grid.addWidget(self.check_irrigation, 1, 1)
        grid.addWidget(self.check_bone_dust, 1, 3)
        grid.addWidget(self.check_suction, 1, 5, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Applies at the next Start Simulation.", box), 2, 0, 1, 8)
        grid.setColumnStretch(8, 1)

        sim_box = self.findChild(QtWidgets.QGroupBox, "groupBox_sim_controls")
        layout = sim_box.parentWidget().layout()
        layout.insertWidget(layout.indexOf(sim_box) + 1, box)
        self._show_sim_options()
        self.combo_render_preset.currentIndexChanged.connect(self._render_preset_chosen)
        for widget in (self.combo_dlss, self.combo_samples, self.combo_bounces):
            widget.currentIndexChanged.connect(self._sim_options_changed)
        for widget in (self.check_irrigation, self.check_bone_dust, self.check_suction):
            widget.toggled.connect(self._sim_options_changed)

    def _build_haptic_monitor_group(self):
        """Haptic device box under Rendering / Instruments: opens the haptic monitor window
        (haptic_monitor_toggle.py). Saved as haptic_monitor in gui_setup.yaml."""
        self.haptic_monitor = haptic_monitor_toggle.HapticMonitorToggle(
            self.gui_configuration, print_info=self.print_info, parent=self)
        box = self.haptic_monitor.build_group(self)
        sim_box = self.findChild(QtWidgets.QGroupBox, "groupBox_sim_controls")
        layout = sim_box.parentWidget().layout()
        layout.insertWidget(layout.indexOf(sim_box) + 2, box)
        QTimer.singleShot(0, self.haptic_monitor.restore)

    def _build_haptics_preset_group(self):
        """Haptics box under the haptic device box (haptics_preset.py)."""
        self.haptics_preset = haptics_preset.HapticsPresetPicker(self.gui_configuration, print_info=self.print_info)
        box = self.haptics_preset.build_group(self)
        sim_box = self.findChild(QtWidgets.QGroupBox, "groupBox_sim_controls")
        layout = sim_box.parentWidget().layout()
        layout.insertWidget(layout.indexOf(sim_box) + 3, box)

    def _sim_option_widgets(self):
        return (self.combo_render_preset, self.combo_dlss, self.combo_samples, self.combo_bounces,
                self.check_irrigation, self.check_bone_dust, self.check_suction)

    def _show_sim_options(self):
        options = self.gui_configuration.sim_options
        for widget in self._sim_option_widgets():
            widget.blockSignals(True)
        for widget, key in ((self.combo_render_preset, "preset"), (self.combo_dlss, "dlss"),
                            (self.combo_samples, "samples"), (self.combo_bounces, "bounces")):
            widget.setCurrentIndex(max(0, widget.findData(options[key])))
        self.check_irrigation.setChecked(options["irrigation"])
        self.check_bone_dust.setChecked(options["bone_dust"])
        self.check_suction.setChecked(options["suction"])
        for widget in self._sim_option_widgets():
            widget.blockSignals(False)

    def _render_preset_chosen(self, *_):
        preset = self.combo_render_preset.currentData()
        if preset not in gui_setup.PRESETS:
            return
        self.gui_configuration.sim_options.update(gui_setup.PRESETS[preset], preset=preset)
        self._show_sim_options()

    def _sim_options_changed(self, *_):
        options = {
            "dlss": self.combo_dlss.currentData(),
            "samples": self.combo_samples.currentData(),
            "bounces": self.combo_bounces.currentData(),
            "irrigation": self.check_irrigation.isChecked(),
            "bone_dust": self.check_bone_dust.isChecked(),
            "suction": self.check_suction.isChecked(),
        }
        options["preset"] = gui_setup.matching_preset(options)
        self.gui_configuration.sim_options = options
        self.combo_render_preset.blockSignals(True)
        self.combo_render_preset.setCurrentIndex(self.combo_render_preset.findData(options["preset"]))
        self.combo_render_preset.blockSignals(False)

    def _launch_options(self):
        """Options for this launch: the Advanced tab's Rendering / Instruments settings as
        they are now. A study always runs without irrigation or suction, on DLSS ultra
        performance, whatever the tab shows; samples, bounces and bone dust follow the tab.
        It also reads the headset eyes back while the next frame renders (frame rate
        only; the image is the same)."""
        if self.expert_launch:
            return dict(self.expert_launch["options"])
        options = dict(self.gui_configuration.sim_options)
        if self.study_mode:
            options["irrigation"] = False
            options["suction"] = False
            options["dlss"] = "ultra_performance"
            options["eye_pipeline"] = True
            options["preset"] = gui_setup.matching_preset(options)
        reviewable = getattr(self, "reviewable", None)
        if reviewable is not None and reviewable.wanted() and self._reviewable_video() == "mono":
            options["record_hz"] = reviewable_session.VIDEO_HZ
            options["record_width"] = 1280
        return options

    def _reviewable_video(self) -> str:
        """Video of a reviewable Main session: the RTX window, or both headset eyes."""
        if not self.check_rtx_view.isChecked():
            return "none"
        return "stereo" if self.check_openxr_eyepiece.isChecked() else "mono"

    def study_render_settings(self) -> dict:
        """What a study launch renders with, for the session's metadata."""
        options = self._launch_options()
        return {key: options.get(key) for key in
                ("preset", "dlss", "samples", "bounces", "irrigation", "bone_dust", "suction")}

    def save_configuration(self):
        for param_id, text_edit in self.gui_param_dialogs.items():
            value = text_edit.toPlainText().strip()
            self.gui_configuration.params[param_id].set(value)
        self.gui_configuration.save()
        self.print_info("Configuration saved")

    def reload_configuration(self):
        print("Reloading Configuration")
        self.gui_configuration.reload()
        for k, v in self.gui_param_dialogs.items():
            v.setText(self.gui_configuration.params[k].get_as_str())
        self._show_sim_options()
        self.haptics_preset.refresh()

    # ---- Simulation launch ----
    def _launch_check(self, key, widget):
        """A Main-tab checkbox, or the Expert drilling tab's value for its launch."""
        if self.expert_launch:
            return bool(self.expert_launch["checks"].get(key))
        return bool(widget is not None and widget.isChecked())

    def start_expert_simulation(self, request):
        """Start the simulator with the Expert drilling tab's settings. The Launch tab's own
        anatomy and options are left as they are."""
        kept = (self.active_volume_adf, self.active_volume_name, self.active_volume_info)
        self.expert_launch = request
        self.active_volume_adf, self.active_volume_name, self.active_volume_info = (
            request["adf"], request["name"], request["info"])
        try:
            self.pressed_start_simulation()
        finally:
            self.active_volume_adf, self.active_volume_name, self.active_volume_info = kept
        if self._ambf_process.state() == QProcess.NotRunning:
            self.expert_launch = None

    def pressed_start_simulation(self):
        if self._ambf_process.state() != QProcess.Running:
            if not self.active_volume_adf:
                self.print_info("ERROR! Select an anatomy before starting")
                return
            self._current_args = []
            # Base: drills(0) + gaze_marker(7). World main_camera is the on-screen view.
            # OpenXR eyepiece (WiVRn) = ADF 15. Legacy OpenVR/SteamVR = ADF 14.
            use_openxr = self._launch_check("openxr", self.check_openxr_eyepiece)
            use_openvr = not use_openxr and self._launch_check("openvr", self.check_openvr_hmd)
            launch_file_adf_indices = "0,7"
            if use_openxr:
                launch_file_adf_indices = launch_file_adf_indices + ",15"
            elif use_openvr:
                launch_file_adf_indices = launch_file_adf_indices + ",14"
            use_hmd = use_openxr or use_openvr
            use_wivrn = use_openxr
            use_rtx = self._launch_check("rtx", self.check_rtx_view)
            # Graphics study arms (graphics_study_mode.py): "rtx", "chai" (today's CHAI3D
            # look) or "upstream" (AMBF's look before the FIVRS changes). The CHAI3D arms
            # keep the plugin's RTX bridge on (drill state, bone restore, study lock) with
            # no RTX window, and the headset shows AMBF's own microscope eyes.
            graphics = (self.study_mode or {}).get("graphics")
            chai_eyes = graphics in ("chai", "upstream")
            if chai_eyes:
                use_rtx = False
            volume_adf = self.active_volume_adf
            if graphics == "upstream":
                volume_adf = str(pathlib.Path(volume_adf).with_name(
                    pathlib.Path(volume_adf).stem + "_upstream_look.yaml"))
                if not pathlib.Path(volume_adf).is_file():
                    self.print_info(f"ERROR! Missing upstream-look volume {volume_adf}")
                    return
            # Which structures of this anatomy load (structure_picker.py). Studies and UR5
            # recordings always load the whole anatomy.
            self._launch_volume_adf = volume_adf
            if not self.study_mode and not self.expert_launch:
                try:
                    left_out = structure_picker.choose(self, volume_adf, self.active_volume_name)
                    if left_out is None:
                        return
                    if left_out:
                        self.print_info(f"Leaving out {len(left_out)} structure(s) of {self.active_volume_name}...")
                        QtWidgets.QApplication.processEvents()
                    volume_adf = str(structure_picker.loaded_adf(volume_adf, left_out))
                except Exception as error:  # never block a launch on the picker
                    self.print_info(f"Structure choice skipped ({error}); loading the whole anatomy.")
                self._launch_volume_adf = volume_adf
            # The stream cameras open hidden AMBF windows. On AMBF 3 those freeze
            # AMBF's event loop on its first frame, so nothing moves. The RTX view
            # and the headset do not use them.
            stream_depth = self._launch_check("stream_depth", self.check_stream_depth)
            stream_stereo = self._launch_check("stream_stereo", self.check_stream_stereo)
            streams = stream_depth or stream_stereo
            if streams and (use_hmd or use_rtx):
                self.print_info("Stream depth / stereo are skipped with the RTX view or headset.")
            if not (use_hmd or use_rtx) and stream_depth:
                launch_file_adf_indices = launch_file_adf_indices + ",4"
            if not (use_hmd or use_rtx) and stream_stereo:
                launch_file_adf_indices = launch_file_adf_indices + ",5"
            args = [
                "--launch_file",
                str(self.gui_configuration.launch_file.get()),
                "-l",
                launch_file_adf_indices,
                "-a",
                volume_adf,
                "--nt",
                "2",
                "--fp",
                str(self.gui_configuration.footpedal_device.get()),
                "--sb",
                str(self.expert_launch["burr"] if self.expert_launch else self.get_starting_burr_mm()),
                "--anatomy_adf",
                volume_adf,
                "--session_user",
                # Study mode shows the Study ID, never the name.
                (self.study_mode or {}).get("study_id") or (self.expert_launch or {}).get("user")
                or self.active_participant_name() or "(none)",
                "--session_anatomy",
                self.active_volume_name or "",
                "--startup_view",
                # The studies always start on their own view, whatever Main shows.
                (self.study_mode or {}).get("startup_view") or (self.expert_launch or {}).get("view")
                or self.selected_startup_view_id(),
            ]
            if use_rtx or chai_eyes:
                args.extend(["--rtx_view", "1"])
            self._current_args = args
            spacenav = getattr(self.gui_configuration, "spacenav_plugin", "") or ""
            if spacenav and pathlib.Path(spacenav).expanduser().exists():
                self.add_plugin(str(pathlib.Path(spacenav).expanduser().resolve()))
            if self._launch_check("video", self.check_video_record):
                # In-plugin VideoRecordingController handles recording; optional
                # external AMBF video plugin can still be attached if configured.
                ext_vid = getattr(self.gui_configuration, "external_video_recording_plugin", "") or ""
                if ext_vid and pathlib.Path(ext_vid).expanduser().exists():
                    self.add_plugin(str(pathlib.Path(ext_vid).expanduser().resolve()))
            if self._launch_check("pupil", self.check_pupil_capture) and self._pupil_process.state() != QProcess.Running:
                self.start_pupil_capture()
            print("--fp", str(self.gui_configuration.footpedal_device.get()))
            print(f"Starting simulation with arguments: {self._current_args}")
            # Ensure Geomagic/OpenHaptics env is present even if the GUI was
            # started without scripts/setup_haptic_env.sh.
            env = QProcessEnvironment.systemEnvironment()
            options = self._launch_options()
            if not options["suction"]:
                # Haptic device 1 drives the drill; the second Touch is not opened.
                env.insert("FIVRS_SUCTION_DEVICE", "0")
            if not options["irrigation"]:
                env.insert("FIVRS_IRRIGATION", "0")
            if not env.value("GTDD_HOME"):
                env.insert("GTDD_HOME", "/usr/share/3DSystems")
            if not env.value("OH_SDK_BASE"):
                env.insert("OH_SDK_BASE", "/opt/OpenHaptics/Developer/3.4-0")
            ld = env.value("LD_LIBRARY_PATH") or ""
            for p in ("/usr/local/lib", "/usr/lib"):
                if p not in ld.split(":"):
                    ld = f"{p}:{ld}" if ld else p
            # Rebuilt libhdPhantom (opens Phantom2) must win over /usr/local/lib.
            home_lib = str(pathlib.Path.home() / ".local" / "lib")
            if home_lib not in ld.split(":"):
                ld = f"{home_lib}:{ld}" if ld else home_lib
            env.insert("LD_LIBRARY_PATH", ld)
            # Studies and UR5 recordings always run on the stock forces.
            self.haptics_preset.prepare_launch(env, allowed=not self.study_mode and not self.expert_launch)
            # AMBF + VR on NVIDIA. Avoid PRIME offload when the desktop is
            # already driven by NVIDIA (causes see-through/frozen GL windows).
            if use_hmd:
                env.insert("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
                env.insert(
                    "VK_DRIVER_FILES",
                    "/usr/share/vulkan/icd.d/nvidia_icd.json",
                )
                env.remove("__NV_PRIME_RENDER_OFFLOAD")
                env.remove("__VK_LAYER_NV_optimus")
            if use_wivrn:
                gpu_problem = wivrn_nvidia_extension_problem()
                if gpu_problem:
                    self.print_info(gpu_problem)
                    return
                # Prefer active runtime written by WiVRn dashboard when connected.
                runtime = pathlib.Path.home() / ".config/openxr/1/active_runtime.json"
                if runtime.is_file():
                    env.insert("XR_RUNTIME_JSON", str(runtime.resolve()))
                else:
                    self.print_info(
                        "ERROR! No ~/.config/openxr/1/active_runtime.json — "
                        "start WiVRn and connect the Quest first"
                    )
                    return
                ipc = pathlib.Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "wivrn" / "comp_ipc"
                if not ipc.exists():
                    self.print_info(
                        f"WARNING! WiVRn IPC missing ({ipc}) — is the WiVRn server running?"
                    )
            # No headset text from an earlier run (a killed overlay leaves its file).
            pathlib.Path("/dev/shm/fivrs_hud_overlay").unlink(missing_ok=True)
            RTX_LOADING_PATH.unlink(missing_ok=True)
            if use_openxr and use_rtx:
                # The headset shows only the RTX view, never AMBF: in a study, the
                # RTX start-up card while it loads (_rtx_loading_update), else black.
                env.insert("AMBF_OPENXR_RTX", "only")
                pathlib.Path("/dev/shm/fivrs_rtx_eyes").unlink(missing_ok=True)
            if chai_eyes:
                env.insert("AMBF_OPENXR_RTX", "0")
                # --rtx_view 1 keeps the plugin's RTX bridge, which also hides AMBF's own
                # bone (the RTX window normally draws it). These arms show AMBF's bone.
                env.insert("FIVRS_AMBF_BONE", "1")
                if use_openxr:
                    env.insert("AMBF_OPENXR_CHAI_EYES", "1")
                if graphics == "upstream":
                    env.insert("FIVRS_LOOK", "upstream")
            # ADF paths in launch.yaml are relative to the repo root.
            repo_root = pathlib.Path(self.gui_configuration.launch_file.get()).expanduser().resolve().parent
            self._ambf_process.setWorkingDirectory(str(repo_root))
            self._ambf_process.setProcessEnvironment(env)
            if use_openxr:
                mode = "OpenXR eyepiece (WiVRn)"
            elif use_openvr:
                mode = "OpenVR legacy"
            else:
                mode = "desktop"
            ambf_bin = str(self.gui_configuration.ambf_executable.get())
            self.print_info(f"Starting AMBF [{mode}] cwd={repo_root} -l {launch_file_adf_indices}")
            if use_wivrn:
                self.print_info(
                    f"XR_RUNTIME_JSON={env.value('XR_RUNTIME_JSON') or '(unset)'} — "
                    "Quest WiVRn must show Connection ready before HMD can stream"
                )
            # AMBF's output also goes to a file, so a crash can be read after the window closes.
            self._ambf_log_path = pathlib.Path("/tmp/fivrs-rtx/ambf.log")
            self._ambf_log_path.parent.mkdir(parents=True, exist_ok=True)
            # The previous run's log is kept beside it, so a problem can still be
            # read after the simulator was reopened (2026-11-11).
            if self._ambf_log_path.exists():
                self._ambf_log_path.replace(self._ambf_log_path.with_name("ambf.prev.log"))
            self._ambf_log_path.write_text(f"{self.get_time_as_str()}AMBF [{mode}] {' '.join(self._current_args)}\n")
            # With the simulator closed the haptic monitor owns the Touch; free it first.
            self.haptic_monitor.release_for_simulator()
            self.reviewable.before_launch()  # the drill waits for the recorder
            self._ambf_process.start(ambf_bin, self._current_args)
            self._start_motor_check_watch()
            if use_rtx:
                # AMBF's window is left as it opens. Minimizing it before its first
                # frame stopped its graphics loop (no headset, no camera) until it
                # was restored (2026-11-08), so the minimize timer is not started.
                # With the OpenXR eyepiece, the headset shows the RTX view in stereo.
                self._start_rtx_view(repo_root, headset=use_openxr)
            if not self._ambf_process.waitForStarted(5000):
                self.print_info(f"ERROR! Failed to start AMBF: {ambf_bin}")
                self.reviewable.launch_failed()
                self._stop_rtx_process()
                self.button_start_simulation.setText("Start Simulation")
                self._set_sim_running_style(False)
                return
            if chai_eyes and use_openxr:
                self._start_hud_overlay(repo_root)
            elif use_rtx and use_openxr and self.study_mode:
                # Until the RTX view's first frame, the headset shows its start-up
                # card (stage and log) from the overlay; stopped once RTX is ready.
                self._rtx_loading_card = True
                self._start_hud_overlay(repo_root)
            if use_rtx and options["irrigation"]:
                self._start_fluid(repo_root)
            self.button_start_simulation.setText("Close Simulation")
            self._set_sim_running_style(True)
            self.reviewable.launched({
                "adf": volume_adf, "name": self.active_volume_name, "user": self.active_participant_name(),
                "laterality": read_adf_laterality(volume_adf), "burr": self.get_starting_burr_mm(),
                "view": self.selected_startup_view_id(), "rtx": use_rtx, "video": self._reviewable_video(),
                "options": options,
                "checks": {"openxr": use_openxr, "openvr": use_openvr, "rtx": use_rtx}})
        else:
            if self._recording_study:
                self.print_info("Must stop logging study data first!")
            elif self.reviewable.active():
                self.reviewable.end(close_after=True)
            else:
                self.close_simulation()

    def _start_hud_overlay(self, repo_root):
        """Study text for the headset when AMBF draws the eyes (scripts/rtx_view/hud_overlay.py)."""
        python = pathlib.Path(repo_root) / "middle_ear_newton" / ".venv" / "bin" / "python"
        script = pathlib.Path(repo_root) / "scripts" / "rtx_view" / "hud_overlay.py"
        if getattr(self, "_hud_process", None) is None:
            self._hud_process = QProcess(self)
            self._hud_process.setProcessChannelMode(QProcess.MergedChannels)
            self._hud_process.readyReadStandardOutput.connect(
                lambda: self.print_debug(bytes(self._hud_process.readAllStandardOutput()).decode(errors="replace")))
        if self._hud_process.state() != QProcess.NotRunning:
            return
        self._hud_process.start(str(python if python.is_file() else sys.executable), [str(script)])
        self.print_info("Headset study text started (AMBF eyes)")

    def _stop_hud_overlay(self):
        process = getattr(self, "_hud_process", None)
        if process is not None and process.state() != QProcess.NotRunning:
            process.terminate()
            if not process.waitForFinished(2000):
                process.kill()

    def _start_rtx_view(self, repo_root, headset=False):
        venv_python = pathlib.Path(repo_root) / "middle_ear_newton" / ".venv" / "bin" / "python"
        script = pathlib.Path(repo_root) / "scripts" / "rtx_view" / "fivrs_rtx_view.py"
        if not venv_python.is_file() or not script.is_file():
            self.print_info(
                "ERROR! RTX bone view needs middle_ear_newton/.venv (run: bash scripts/setup_rtx_env.sh) "
                "and scripts/rtx_view/fivrs_rtx_view.py"
            )
            return
        if self._rtx_process.state() != QProcess.NotRunning:
            # The view exits within 8 s of being asked; kill it if it has not.
            self._rtx_process.terminate()
            if not self._rtx_process.waitForFinished(9000):
                self._rtx_process.kill()
                self._rtx_process.waitForFinished(2000)
        log_dir = pathlib.Path("/tmp/fivrs-rtx")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "view.log"
        # One log per launch (the previous one is kept beside it), so an error from
        # an earlier run is never read as this run's.
        if log_file.exists():
            log_file.replace(log_dir / "view.prev.log")
        self._rtx_log_file = log_file
        self._rtx_loading = {"heading": "Initializing RTX View", "label": "Starting", "percent": 0, "lines": []}
        self._rtx_loading_logged = None
        self._rtx_loading_update()
        options = self._launch_options()
        command = (
            "set +u && "
            "source /opt/ros/jazzy/setup.bash && "
            "source \"$HOME/ros_ambf_ws/install/setup.bash\" && "
            "unset QT_PLUGIN_PATH QT_QPA_PLATFORM_PLUGIN_PATH "
            "QT_QPA_PLATFORMTHEME QTDIR __NV_PRIME_RENDER_OFFLOAD __VK_LAYER_NV_optimus && "
            "export DISPLAY=\"${DISPLAY:-:1}\" && "
            "export PYTHONUNBUFFERED=1 && "
            "export __GLX_VENDOR_LIBRARY_NAME=\"${__GLX_VENDOR_LIBRARY_NAME:-nvidia}\" && "
            "export VK_DRIVER_FILES=\"${VK_DRIVER_FILES:-/usr/share/vulkan/icd.d/nvidia_icd.json}\" && "
            + ("export FIVRS_IRRIGATION=0 && " if not options["irrigation"] else "")
            + ("export FIVRS_SUCTION_DEVICE=0 && " if not options["suction"] else "")
            + f"export FIVRS_DLSS={shlex.quote(options['dlss'])} && "
            + f"export FIVRS_SPP={int(options['samples'])} && "
            + (f"export FIVRS_MAX_BOUNCES={int(options['bounces'])} && " if options["bounces"] else "")
            + f"export FIVRS_BONE_DUST={1 if options['bone_dust'] else 0} && "
            + ("export FIVRS_BLOOM=0 && " if options.get("bloom") is False else "")
            + (f"export FIVRS_EXPOSURE={float(options['exposure']):.2f} && " if options.get("exposure") else "")
            + ("export FIVRS_EYE_PIPELINE=1 && " if options.get("eye_pipeline") else "")
            + (f"export FIVRS_RECORD_HZ={int(options['record_hz'])} FIVRS_RECORD_WIDTH={int(options['record_width'])} && "
               if options.get("record_hz") else "")
            + f"exec \"{venv_python}\" \"{script}\" --anatomy-adf \"{getattr(self, '_launch_volume_adf', None) or self.active_volume_adf}\""
            + (" --headset" if headset else "")
            + (" --no-stream" if self.study_mode else "")
            # Study without the headset (development): the study text goes in this window.
            + (" --desktop-hud" if self.study_mode and not headset else "")
        )
        self._show_rtx_splash()
        self._rtx_process.setWorkingDirectory(str(repo_root))
        self._rtx_process.setProcessChannelMode(QProcess.MergedChannels)
        self._rtx_process.start("bash", ["-lc", command])
        if not self._rtx_process.waitForStarted(5000):
            self._close_rtx_splash()
            self.print_info(f"ERROR! RTX bone view did not start: {self._rtx_process.errorString()}")
            return
        self.print_info("Starting RTX bone view")

    def _show_rtx_splash(self):
        rtx_dir = str(pathlib.Path(__file__).resolve().parent.parent / "rtx_view")
        if rtx_dir not in sys.path:
            sys.path.insert(0, rtx_dir)
        import rtx_splash

        self._close_rtx_splash()
        heading = "Initializing RTX View"
        if self.active_volume_name:
            heading = f"Initializing RTX View — {self.active_volume_name}"
        splash = rtx_splash.Splash(QtWidgets, heading, parent=self, cancelable=False)
        splash.show()
        self._rtx_splash = splash

    def _close_rtx_splash(self):
        splash = self._rtx_splash
        self._rtx_splash = None
        if splash is not None:
            splash.close()
            # Keep catching a late AMBF window for a few seconds, then leave it be
            # so it can be restored by hand.
            if self._ambf_minimize_timer.isActive():
                self._ambf_minimize_until = time.monotonic() + 5.0

    def _raise_rtx_window(self):
        """Activate the RTX window once it is ready. Retries for a few seconds while it maps."""
        if self._rtx_process.state() == QProcess.NotRunning or self._raise_rtx_tries <= 0:
            return
        self._raise_rtx_tries -= 1
        try:
            found = subprocess.run(
                ["xdotool", "search", "--onlyvisible", "--name", "^(FIVRS RTX|Newton RTX Viewer)"],
                capture_output=True, text=True, timeout=1.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return  # no xdotool: the window can still be picked from the dock
        windows = found.stdout.split()
        if not windows:
            QTimer.singleShot(500, self._raise_rtx_window)
            return
        try:
            subprocess.run(["xdotool", "windowactivate", windows[-1]], capture_output=True, timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def _minimize_ambf_window(self):
        if self._ambf_process.state() == QProcess.NotRunning or (
            self._ambf_minimize_until and time.monotonic() > self._ambf_minimize_until
        ):
            self._ambf_minimize_timer.stop()
            return
        pid = int(self._ambf_process.processId() or 0)
        if pid <= 0:
            return
        try:
            found = subprocess.run(["xdotool", "search", "--onlyvisible", "--pid", str(pid)],
                                   capture_output=True, text=True, timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            self._ambf_minimize_timer.stop()  # no xdotool: leave the window alone
            return
        for window_id in found.stdout.split():
            subprocess.run(["xdotool", "windowminimize", window_id], capture_output=True, timeout=1.0)

    def _start_fluid(self, repo_root):
        """Maelstrom jet for the RTX window. AMBF and the view are already up."""
        venv_python = pathlib.Path(repo_root) / "middle_ear_newton" / ".venv" / "bin" / "python"
        script = pathlib.Path(repo_root) / "scripts" / "fluid" / "live_sph.py"
        if not venv_python.is_file() or not script.is_file():
            self.print_info("ERROR! Fluid jet needs middle_ear_newton/.venv and scripts/fluid/live_sph.py")
            return
        if self._fluid_process.state() != QProcess.NotRunning:
            self._stop_fluid()
        adf = getattr(self, "_launch_volume_adf", None) or self.active_volume_adf
        command = (
            "set +u && "
            f"exec \"{venv_python}\" \"{script}\" --no-ambf --no-rtx --measure-s 0 "
            f"--anatomy-adf \"{adf}\""
        )
        self._fluid_process.setWorkingDirectory(str(repo_root))
        self._fluid_process.setProcessChannelMode(QProcess.MergedChannels)
        self._fluid_process.start("bash", ["-lc", command])
        if not self._fluid_process.waitForStarted(5000):
            self.print_info(f"ERROR! Fluid jet did not start: {self._fluid_process.errorString()}")
            return
        self.print_info("Starting irrigation jet. It runs while the drill is on.")

    def _stop_fluid(self):
        if self._fluid_process.state() == QProcess.NotRunning:
            return
        self._fluid_process.terminate()
        if not self._fluid_process.waitForFinished(3000):
            self._fluid_process.kill()
            self._fluid_process.waitForFinished(1000)

    def add_plugin(self, plugin_path):
        if "--plugins" in self._current_args:
            plugin_index = self._current_args.index("--plugins")
            current_plugins = self._current_args[plugin_index + 1]
            if plugin_path not in current_plugins:
                self._current_args[plugin_index + 1] += f",{plugin_path}"
        else:
            self._current_args.extend(["--plugins", plugin_path])

    def _refresh_widget_style(self, widget):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def _set_sim_running_style(self, running):
        self.button_start_simulation.setProperty("simRunning", running)
        self._refresh_widget_style(self.button_start_simulation)

    def _set_logging_active_style(self, active):
        self.check_log_study_data.setProperty("loggingActive", active)
        self._refresh_widget_style(self.check_log_study_data)

    def _rtx_output(self):
        msg = bytes(self._rtx_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not msg:
            return
        self.print_debug(msg if msg.endswith("\n") else msg + "\n")
        log_file = self._rtx_log_file
        if log_file is not None:
            with open(log_file, "a", encoding="utf-8") as handle:
                handle.write(msg if msg.endswith("\n") else msg + "\n")
        splash = self._rtx_splash
        for line in msg.splitlines():
            self._rtx_loading_line(line)
            if splash is not None and splash.apply_line(line):
                self._close_rtx_splash()
                splash = None
                self._rtx_loading_done("ready")
                self._raise_rtx_tries = 10
                self._raise_rtx_window()
            if any(token in line for token in ("Traceback", "Error", "ERROR", "Exception", "did not publish")):
                self.print_info(line)

    # ---- RTX start-up progress: headset card and the study panels' log ----
    def _rtx_loading_line(self, line):
        """One RTX view log line while it starts: stage, bone progress, the last lines."""
        state = getattr(self, "_rtx_loading", None)
        if state is None:
            return
        text = line.strip()
        if not text:
            return
        state["lines"] = (state["lines"] + [text])[-6:]
        rtx_dir = str(pathlib.Path(__file__).resolve().parent.parent / "rtx_view")
        if rtx_dir not in sys.path:
            sys.path.insert(0, rtx_dir)
        import rtx_splash

        hit = rtx_splash.stage_from_line(text)
        if hit is not None:
            percent, label = hit
            state["label"] = label
            if percent is not None:
                state["percent"] = max(int(state["percent"] or 0), int(percent))
        fraction = rtx_splash.bone_fraction(text)
        if fraction is not None:
            low, high = rtx_splash.BONE_RANGE
            state["label"] = "Loading the bone"
            state["percent"] = max(int(state["percent"] or 0), int(low + (high - low) * fraction))
        self._rtx_loading_update()

    def _rtx_loading_update(self):
        state = getattr(self, "_rtx_loading", None)
        if state is None:
            return
        if self.study_mode:
            # The headset card (hud_overlay.py), only while the overlay is running for it.
            try:
                partial = RTX_LOADING_PATH.with_suffix(".part")
                partial.write_text(json.dumps(state))
                partial.replace(RTX_LOADING_PATH)
            except OSError:
                pass
        # The study panels' log: each stage once, the bone every 10%.
        percent = int(state["percent"] or 0)
        key = (state["label"], percent // 10 if state["label"] == "Loading the bone" else None)
        if key != self._rtx_loading_logged:
            self._rtx_loading_logged = key
            self.print_info(f"RTX view: {state['label']} ({percent}%)")

    def _rtx_loading_done(self, how):
        state = getattr(self, "_rtx_loading", None)
        if state is None:
            return
        self._rtx_loading = None
        RTX_LOADING_PATH.unlink(missing_ok=True)
        if how == "ready" and state.get("label") != "Ready":
            self.print_info("RTX view: Ready (100%)")
        if getattr(self, "_rtx_loading_card", False):
            # The RTX view draws its own headset text from here on.
            self._rtx_loading_card = False
            self._stop_hud_overlay()

    def _rtx_finished(self, code, status):
        self._rtx_loading_done("exited")
        self._close_rtx_splash()
        if getattr(self, "expert_panel", None) is not None:
            self.expert_panel.rtx_view_closed()  # ends a UR5 session: save or discard
        if getattr(self, "reviewable", None) is not None:
            self.reviewable.end()  # AMBF is still up, so the final volume can be checked
        log_file = self._rtx_log_file
        if log_file is not None:
            how = "crashed" if status == QProcess.CrashExit else "normal exit"
            try:
                with open(log_file, "a", encoding="utf-8") as handle:
                    handle.write(f"\n{self.get_time_as_str()}RTX view exited: code {code}, {how}\n")
            except OSError:
                pass
        if code not in (0, None) and self._ambf_process.state() == QProcess.Running:
            self.print_info(f"RTX bone view exited ({code}). See the Debug pane.")

    def _fluid_output(self):
        msg = bytes(self._fluid_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not msg:
            return
        self.print_debug(msg if msg.endswith("\n") else msg + "\n")
        for line in msg.splitlines():
            if any(token in line for token in ("Traceback", "Error", "ERROR", "Exception", "exited", "DFSPH is live")):
                self.print_info(line)

    def _fluid_finished(self, code, status):
        if code not in (0, None) and self._ambf_process.state() == QProcess.Running:
            self.print_info(f"Irrigation jet exited ({code}). See the Debug pane.")

    def _simulation_closed(self, exit_code=0, exit_status=None):
        if getattr(self, "_closing_ambf", False):
            self._closing_ambf = False
            exit_code, exit_status = 0, QProcess.NormalExit
            self.print_info("Simulator closed")
        self._rtx_loading_done("closed")
        self._stop_hud_overlay()
        self.study_panel.simulator_closed()
        graphics_panel = getattr(self, "graphics_panel", None)
        if graphics_panel is not None:
            graphics_panel.simulator_closed()
        expert_panel = getattr(self, "expert_panel", None)
        if expert_panel is not None:
            expert_panel.simulator_closed()
        if getattr(self, "reviewable", None) is not None:
            self.reviewable.end()
        self.expert_launch = None
        if self._recording_study:
            self._stop_study_logging(save_metadata=True)
            self._updating_log_checkbox = True
            self.check_log_study_data.setChecked(False)
            self._updating_log_checkbox = False
        if exit_code not in (0, None) and exit_status != QProcess.CrashExit:
            self.print_info(f"AMBF exited with code {exit_code}")
        self._log_ambf(f"\n{self.get_time_as_str()}AMBF exited: code {exit_code}, "
                       f"{'crashed' if exit_status == QProcess.CrashExit else 'normal exit'}\n")
        if exit_status == QProcess.CrashExit:
            self.print_info(
                "AMBF crashed — check Debug pane for OpenXR/WiVRn errors "
                "(session READY / xrCreateSession / BadWindow)"
            )
        self.button_start_simulation.setText("Start Simulation")
        self._set_sim_running_style(False)
        self._stop_rtx_process()
        self._close_rtx_splash()
        self._stop_fluid()

    def _stop_rtx_process(self):
        """Ask the RTX view to close, and kill it if it is still running 10 s later.

        A view left running holds about 7 GB of RAM; a few of them froze the PC (2026-11-11).
        """
        if self._rtx_process.state() == QProcess.NotRunning:
            return
        pid = self._rtx_process.processId()
        self._rtx_process.terminate()

        def kill_if_still_running():
            # Only the same run: a new RTX view may have been started since.
            if self._rtx_process.state() != QProcess.NotRunning and self._rtx_process.processId() == pid:
                self.print_info("RTX view did not close; killing it")
                self._rtx_process.kill()

        QTimer.singleShot(10000, kill_if_still_running)

    def close_simulation(self):
        """Close AMBF on purpose. QProcess reports that as a crash; this run should not."""
        self._closing_ambf = True
        self._ambf_process.close()

    def _ambf_process_error(self, error):
        if getattr(self, "_closing_ambf", False) and error == QProcess.Crashed:
            return  # we closed it
        self.print_info(f"ERROR! AMBF process: {self._ambf_process.errorString()} ({error})")

    def pupil_capture_toggled(self, checked):
        if checked and self._pupil_process.state() != QProcess.Running:
            self.start_pupil_capture()

    def start_pupil_capture(self):
        try:
            print("Launching ", self.gui_configuration.pupil_executable.get())
            self._pupil_process.start(str(self.gui_configuration.pupil_executable.get()))
            self.print_info("Started Pupil Capture")
        except Exception as e:
            self.print_info("ERROR! Cant launch Pupil Capture")
            print(e)

    def update_preview(self, vinfo):
        if vinfo is None:
            self.label_preview_icon.setText("No preview")
            self.label_preview_icon.setPixmap(QPixmap())
            self.label_preview_description.setText("")
            self.label_preview_laterality.setText("Laterality: —")
            self.refresh_canonical_view_combo(None)
            return
        pixmap = QPixmap(str(vinfo.icon_path))
        if not pixmap.isNull():
            self.label_preview_icon.setPixmap(
                pixmap.scaled(
                    self.label_preview_icon.width(),
                    self.label_preview_icon.height(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
            self.label_preview_icon.setText("")
        else:
            self.label_preview_icon.setPixmap(QPixmap())
            self.label_preview_icon.setText("(no icon)")
        self.label_preview_description.setText(vinfo.description or "")
        lat = read_adf_laterality(vinfo.adf_path)
        if lat:
            self.label_preview_laterality.setText(f"Laterality: {lat.upper()}")
        else:
            self.label_preview_laterality.setText("Laterality: unknown")
        self.refresh_canonical_view_combo(lat)

    def refresh_canonical_view_combo(self, laterality):
        combo = self.combo_canonical_view
        if combo is None:
            return
        prev = combo.currentData()
        # The tuner and the pause menu write the same file; read it fresh.
        self._canonical_views = load_canonical_views()
        lat = (laterality or "").strip().lower()
        default_view = next((v for v in self._canonical_views if v["id"] == lat and v.get("valid")), None)
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(f"Default ({default_view['label']})" if default_view else "Default (laterality)", "default")
        combo.addItem("Home", "home")
        for view in self._canonical_views:
            vlat = view.get("laterality") or ""
            if lat in ("left", "right") and vlat in ("left", "right") and vlat != lat:
                continue
            suffix = "" if view.get("valid") else " [empty]"
            combo.addItem(view["label"] + suffix, view["id"])
        idx = combo.findData(prev) if prev else -1
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.blockSignals(False)

    def selected_startup_view_id(self):
        combo = self.combo_canonical_view
        if combo is None:
            return "default"
        data = combo.currentData()
        return data if data else "default"

    def radio_button_volume_selection(self):
        button = self.sender()
        if button.isChecked():
            self.print_info("Active Volume is " + button.volume_name)
            self.active_volume_adf = button.volume_adf
            self.active_volume_name = button.volume_name
            self.active_volume_info = getattr(button, "volume_info", None)
            self.update_preview(self.active_volume_info)

    def is_ready_to_record(self):
        ready = True
        if self.active_participant_name() == "":
            self.print_info("ERROR! Please select or create a user profile. Ignoring log request")
            ready = False
        if self._ambf_process.state() != QProcess.Running:
            self.print_info("ERROR! Please run simulation before logging. Ignoring log request!")
            ready = False

        if ready and self._pupil_process.state() != QProcess.Running:
            self.print_info("WARNING! Pupil capture not initialized!")
            dlg = QtWidgets.QMessageBox(self)
            dlg.setStandardButtons(QtWidgets.QMessageBox.Ok | QtWidgets.QMessageBox.Cancel)
            dlg.setText("Pupil capture not running. No pupil data will be recorded. OK?")
            button = dlg.exec()
            if button == QtWidgets.QMessageBox.Cancel:
                ready = False

        self.print_info("INFO! Ready to log study data? " + str(ready))
        return ready

    def get_record_options(self):
        record_options = RecordOptions()
        base_path = str(self.gui_configuration.recording_base_path.get())
        participant_name = "/" + self.active_participant_name()
        date_time = "/" + datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
        record_options.path = base_path + participant_name + date_time
        record_options.simulator_data = True
        record_options.pupil_data = self._pupil_process.state() == QProcess.Running
        return record_options

    def save_metadata(self):
        notes, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Input Dialog", "Enter notes:")
        metadata = {
            "participant_name": self.active_participant_name(),
            "volume_adf": self.active_volume_adf,
            "volume_name": self.active_volume_name,
            "starting_burr_mm": self.get_starting_burr_mm(),
            "notes": notes,
        }
        metadata_path = self.record_options.path + "/metadata.json"
        with open(metadata_path, "w") as outfile:
            json.dump(metadata, outfile, indent=4)

    def _start_study_logging(self):
        self.record_options = self.get_record_options()
        self.study_manager.start_recording(self.record_options)
        self._recording_study = True
        self._set_logging_active_style(True)
        self.print_info("Study data logging started")

    def _stop_study_logging(self, save_metadata=True):
        if not self._recording_study:
            return
        self.study_manager.stop_recording(self.record_options)
        self._recording_study = False
        self._set_logging_active_style(False)
        if save_metadata:
            self.save_metadata()
        self.print_info("Study data logging stopped")

    def log_study_data_toggled(self, checked):
        if self._updating_log_checkbox:
            return
        if checked:
            if not self.is_ready_to_record():
                self._updating_log_checkbox = True
                self.check_log_study_data.setChecked(False)
                self._updating_log_checkbox = False
                return
            self._start_study_logging()
        else:
            if self._recording_study:
                self._stop_study_logging(save_metadata=True)

    def closeEvent(self, event):
        self.print_info("Terminate Called")
        if getattr(self, "expert_panel", None) is not None:
            self.expert_panel.shutdown()
        if getattr(self, "reviewable", None) is not None:
            self.reviewable.shutdown()
        if getattr(self, "review_panel", None) is not None:
            self.review_panel.shutdown()
        if self._recording_study:
            self._stop_study_logging(save_metadata=True)
        self._stop_fluid()
        self._stop_hud_overlay()
        self.haptic_monitor.shutdown()
        if getattr(self, "register_mri_panel", None) is not None:
            self.register_mri_panel.tumor.shutdown()
        if getattr(self, "edit_volume_panel", None) is not None:
            self.edit_volume_panel.shutdown()       # the editing worker (nnInteractive)
        self._ambf_process.close()
        self._pupil_process.close()
        self.study_manager.close()
        print("GOOD BYE")

    def get_time_as_str(self):
        return "[" + datetime.datetime.now().strftime("%H:%M:%S") + "] - "

    def _start_motor_check_watch(self):
        """Report libhdPhantom's Touch motor self-check (study_checks.haptic_selfcheck).

        The HID drill Touch can open with dead motors and no error; the library taps
        the stylus, re-opens it if it did not move, and writes the verdict. A launch
        that still has dead motors gets a warning box; the proctor restarts it.
        """
        import study_checks
        started = time.time()
        timer = getattr(self, "_motor_check_timer", None)
        if timer is None:
            timer = self._motor_check_timer = QTimer(self)
            timer.setInterval(1000)
            timer.timeout.connect(self._poll_motor_check)
        self._motor_check_started = started
        self._motor_check_said = None
        self._motor_check_checker = study_checks.haptic_selfcheck
        timer.start()

    def _poll_motor_check(self):
        elapsed = time.time() - self._motor_check_started
        if self._ambf_process.state() != QProcess.Running or elapsed > 600:
            self._motor_check_timer.stop()
            return
        result = self._motor_check_checker(self._motor_check_started)
        if result is None or result == self._motor_check_said:
            return
        self._motor_check_said = result
        state, detail = result
        if state == "fail":
            self.print_info(f"WARNING! Force feedback: {detail}")
            box = QMessageBox(QMessageBox.Warning, "No force feedback",
                              f"The haptic self-check found dead motors.\n\n{detail}.", QMessageBox.Ok, self)
            box.setModal(False)
            box.show()
            self._motor_check_timer.stop()
        elif state == "ok":
            self.print_info(f"INFO! Force feedback: {detail}")
            self._motor_check_timer.stop()
        else:
            self.print_info(f"INFO! Force feedback: {detail}")

    def print_info(self, msg):
        self.textEdit_info.insertPlainText(self.get_time_as_str() + msg + "\n")
        for name in ("study_panel", "graphics_panel"):
            panel = getattr(self, name, None)
            if panel is not None:
                panel.activity_line(self.get_time_as_str() + msg)

    def print_debug(self, msg):
        self.textEdit_debug.insertPlainText(self.get_time_as_str() + msg)

    def _log_ambf(self, msg):
        path = getattr(self, "_ambf_log_path", None)
        if path is None:
            return
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(msg)
        except OSError:
            pass

    def handle_stderr(self):
        msg = bytes(self._ambf_process.readAllStandardError()).decode("utf-8", errors="replace")
        self.print_debug(msg)
        self._log_ambf(msg)

    def handle_stdout(self):
        msg = bytes(self._ambf_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.print_debug(msg)
        self._log_ambf(msg)


app = QtWidgets.QApplication(sys.argv)
app.setApplicationName("FIVRS")
app.setApplicationDisplayName("FIVRS")
app.setDesktopFileName("volumetric-drilling-study-gui")
app.setStyleSheet(MIDNIGHT_OCEAN_STYLE)
_app_font = QFont()
_app_font.setPointSize(14)
app.setFont(_app_font)
window = Ui()
app.exec_()
