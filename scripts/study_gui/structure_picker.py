"""Choose which structures of an anatomy load into the simulator.

A volume is built once with everything in it. After Start Simulation a dialog lists the
structures that volume holds (all on to start); the ones turned off are left out of the scene
that is drilled. A structure's identity is its label color in the slices (see
scripts/session_review/structures.py).

Nothing in the stored volume changes. The simulator and the RTX view both read the volume
from its ADF, so a choice that drops something is written as a copy of the slices with those
colors cleared, in resources/volumes/_loaded/, and an ADF beside the original that points at
it (ADF/loaded_*.yaml). Both are caches: the same choice on the same volume is reused.
"""
import hashlib
import json
import os
import pathlib
import re
import sys

import numpy as np
import yaml
from PIL import Image

REPO = pathlib.Path(__file__).resolve().parents[2]
REVIEW_DIR = REPO / "scripts" / "session_review"
if str(REVIEW_DIR) not in sys.path:
    sys.path.insert(0, str(REVIEW_DIR))
import structures as names  # noqa: E402

BONE_HEX = "fff9db"
TUMOR_HEX = "be6eaa"       # the whole tumor, or its canal part where the volume also holds the CPA part
TUMOR_CPA_HEX = "d68cbe"
BRAINSTEM_HEX = "cd7869"
CEREBELLUM_HEX = "af96cd"
LOADED_DIR = REPO / "resources" / "volumes" / "_loaded"
INDEX_NAME = "structures.json"

# Quick sets: the structures each one leaves out. Only those the volume holds are touched.
QUICK_SETS = {
    "All": (),
    "Retrosigmoid": (TUMOR_CPA_HEX, BRAINSTEM_HEX, CEREBELLUM_HEX),
    "Translabyrinthine": (),
}


def volume_block(adf):
    """(document, key of the VOLUME block, slice folder, slice paths in order)."""
    adf = pathlib.Path(adf)
    doc = yaml.safe_load(adf.read_text())
    key = next(k for k, v in doc.items() if isinstance(k, str) and k.startswith("VOLUME") and isinstance(v, dict))
    images = doc[key]["images"]
    folder = (adf.parent / images["path"]).resolve()
    paths = [folder / f"{images['prefix']}{i}.{images['format']}" for i in range(int(images["count"]))]
    return doc, key, folder, paths


def _stamp(paths):
    return [len(paths), max((p.stat().st_mtime_ns for p in paths if p.is_file()), default=0)]


def structures_in(adf):
    """[{hex, name, voxels}] for the label colors in the volume, bone first. Cached beside the slices."""
    _, _, folder, paths = volume_block(adf)
    stamp = _stamp(paths)
    index = folder / INDEX_NAME
    try:
        saved = json.loads(index.read_text())
        if saved.get("stamp") == stamp:
            return _named(saved["counts"])
    except (OSError, ValueError, KeyError):
        pass
    counts = {}
    for path in paths:
        rgba = np.asarray(Image.open(path).convert("RGBA"))
        solid = rgba[rgba[..., 3] > 10]
        packed = (solid[:, 0].astype(np.uint32) << 16) | (solid[:, 1].astype(np.uint32) << 8) | solid[:, 2]
        for value, n in zip(*np.unique(packed, return_counts=True)):
            counts[f"{int(value):06x}"] = counts.get(f"{int(value):06x}", 0) + int(n)
    try:
        index.write_text(json.dumps({"stamp": stamp, "counts": counts}))
    except OSError:
        pass
    return _named(counts)


def _named(counts):
    split = TUMOR_CPA_HEX in counts
    out = []
    for key in sorted(counts, key=names.menu_order):
        name = names.describe(key)["name"]
        if key == TUMOR_HEX and split:
            name = "Tumor: canal part"
        out.append({"hex": key, "name": name, "voxels": int(counts[key])})
    return out


def loaded_adf(adf, off):
    """The ADF to launch with the colors in `off` left out. The original when nothing is left out."""
    adf = pathlib.Path(adf).resolve()
    off = sorted({h.lower() for h in off} - {BONE_HEX})
    if not off:
        return adf
    doc, key, folder, paths = volume_block(adf)
    tag = hashlib.sha1(",".join(off).encode()).hexdigest()[:8]
    out_folder = LOADED_DIR / f"{folder.name}__{tag}"
    out_adf = adf.with_name(f"loaded_{adf.stem}__{tag}.yaml")
    stamp = {"source": str(folder), "stamp": _stamp(paths), "off": off}
    marker = out_folder / "loaded.json"
    try:
        fresh = json.loads(marker.read_text()) == stamp and out_adf.is_file()
    except (OSError, ValueError):
        fresh = False
    if not fresh:
        out_folder.mkdir(parents=True, exist_ok=True)
        for stale in out_folder.iterdir():
            if stale.is_symlink() or stale.is_file():
                stale.unlink()
        drop = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in off], dtype=np.uint8)
        for path in paths:
            rgba = np.array(Image.open(path).convert("RGBA"))
            gone = (rgba[..., None, :3] == drop).all(-1).any(-1)
            rgba[gone] = 0
            Image.fromarray(rgba, "RGBA").save(out_folder / path.name)
        # Files kept beside the slices (a UR5 specimen's otic capsule) follow the volume.
        for extra in folder.iterdir():
            if extra.is_file() and extra not in paths and extra.name != INDEX_NAME:
                (out_folder / extra.name).symlink_to(extra)
        text = adf.read_text()
        old = doc[key]["images"]["path"]
        new = os.path.relpath(out_folder, adf.parent)
        changed, n = re.subn(rf"(\n\s+path:\s*){re.escape(str(old))}(\s*\n)", lambda m: m.group(1) + new + m.group(2),
                             text, count=1)
        if n != 1:
            raise RuntimeError(f"Could not point {adf.name} at the chosen structures")
        out_adf.write_text(changed)
        marker.write_text(json.dumps(stamp))
    return out_adf


def quick_set(name, present):
    """Hex colors a quick set leaves out, of those the volume holds."""
    held = {s["hex"] for s in present}
    return [h for h in QUICK_SETS[name] if h in held]


def choose(parent, adf, anatomy_name=""):
    """Ask which structures to load. Returns the hex colors left out, or None when cancelled.

    A volume that holds bone alone has nothing to choose and returns [] without asking.
    """
    from PyQt5 import QtCore, QtGui, QtWidgets

    present = structures_in(adf)
    choices = [s for s in present if s["hex"] != BONE_HEX]
    if not choices:
        return []
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Structures to load")
    layout = QtWidgets.QVBoxLayout(dialog)
    title = QtWidgets.QLabel(f"<b>{anatomy_name or pathlib.Path(adf).stem}</b>: which structures should load?")
    layout.addWidget(title)
    note = QtWidgets.QLabel("Everything this anatomy holds is on to start. Bone always loads. "
                            "The stored anatomy is not changed.")
    note.setWordWrap(True)
    layout.addWidget(note)
    row = QtWidgets.QHBoxLayout()
    row.addWidget(QtWidgets.QLabel("Quick set:"))
    boxes = {}

    def apply(name):
        out = set(quick_set(name, present))
        for key, box in boxes.items():
            box.setChecked(key not in out)

    for name in QUICK_SETS:
        button = QtWidgets.QPushButton(name)
        button.setAutoDefault(False)
        button.setToolTip("Loads everything." if not QUICK_SETS[name] else
                          "Leaves out the CPA part of the tumor, the brainstem and the cerebellum, where present.")
        button.clicked.connect(lambda _=False, n=name: apply(n))
        row.addWidget(button)
    row.addStretch(1)
    layout.addLayout(row)
    grid = QtWidgets.QGridLayout()
    half = (len(choices) + 1) // 2
    for k, s in enumerate(choices):
        box = QtWidgets.QCheckBox(s["name"])
        box.setChecked(True)
        swatch = QtGui.QPixmap(14, 14)
        swatch.fill(QtGui.QColor("#" + s["hex"]))
        box.setIcon(QtGui.QIcon(swatch))
        boxes[s["hex"]] = box
        grid.addWidget(box, k % half, k // half)
    layout.addLayout(grid)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Load")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.setWindowModality(QtCore.Qt.ApplicationModal)
    if dialog.exec_() != QtWidgets.QDialog.Accepted:
        return None
    return [key for key, box in boxes.items() if not box.isChecked()]
