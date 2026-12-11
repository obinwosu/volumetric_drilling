#!/usr/bin/env python3
"""A reviewed skull base case -> simulator anatomy (PNG slices + ADF + icon), for "Add to simulator" in the
launcher's Review & edit tab.

  ../tbone-seg-nnunetv2/.venv/bin/python -I scripts/segmentation/case_to_volume.py <case folder> \\
      --name "Patient L + VS" [--factor 2]

<case folder>: a case of the skull base viewer repo (~/vs-skullbase-pipeline/data/cases/FIVRS_*, written by its
scripts/publish_fivrs.py): ct/labels.nii.gz (the tbone nnU-Net labels on the CT box, 0.098 mm) and, when an MRI
was used, ct/tumor.nii.gz. What the review changed is used: corrections/<structure>.nii.gz replaces that
structure (tumor, or a CT label: bone, labyrinth, sigmoid, ct_<label>): it wins where it was drawn, and what was
erased takes the nearest other label (bone, mostly). The tumor is painted as in
add_tumor_to_volume.py: label 18, only over empty space, IAC contents, the vestibular / cochlear nerves and dura.
Tumor outside the CT box is not in the volume (reported). Laterality from case_info.json.
Prints @progress / @result / @error lines like tbone_worker.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tbone_worker  # noqa: E402
from add_tumor_to_volume import REPLACEABLE, TUMOR_LABEL, TUMOR_NAME, TUMOR_RGB, add_label_name  # noqa: E402

CT_KEYS = {"bone": 1, "labyrinth": 5, "sigmoid": 13}   # review structure key -> tbone label (else ct_<n>)


def label_of(key: str) -> int | None:
    if key in CT_KEYS:
        return CT_KEYS[key]
    if key.startswith("ct_") and key[3:].isdigit():
        return int(key[3:])
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--name", required=True)
    ap.add_argument("--factor", type=int, default=2, help="1 = 0.1 mm voxels, 2 = 0.2 mm")
    a = ap.parse_args(argv)
    try:
        import SimpleITK as sitk
        d = pathlib.Path(a.case)
        if not (d / "ct" / "labels.nii.gz").is_file():
            raise SystemExit("This case has no CT segmentation: a simulator anatomy needs the temporal bone CT")
        info = json.loads((d / "case_info.json").read_text()) if (d / "case_info.json").exists() else {}
        side = {"L": "left", "R": "right"}.get(info.get("side"))
        if side is None:
            raise SystemExit("The case does not say which ear it is (case_info.json side)")
        tbone_worker.progress(0.05, "Reading the labels")
        lab_img = sitk.ReadImage(str(d / "ct" / "labels.nii.gz"))
        labels = sitk.GetArrayFromImage(lab_img).astype(np.uint8)
        on_grid = lambda f: sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(f)), lab_img, sitk.Transform(),  # noqa: E731
                                                                 sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        corr = d / "corrections"
        changed = []
        for f in sorted(corr.glob("*.nii.gz")) if corr.is_dir() else ():
            v = label_of(f.name[:-7])
            if v is None:
                continue
            m = on_grid(f)
            removed = (labels == v) & ~m
            if removed.any():   # erased: the nearest other label fills in (bone stays bone, not holes of air)
                from scipy import ndimage as ndi
                other = (labels != v) & ~m
                _, idx = ndi.distance_transform_edt(~other, return_indices=True)
                labels[removed] = labels[tuple(i[removed] for i in idx)]
            labels[m] = v       # drawn: the review's structure wins where it was drawn
            changed.append(f.name[:-7])
        tumor_f = corr / "tumor.nii.gz" if (corr / "tumor.nii.gz").exists() else d / "ct" / "tumor.nii.gz"
        result = {"corrections_used": changed}
        if tumor_f.exists():
            tbone_worker.progress(0.2, "Painting the tumor")
            tumor = on_grid(tumor_f)
            src = sitk.ReadImage(str(tumor_f))
            total_ml = float((sitk.GetArrayFromImage(src) > 0).sum() * np.prod(src.GetSpacing())) / 1000
            take = tumor & np.isin(labels, REPLACEABLE)
            labels[take] = TUMOR_LABEL
            vox = tbone_worker.MODEL_SPACING_MM ** 3 / 1000
            result.update(tumor_ml=round(total_ml, 2), tumor_in_volume_ml=round(float(take.sum() * vox), 2),
                          tumor_outside_box_ml=round(max(0.0, total_ml - float(tumor.sum() * vox)), 2))
            tbone_worker.LABELS[TUMOR_LABEL] = (TUMOR_NAME, TUMOR_RGB)
            add_label_name()
        tbone_worker.progress(0.4, "Writing the simulator volume")
        result.update(tbone_worker.write_volume(labels, tbone_worker.MODEL_SPACING_MM, a.name, side, a.factor))
        result.update(name=a.name, laterality=side, case=d.name)
        tbone_worker.progress(1.0, "Done")
        tbone_worker.say("result", json.dumps(result))
    except SystemExit as e:
        if e.code not in (0, None):
            tbone_worker.say("error", str(e.code))
            return 1
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        tbone_worker.say("error", f"{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
