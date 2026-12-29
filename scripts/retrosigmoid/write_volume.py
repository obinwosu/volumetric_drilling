#!/usr/bin/env python3
"""Step 4 of an MRI-only retrosigmoid volume: labels.nii.gz -> FIVRS volume, ADF, icon (no launcher entry).

    ../tbone-seg-nnunetv2/.venv/bin/python -I scripts/retrosigmoid/write_volume.py --work W --name N --laterality right

Uses tbone_worker.write_volume, with four labels added: tumor (the color the tumor anatomies use; the canal
part when label 21, the CPA part, is also present), brainstem and cerebellum. Everything is drillable voxels in AMBF, as the tumor already is.
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import SimpleITK as sitk

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "segmentation"))
import tbone_worker as tw  # noqa: E402

EXTRA = {18: ("Vestibular schwannoma", (190, 110, 170)), 19: ("Brainstem", (205, 120, 105)), 20: ("Cerebellum", (175, 150, 205)),
         21: ("Vestibular schwannoma CPA part", (214, 140, 190))}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--laterality", choices=("left", "right"), required=True)
    a = p.parse_args()
    work = pathlib.Path(a.work)
    image = sitk.ReadImage(str(work / "labels.nii.gz"))
    spacing = image.GetSpacing()[0]
    if not np.allclose(image.GetDirection(), np.eye(3).flatten()):
        raise SystemExit("labels.nii.gz must be on an axis-aligned LPS grid")
    tw.LABELS.update(EXTRA)
    result = tw.write_volume(sitk.GetArrayFromImage(image), spacing, a.name, a.laterality, 1, REPO)
    (work / "volume.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
