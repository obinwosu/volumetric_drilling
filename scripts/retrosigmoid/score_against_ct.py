#!/usr/bin/env python3
"""Score an MRI-only retrosigmoid label map against the same patient's CT segmentation.

    ../tbone-seg-nnunetv2/.venv/bin/python -I scripts/retrosigmoid/score_against_ct.py \
        --work W --ct-seg <tbone run>/segmentation.nii.gz --mri-to-ct <registration>/mri_to_ct.tfm

The CT is an answer key only: nothing here feeds the volume. mri_to_ct.tfm maps a CT point to an
MRI point (rigid registration of the SPACE to the CT, checked in 3D Slicer). Distances in mm.
"""
import argparse
import json
import pathlib

import numpy as np
import SimpleITK as sitk

CT = {"bone": 1, "labyrinth": 5, "iac": 6, "sinus": 13}  # 14 is dura, which lines the whole fossa
MRI = {"bone": 1, "labyrinth": 5, "iac": (6, 18), "sinus": 13}


def mask(array, values):
    return np.isin(array, values if isinstance(values, tuple) else (values,))


def surface_distances(a, b, grid, region):
    """Distances from a's surface voxels (inside region) to b's surface, both ways."""
    def surface(m):
        image = sitk.GetImageFromArray(m.astype(np.uint8))
        image.CopyInformation(grid)
        return sitk.GetArrayFromImage(sitk.BinaryContour(image)) > 0

    def field(m):
        image = sitk.GetImageFromArray(m.astype(np.uint8))
        image.CopyInformation(grid)
        return np.abs(sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(image, squaredDistance=False, useImageSpacing=True)))

    sa, sb = surface(a) & region, surface(b) & region
    d = np.concatenate([field(b)[sa], field(a)[sb]])
    return {"median_mm": round(float(np.median(d)), 2), "p90_mm": round(float(np.percentile(d, 90)), 2),
            "points": int(d.size)} if d.size else None


def dice(a, b):
    return round(float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1)), 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--ct-seg", required=True)
    p.add_argument("--mri-to-ct", required=True)
    a = p.parse_args()
    work = pathlib.Path(a.work)
    ct = sitk.ReadImage(a.ct_seg)
    step = 0.2
    size = [int(round(s * sp / step)) for s, sp in zip(ct.GetSize(), ct.GetSpacing())]
    grid = sitk.Resample(ct, size, sitk.Transform(), sitk.sitkNearestNeighbor, ct.GetOrigin(), [step] * 3, ct.GetDirection(), 0)
    ct_labels = sitk.GetArrayFromImage(grid)
    transform = sitk.ReadTransform(a.mri_to_ct)
    mri_labels = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(str(work / "labels.nii.gz")), grid, transform,
                                                       sitk.sitkNearestNeighbor, 255))
    seen = mri_labels != 255
    clicks = json.loads((work / "clicks.json").read_text())
    inverse = transform.GetInverse()  # MRI point -> CT point

    def index_of(point_mri):
        return np.array(grid.TransformPhysicalPointToContinuousIndex(inverse.TransformPoint(point_mri)))[::-1]

    zz, yy, xx = np.indices(ct_labels.shape, sparse=True)

    def ball(center, radius_mm):
        return ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) * step ** 2 <= radius_mm ** 2

    porus, fundus = index_of(clicks["porus"]), index_of(clicks["fundus"])
    near_canal = (ball(porus, 10.0) | ball(fundus, 10.0) | ball((porus + fundus) / 2, 10.0)) & seen
    report = {"note": "CT used as an answer key only"}
    ct_lab, mri_lab = mask(ct_labels, CT["labyrinth"]), mask(mri_labels, MRI["labyrinth"])
    report["labyrinth"] = {"dice": dice(ct_lab, mri_lab), "ct_mm3": round(float(ct_lab.sum()) * step ** 3, 1),
                           "mri_mm3": round(float(mri_lab.sum()) * step ** 3, 1),
                           "surface": surface_distances(ct_lab, mri_lab, grid, seen)}
    ct_iac, mri_iac = mask(ct_labels, CT["iac"]), mask(mri_labels, MRI["iac"])
    report["iac_lumen"] = {"dice": dice(ct_iac & near_canal, mri_iac & near_canal),
                           "surface": surface_distances(ct_iac, mri_iac, grid, near_canal)}
    ct_bone, mri_bone = mask(ct_labels, CT["bone"]) | ct_lab, mask(mri_labels, MRI["bone"]) | mri_lab
    report["bone_surface_within_10mm_of_canal"] = surface_distances(ct_bone, mri_bone, grid, near_canal)

    def gap(ct_a, ct_b, mri_a, mri_b):
        """Thinnest bone between two structures, CT vs MRI."""
        out = {}
        for name, x, y in (("ct", ct_a, ct_b), ("mri", mri_a, mri_b)):
            image = sitk.GetImageFromArray(y.astype(np.uint8))
            image.CopyInformation(grid)
            field = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(image, squaredDistance=False, useImageSpacing=True))
            out[name + "_mm"] = round(float(field[x & seen].min()), 2) if (x & seen).any() else None
        return out

    report["thinnest_bone_iac_to_labyrinth"] = gap(ct_iac, ct_lab, mri_iac, mri_lab)
    ct_sinus, mri_sinus = mask(ct_labels, CT["sinus"]), mask(mri_labels, MRI["sinus"])
    report["thinnest_bone_iac_to_sinus_or_jugular"] = gap(ct_iac, ct_sinus, mri_iac, mri_sinus)
    jugular = index_of(clicks["jugular_bulb"])
    column = (((yy - jugular[1]) ** 2 + (xx - jugular[2]) ** 2) * step ** 2 <= 3.0 ** 2) & (np.abs(zz - jugular[0]) * step <= 15.0)
    for name, m in (("ct", ct_sinus), ("mri", mri_sinus)):
        z = np.argwhere(m & column & seen)
        report.setdefault("jugular_dome", {})[name + "_top_mm_from_click"] = round(float((z[:, 0].max() - jugular[0]) * step), 2) if len(z) else None
    report["ct_sinus_seen_fraction"] = round(float((ct_sinus & seen).sum() / max(ct_sinus.sum(), 1)), 3)
    (work / "score.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
