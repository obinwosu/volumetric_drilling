#!/usr/bin/env python3
"""Make the display volumes for localize_clicks.py: SPACE and both T1s on one 0.4 mm LPS grid.

Run in the tbone-seg venv. T1s use the rigid fits in <work>/t1_ax.tfm and t1_cor.tfm when present.
Writes <work>/click_views.npz (uint8 arrays, z y x, plus origin and spacing).
"""
import argparse
import pathlib

import numpy as np
import SimpleITK as sitk

SPACING = 0.4


def read_any(path):
    path = pathlib.Path(path)
    if path.is_file():
        return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)
    uid = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))[0]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), uid))
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def to_uint8(array):
    valid = array[array > 0]
    top = np.percentile(valid, 99.7) if valid.size else 1.0
    return (np.clip(array / max(top, 1e-6), 0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--space", required=True)
    p.add_argument("--t1-ax", required=True)
    p.add_argument("--t1-cor", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = pathlib.Path(a.work)
    space = read_any(a.space)
    size = np.array(space.GetSize()) - 1
    corners = np.array([space.TransformIndexToPhysicalPoint([int(i * size[0]), int(j * size[1]), int(k * size[2])])
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    low, high = corners.min(0), corners.max(0)
    grid = sitk.Image([int(v) for v in np.ceil((high - low) / SPACING)], sitk.sitkUInt8)
    grid.SetSpacing([SPACING] * 3)
    grid.SetOrigin(low.tolist())
    views = {"t2": to_uint8(sitk.GetArrayFromImage(sitk.Resample(space, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)))}
    for key, path, tfm in (("t1_ax", a.t1_ax, work / "t1_ax.tfm"), ("t1_cor", a.t1_cor, work / "t1_cor.tfm")):
        transform = sitk.ReadTransform(str(tfm)) if tfm.is_file() else sitk.Transform(3, sitk.sitkIdentity)
        views[key] = to_uint8(sitk.GetArrayFromImage(sitk.Resample(read_any(path), grid, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)))
    np.savez(work / "click_views.npz", origin=low, spacing=SPACING, **views)
    print("wrote", work / "click_views.npz", views["t2"].shape, flush=True)


if __name__ == "__main__":
    main()
