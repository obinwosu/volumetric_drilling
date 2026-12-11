#!/usr/bin/env python3
"""Step 1 of an MRI-only retrosigmoid volume: put the post-contrast T1s on the SPACE.

Patients move between series even when the scanner reports one frame of reference, so each T1
gets its own rigid fit to the SPACE, scored only in a box around the ear. Writes to <work>:
space.nii.gz, t1_ax.nii.gz, t1_cor.nii.gz (on the SPACE crop grid), t1_fused.nii.gz, *.tfm
(SPACE point -> T1 point), registration.json. Run in the tbone-seg venv.
"""
import argparse
import json
import pathlib

import numpy as np
import SimpleITK as sitk

GRID_MM = 0.2  # 76 mm box = 380 voxels, under the 384 limit of the low-resolution volume shader


def read_any(path):
    path = pathlib.Path(path)
    if path.is_file():
        return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))[0])
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def lps_grid(image, center, half_mm, spacing):
    """Axis-aligned LPS crop of image around center, limited to what the image covers."""
    size = np.array(image.GetSize()) - 1
    corners = np.array([image.TransformIndexToPhysicalPoint([int(a * size[0]), int(b * size[1]), int(c * size[2])])
                        for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    low = np.maximum(corners.min(0), np.array(center) - half_mm)
    high = np.minimum(corners.max(0), np.array(center) + half_mm)
    count = np.ceil((high - low) / spacing).astype(int)
    ref = sitk.Image([int(v) for v in count], sitk.sitkUInt8)
    ref.SetSpacing([spacing] * 3)
    ref.SetOrigin(low.tolist())
    return ref


def fit(fixed, moving, center):
    """Best rigid fit from small starting offsets; returns (transform, metric)."""
    best = None
    for dz in (-2.0, 0.0, 2.0):
        start = sitk.Euler3DTransform()
        start.SetCenter(list(center))
        start.SetTranslation((0.0, 0.0, dz))
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(48)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.35, 11)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(0.6, 0.005, 300, 0.6)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([1.5, 0.75, 0.0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(start, inPlace=True)
        reg.Execute(fixed, moving)
        value = reg.GetMetricValue()
        if best is None or value < best[1]:
            best = (sitk.Euler3DTransform(start), value)
    return best


def normalized(array, mask):
    low, high = np.percentile(array[mask], [1, 99.5])
    return np.clip((array - low) / max(high - low, 1e-6), 0, 1.2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--space", required=True)
    p.add_argument("--t1-ax", required=True)
    p.add_argument("--t1-cor", required=True)
    p.add_argument("--center", type=float, nargs=3, required=True, help="Ear center, LPS mm in the SPACE")
    p.add_argument("--half", type=float, default=38.0, help="Half side of the working box, mm")
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    space, t1s = read_any(a.space), {"ax": read_any(a.t1_ax), "cor": read_any(a.t1_cor)}
    grid = lps_grid(space, a.center, a.half, GRID_MM)
    space_crop = sitk.Resample(space, grid, sitk.Transform(), sitk.sitkBSpline, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(space_crop, str(work / "space.nii.gz"), True)
    fit_grid = lps_grid(space, a.center, 30.0, 0.5)
    fixed = sitk.Resample(space, fit_grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    report, arrays, covers = {"center": a.center, "grid_mm": GRID_MM, "size": list(grid.GetSize())}, {}, {}
    for name, image in t1s.items():
        transform, metric = fit(fixed, image, a.center)
        sitk.WriteTransform(transform, str(work / f"t1_{name}.tfm"))
        on_grid = sitk.Resample(image, grid, transform, sitk.sitkBSpline, -1.0, sitk.sitkFloat32)
        sitk.WriteImage(on_grid, str(work / f"t1_{name}.nii.gz"), True)
        arrays[name] = sitk.GetArrayFromImage(on_grid)
        covers[name] = arrays[name] >= 0
        moved = np.array(transform.TransformPoint(list(a.center))) - np.array(a.center)
        report[name] = {"shift_at_ear_mm": round(float(np.linalg.norm(moved)), 2), "metric": round(float(metric), 4),
                        "rotation_deg": np.round(np.degrees(transform.GetParameters()[:3]), 2).tolist(),
                        "translation_mm": np.round(transform.GetParameters()[3:], 2).tolist(),
                        "covers": round(float(covers[name].mean()), 3)}
        print(name, report[name], flush=True)
    ax, cor = normalized(arrays["ax"], covers["ax"]), normalized(arrays["cor"], covers["cor"])
    both = covers["ax"] & covers["cor"]
    fused = np.where(covers["ax"], ax, np.where(covers["cor"], cor, 0.0))
    fused[both] = np.sqrt(np.clip(ax[both], 0, None) * np.clip(cor[both], 0, None))  # sharp where either plane is sharp
    out = sitk.GetImageFromArray(fused.astype(np.float32))
    out.CopyInformation(grid)
    sitk.WriteImage(out, str(work / "t1_fused.nii.gz"), True)
    (work / "registration.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
