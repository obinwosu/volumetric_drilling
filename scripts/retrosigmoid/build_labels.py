#!/usr/bin/env python3
"""Step 3 of an MRI-only retrosigmoid volume: one label map from the MRI structures and clicks.

    ../nninteractive/.venv/bin/python -I scripts/retrosigmoid/build_labels.py --work W --tumor T --lut L

Patient structures: tumor (given), inner ear (IE-Vnet), sigmoid + jugular (nnInteractive from the
two clicks, on the fused post-contrast T1), brainstem + cerebellum (SuperSynth, trimmed by CSF on
the T2), IAC (T2 CSF and tumor in a cylinder from porus to fundus). Petrous bone is solid: T2-dark
tissue around the ear plus SuperSynth bone, with every patient structure carved out. No CT is read.
Writes <work>/labels.nii.gz and labels.json.
"""
import argparse
import json
import pathlib

import numpy as np
import SimpleITK as sitk

BONE, LABYRINTH, IAC, SINUS, TUMOR, BRAINSTEM, CEREBELLUM = 1, 5, 6, 13, 18, 19, 20
VESSEL_GRID_MM = 0.5
IAC_RADIUS_MM = 3.5
BONE_REACH_MM = 22.0  # T2-dark tissue this close to the ear or IAC may be bone


def lut_names(path):
    names = {}
    for line in open(path):
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            names[int(parts[0])] = parts[1]
    return names


def on_grid(image, grid, transform=None, threshold=0.5):
    moved = sitk.Resample(sitk.Cast(image, sitk.sitkFloat32), grid, transform or sitk.Transform(), sitk.sitkLinear, 0.0,
                          sitk.sitkFloat32)
    return sitk.GetArrayFromImage(moved) > threshold


def as_image(mask, grid):
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(grid)
    return image


def distance_mm(mask, grid):
    """Distance in mm to the mask, 0 inside."""
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    field = sitk.SignedMaurerDistanceMap(as_image(mask, grid), insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    return np.maximum(sitk.GetArrayFromImage(field), 0).astype(np.float32)


def keep_touching(mask, seeds, grid):
    """Connected components of mask that contain a seed point (LPS)."""
    components = sitk.GetArrayFromImage(sitk.ConnectedComponent(as_image(mask, grid), True))
    wanted = set()
    for point in seeds:
        index = np.array(grid.TransformPhysicalPointToIndex(point))[::-1]
        low, high = np.maximum(index - 8, 0), index + 9
        window = components[low[0]:high[0], low[1]:high[1], low[2]:high[2]]
        wanted |= set(np.unique(window[window > 0]).tolist())
    return np.isin(components, list(wanted))


def segment_sinus(t1_fused, clicks, grid):
    """nnInteractive with the sigmoid and jugular clicks, on a 0.5 mm copy of the fused T1."""
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    from nnInteractive.model_management import ensure_model_available, get_default_model_id

    size = [int(round(s * grid.GetSpacing()[0] / VESSEL_GRID_MM)) for s in grid.GetSize()]
    coarse = sitk.Resample(t1_fused, size, sitk.Transform(), sitk.sitkLinear, grid.GetOrigin(), [VESSEL_GRID_MM] * 3,
                           grid.GetDirection(), 0.0, sitk.sitkFloat32)
    session = nnInteractiveInferenceSession(device=torch.device("cuda"), use_torch_compile=False, verbose=False,
                                            torch_n_threads=8, do_autozoom=True)
    session.initialize_from_trained_model_folder(str(ensure_model_available(get_default_model_id())))
    array = sitk.GetArrayFromImage(coarse).astype(np.float32)[None]
    session.set_image(array)
    target = torch.zeros(array.shape[1:], dtype=torch.uint8)
    session.set_target_buffer(target)
    for key in ("sigmoid", "jugular_bulb"):
        index = coarse.TransformPhysicalPointToIndex(clicks[key])
        session.add_point_interaction(tuple(int(v) for v in index[::-1]), include_interaction=True)
    mask = sitk.GetImageFromArray(target.cpu().numpy().astype(np.float32))
    mask.CopyInformation(coarse)
    return on_grid(mask, grid)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", required=True)
    p.add_argument("--tumor", required=True, help="Tumor mask on the MRI")
    p.add_argument("--lut", required=True, help="FreeSurferColorLUT.txt")
    a = p.parse_args()
    work = pathlib.Path(a.work)
    clicks = json.loads((work / "clicks.json").read_text())
    grid = sitk.ReadImage(str(work / "space.nii.gz"))
    t2 = sitk.GetArrayFromImage(grid)
    t1_fused = sitk.ReadImage(str(work / "t1_fused.nii.gz"))
    voxel_mm3 = float(np.prod(grid.GetSpacing()))

    labyrinth = on_grid(sitk.ReadImage(str(work / "inner_ear_prob.nii.gz")), grid)
    labyrinth = keep_touching(labyrinth, [clicks["inner_ear"]], grid)
    tumor = on_grid(sitk.ReadImage(a.tumor), grid)

    names = lut_names(a.lut)
    seg = sitk.ReadImage(str(work / "supersynth_t1" / "segmentation.nii.gz"))
    seg_array = sitk.GetArrayViewFromImage(seg)
    transform = sitk.ReadTransform(str(work / "t1_ax.tfm"))

    def supersynth(test):
        values = [v for v in np.unique(seg_array).tolist() if v and test(names.get(int(v), ""))]
        mask = sitk.GetImageFromArray(np.isin(seg_array, values).astype(np.float32))
        mask.CopyInformation(seg)
        return on_grid(mask, grid, transform)

    brainstem = supersynth(lambda n: n == "Brain-Stem")
    cerebellum = supersynth(lambda n: "Cerebellum" in n)
    skeleton = supersynth(lambda n: n in ("Bone-Cortical", "Bone-Cancellous", "Air-Internal"))
    outside_bone = supersynth(lambda n: n not in ("Bone-Cortical", "Bone-Cancellous", "Air-Internal", "CSF", "Vein", "Artery", ""))

    covered = t2 > 0
    near_ear = np.zeros(t2.shape, bool)
    z0, y0, x0 = np.array(grid.TransformPhysicalPointToIndex(clicks["inner_ear"]))[::-1]
    r = int(20.0 / grid.GetSpacing()[0])
    near_ear[max(0, z0 - r):z0 + r, max(0, y0 - r):y0 + r, max(0, x0 - r):x0 + r] = True
    values = t2[near_ear & covered]
    histogram, edges = np.histogram(values, bins=256)
    weight = np.cumsum(histogram).astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    mean = np.cumsum(histogram * centers)
    between = (mean[-1] * weight / weight[-1] - mean) ** 2 / np.maximum(weight * (weight[-1] - weight), 1)
    csf_level = float(centers[int(np.argmax(between))])
    csf = t2 > csf_level

    brainstem &= ~csf
    cerebellum &= ~csf

    # IAC: cylinder from just medial of the porus to the fundus, holding CSF or tumor.
    zz, yy, xx = np.indices(t2.shape, sparse=True)
    origin, step = np.array(grid.GetOrigin()), grid.GetSpacing()[0]
    porus, fundus = np.array(clicks["porus"]), np.array(clicks["fundus"])
    axis = (fundus - porus) / np.linalg.norm(fundus - porus)
    dx, dy, dz = origin[0] + xx * step - porus[0], origin[1] + yy * step - porus[1], origin[2] + zz * step - porus[2]
    along = dx * axis[0] + dy * axis[1] + dz * axis[2]
    radial2 = (dx - along * axis[0]) ** 2 + (dy - along * axis[1]) ** 2 + (dz - along * axis[2]) ** 2
    cylinder = (along >= -1.0) & (along <= np.linalg.norm(fundus - porus) + 0.5) & (radial2 <= IAC_RADIUS_MM ** 2)
    iac = cylinder & (csf | tumor) & ~labyrinth

    sinus = segment_sinus(t1_fused, clicks, grid) & ~tumor & ~labyrinth & ~iac
    sinus = keep_touching(sinus, [clicks["sigmoid"], clicks["jugular_bulb"]], grid)
    brainstem &= ~sinus
    cerebellum &= ~sinus

    # Solid petrous bone.
    anchors = labyrinth | iac
    close = distance_mm(anchors, grid) <= BONE_REACH_MM
    dark = covered & ~csf & close & ~outside_bone
    candidate = dark | (skeleton & close)
    carved = tumor | labyrinth | iac | sinus | brainstem | cerebellum | (csf & ~labyrinth)
    candidate &= ~carved
    closed = sitk.GetArrayFromImage(sitk.BinaryMorphologicalClosing(as_image(candidate, grid), [4, 4, 4])) > 0
    closed &= ~carved
    opened = sitk.GetArrayFromImage(sitk.BinaryMorphologicalOpening(as_image(closed, grid), [2, 2, 2])) > 0
    shell = distance_mm(labyrinth | (iac & tumor), grid) <= 1.0  # never open away the bone hugging the ear and canal
    bone = (opened | (closed & shell)) & ~carved
    touch = distance_mm(labyrinth, grid) <= 0.6
    components = sitk.GetArrayFromImage(sitk.RelabelComponent(sitk.ConnectedComponent(as_image(bone, grid), True)))
    keep = np.unique(components[touch & (components > 0)])
    sizes = {int(v): int((components == v).sum()) for v in keep[:6]}
    largest = max(sizes, key=sizes.get)
    bone = components == largest

    labels = np.zeros(t2.shape, np.uint8)
    # Brainstem and cerebellum only carve the bone; they are not drilled, so they stay out of the volume (user, 2026-11-23).
    for value, mask in ((BONE, bone), (SINUS, sinus), (IAC, iac),
                        (TUMOR, tumor), (LABYRINTH, labyrinth)):
        labels[mask] = value
    out = sitk.GetImageFromArray(labels)
    out.CopyInformation(grid)
    sitk.WriteImage(out, str(work / "labels.nii.gz"), True)
    report = {"csf_level": csf_level, "volumes_mm3": {name: round(float((labels == v).sum()) * voxel_mm3, 1) for name, v in
                                                     (("bone", BONE), ("labyrinth", LABYRINTH), ("iac_csf_or_tumor", IAC),
                                                      ("sigmoid_jugular", SINUS), ("tumor", TUMOR), ("brainstem", BRAINSTEM),
                                                      ("cerebellum", CEREBELLUM))}}
    (work / "labels.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
