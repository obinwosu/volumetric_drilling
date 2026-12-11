#!/usr/bin/env python3
"""Step 2 of an MRI-only retrosigmoid volume: find and segment one inner ear on a heavily T2 scan.

IE-Vnet (Ahmadi et al. 2022, Apache-2.0, ../ievnet) takes a 40 x 30 x 20 mm crop at 0.2 mm. The
crop starts on the user's click in the vestibule. An automatic search over the scan locked onto a
spot 40 mm away with 98% confidence, so the blob must lie at the click. Run in ../ievnet/.venv.

Weights are loaded with weights_only; names are mapped from MONAI 0.3 (.act) to current (.adn.A).
"""
import argparse
import json
import pathlib

import numpy as np
import SimpleITK as sitk
import torch
from monai.networks.nets import UNet
from scipy import ndimage

REPO = pathlib.Path(__file__).resolve().parents[2]
WEIGHTS = REPO.parent / "ievnet" / "best_metric_model.pth"
SHAPE_XYZ = np.array([200, 150, 100])
SPACING = 0.2
DIRECTION = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)  # the orientation of IE-Vnet's sample crops
PAD = (6, 6, 5, 5, 4, 4)  # 200 x 150 x 100 -> 212 x 160 x 108, divisible by 16 along each axis
EAR_MM3 = (90.0, 600.0)
MAX_CLICK_MM = 3.0


def read_any(path):
    path = pathlib.Path(path)
    if path.is_file():
        return sitk.Cast(sitk.ReadImage(str(path)), sitk.sitkFloat32)
    uid = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))[0]
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(path), uid))
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def load_model(device):
    model = UNet(spatial_dims=3, in_channels=1, out_channels=1, channels=(16, 32, 64, 128, 256),
                 strides=(2, 2, 2, 2), dropout=0.5, num_res_units=2)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict({k.replace(".act.weight", ".adn.A.weight"): v for k, v in state.items()}, strict=True)
    return model.to(device).eval()


def crop_reference(center_lps):
    half = (SHAPE_XYZ - 1) * SPACING / 2.0
    origin = np.array(center_lps) - np.array(DIRECTION).reshape(3, 3) @ half
    ref = sitk.Image([int(v) for v in SHAPE_XYZ], sitk.sitkFloat32)
    ref.SetSpacing([SPACING] * 3)
    ref.SetDirection(DIRECTION)
    ref.SetOrigin(origin.tolist())
    return ref


def predict(model, image, center_lps, device, interpolator=sitk.sitkLinear):
    ref = crop_reference(center_lps)
    crop = sitk.Resample(image, ref, sitk.Transform(), interpolator, 0.0, sitk.sitkFloat32)
    array = sitk.GetArrayFromImage(crop).transpose(2, 1, 0)  # x, y, z as the network was trained
    span = float(array.max() - array.min())
    if span <= 0:
        return ref, np.zeros(array.shape, np.float32)
    tensor = torch.from_numpy((array - array.min()) / span)[None, None].to(device)
    tensor = torch.nn.functional.pad(tensor, PAD)
    with torch.no_grad(), torch.autocast(device.type):
        out = torch.sigmoid(model(tensor))[0, 0, PAD[5]:-PAD[4], PAD[3]:-PAD[2], PAD[1]:-PAD[0]]
    return ref, out.float().cpu().numpy()


def best_blob(prob, ref, click):
    """The inner-ear-sized blob nearest the click, if it comes within MAX_CLICK_MM of it."""
    labels, count = ndimage.label(prob > 0.5)
    if not count:
        return None, 0.0, None
    sizes = ndimage.sum_labels(np.ones_like(labels), labels, range(1, count + 1)) * SPACING ** 3
    index_of_click = np.array(ref.TransformPhysicalPointToContinuousIndex([float(v) for v in click]))
    best = None
    for i, size in enumerate(sizes):
        if not EAR_MM3[0] <= size <= EAR_MM3[1]:
            continue
        points = np.argwhere(labels == i + 1)
        distance = float(np.sqrt(((points - index_of_click) ** 2).sum(1).min())) * SPACING
        if best is None or distance < best[0]:
            best = (distance, i + 1)
    if best is None or best[0] > MAX_CLICK_MM:
        return None, 0.0, None
    return labels == best[1], float(ndimage.mean(prob, labels, best[1])), best[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--t2", required=True)
    p.add_argument("--side", choices=("right", "left"), required=True)
    p.add_argument("--click", type=float, nargs=3, required=True, help="Center of the vestibule, LPS mm")
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = read_any(a.t2)
    model = load_model(device)
    click = np.array(a.click)
    center = click.copy()
    for _ in range(3):  # re-center so the whole ear sits inside the crop
        ref, prob = predict(model, image, center, device, sitk.sitkBSpline)
        blob, score, _ = best_blob(prob, ref, click)
        if blob is None:
            raise SystemExit("No inner ear blob at the click. Check the click in the vestibule.")
        center = np.array(ref.TransformContinuousIndexToPhysicalPoint(np.argwhere(blob).mean(0).tolist()))
    ref, prob = predict(model, image, center, device, sitk.sitkBSpline)
    blob, score, distance = best_blob(prob, ref, click)
    if blob is None:
        raise SystemExit("The inner ear was lost when the crop was re-centered.")
    prob_image = sitk.GetImageFromArray(prob.transpose(2, 1, 0))
    prob_image.CopyInformation(ref)
    mask = sitk.GetImageFromArray(blob.transpose(2, 1, 0).astype(np.uint8))
    mask.CopyInformation(ref)
    sitk.WriteImage(prob_image, str(work / "inner_ear_prob.nii.gz"), True)
    sitk.WriteImage(mask, str(work / "inner_ear.nii.gz"), True)
    result = {"side": a.side, "center_lps": np.round(center, 2).tolist(), "volume_mm3": round(float(blob.sum() * SPACING ** 3), 1),
              "mean_probability": round(float(score), 3), "click_lps": a.click, "click_to_blob_mm": round(distance, 2)}
    (work / "inner_ear.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
