"""structure_picker: what a volume holds, the quick sets, and the copy a choice loads.

    python3 scripts/study_gui/test_structure_picker.py
"""
import pathlib
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import structure_picker as sp  # noqa: E402

COLORS = {"bone": (255, 249, 219), "canal": (190, 110, 170), "cpa": (214, 140, 190), "stem": (205, 120, 105),
          "cbl": (175, 150, 205), "lab": (91, 123, 91)}


def make_volume(root):
    folder = root / "resources" / "volumes" / "case_0p200mm"
    folder.mkdir(parents=True)
    (root / "ADF").mkdir()
    for k in range(4):
        rgba = np.zeros((6, 6, 4), np.uint8)
        for column, name in enumerate(COLORS):
            rgba[:, column] = [*COLORS[name], 255]
        rgba[0] = 0  # one empty row
        Image.fromarray(rgba, "RGBA").save(folder / f"plane00{k}.png")
    (folder / "otic_capsule.npz").write_bytes(b"x")
    adf = root / "ADF" / "volume_case_0p200mm.yaml"
    adf.write_text("volumes: [VOLUME v]\nVOLUME v:\n  name: v\n  images:\n    path: ../resources/volumes/case_0p200mm\n"
                   "    prefix: plane00\n    format: png\n    count: 4\n  shaders:\n    path: ./shaders/dvr/\n")
    return adf, folder


def test_structures_and_quick_sets():
    with tempfile.TemporaryDirectory() as tmp:
        adf, folder = make_volume(pathlib.Path(tmp))
        held = sp.structures_in(adf)
        assert held[0]["hex"] == sp.BONE_HEX and held[0]["voxels"] == 4 * 5
        by_hex = {s["hex"]: s["name"] for s in held}
        assert by_hex[sp.TUMOR_HEX] == "Tumor: canal part" and by_hex[sp.TUMOR_CPA_HEX] == "Tumor: CPA part"
        assert by_hex[sp.BRAINSTEM_HEX] == "Brainstem" and by_hex[sp.CEREBELLUM_HEX] == "Cerebellum"
        assert (folder / sp.INDEX_NAME).is_file() and sp.structures_in(adf) == held  # second read is the cache
        assert sp.quick_set("All", held) == [] and sp.quick_set("Translabyrinthine", held) == []
        assert set(sp.quick_set("Retrosigmoid", held)) == {sp.TUMOR_CPA_HEX, sp.BRAINSTEM_HEX, sp.CEREBELLUM_HEX}
        # a set only touches what the volume holds
        assert sp.quick_set("Retrosigmoid", [s for s in held if s["hex"] != sp.BRAINSTEM_HEX]) == [
            sp.TUMOR_CPA_HEX, sp.CEREBELLUM_HEX]


def test_loaded_copy():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        adf, folder = make_volume(root)
        sp.LOADED_DIR = root / "resources" / "volumes" / "_loaded"
        before = {p.name: p.read_bytes() for p in folder.glob("plane00*.png")}
        assert sp.loaded_adf(adf, []) == adf.resolve()
        assert sp.loaded_adf(adf, [sp.BONE_HEX]) == adf.resolve()  # bone always loads
        out = sp.loaded_adf(adf, sp.QUICK_SETS["Retrosigmoid"])
        assert out != adf and out.parent == adf.parent and out.name.startswith("loaded_")
        held = {s["hex"]: s["voxels"] for s in sp.structures_in(out)}
        assert set(held) == {sp.BONE_HEX, sp.TUMOR_HEX, "5b7b5b"} and held[sp.BONE_HEX] == 20
        _, _, out_folder, paths = sp.volume_block(out)
        assert len(paths) == 4 and (out_folder / "otic_capsule.npz").is_symlink()
        assert "./shaders/dvr/" in out.read_text()
        assert {p.name: p.read_bytes() for p in folder.glob("plane00*.png")} == before  # the stored volume is untouched
        stamp = (out_folder / "plane000.png").stat().st_mtime_ns
        assert sp.loaded_adf(adf, sp.QUICK_SETS["Retrosigmoid"]) == out
        assert (out_folder / "plane000.png").stat().st_mtime_ns == stamp  # reused, not rewritten


if __name__ == "__main__":
    test_structures_and_quick_sets()
    test_loaded_copy()
    print("structure_picker: ok")
