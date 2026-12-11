"""CPU Fhard target extraction used to supervise the differentiable student."""
from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def _gray(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("L").resize((size, size), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.float32) / 255.0


def extract_fhard(gray: np.ndarray) -> np.ndarray:
    """Return [I,S,U,V,D] in float32, with white background convention.

    I is ink probability, S is a one-pixel skeleton, U/V are the skeleton's
    doubled local orientation components, and D is signed distance normalized
    by image size (positive inside ink). Empty images are rejected explicitly.
    """
    if gray.ndim != 2 or gray.shape[0] != gray.shape[1]:
        raise ValueError(f"expected square grayscale image, got {gray.shape}")
    ink = 1.0 - np.clip(gray, 0.0, 1.0)
    mask = ink >= 0.5
    if not mask.any():
        raise ValueError("Fhard target is empty")
    skeleton = skeletonize(mask)
    if not skeleton.any():
        raise ValueError("Fhard skeleton is empty")
    yy, xx = np.gradient(ink.astype(np.float32))
    # The tangent is perpendicular to the image gradient. Orientations are
    # doubled so the sign ambiguity of an unoriented stroke disappears.
    theta = np.arctan2(yy, xx) + np.pi / 2.0
    u = np.cos(2.0 * theta) * skeleton
    v = np.sin(2.0 * theta) * skeleton
    signed = distance_transform_edt(mask) - distance_transform_edt(~mask)
    signed = np.clip(signed / float(gray.shape[0]), -1.0, 1.0)
    return np.stack((ink, skeleton.astype(np.float32), u, v, signed.astype(np.float32)))


def build_cache(csv_path: str, image_root: str, out_dir: str, size: int,
                max_rows: int = 0) -> dict:
    """Build an auditable NPZ target cache from image paths in a CSV."""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8")))
    if max_rows:
        rows = rows[:max_rows]
    if not rows:
        raise ValueError("CSV contains no rows")
    root = Path(image_root)
    targets = []
    kept_rows = []
    rejected = []
    for index, row in enumerate(rows):
        path = Path(row["image_path"])
        path = path if path.is_absolute() else root / path
        try:
            targets.append(extract_fhard(_gray(path, size)))
            kept_rows.append(row)
        except (FileNotFoundError, OSError, ValueError) as error:
            rejected.append({"row": index, "path": str(path), "error": str(error)})
    if not targets:
        raise RuntimeError("all rows were rejected while building Fhard cache")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_array = np.asarray(targets, dtype=np.float32)
    np.save(out / "targets.npy", target_array)
    np.save(out / "valid_bitmap.npy", np.ones(len(targets), dtype=np.bool_))
    manifest = {
        "version": 1,
        "size": size,
        "channels": ["I", "S", "U_tilde", "V_tilde", "D"],
        "shape": list(target_array.shape),
        "source_csv": str(Path(csv_path)),
        "source_root": str(root),
        "accepted": len(kept_rows),
        "rejected": rejected,
        "rows": kept_rows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest

