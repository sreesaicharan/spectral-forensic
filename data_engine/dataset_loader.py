"""Loading the Hermiston (or any compatible) bi-temporal hyperspectral dataset.

Two input formats are supported:

1. processed/  NumPy files written by prepare_dataset.py (fast, used by the app)
     hermiston_t1.npy, hermiston_t2.npy, ground_truth.npy, metadata.json
2. raw/        the MATLAB .mat file exactly as downloaded from the CITIUS page

For .mat files the variable names can be set explicitly in config.json
(dataset.mat_keys). If they are not set, the loader looks for two 3-D cubes
(sorted by name, so names that contain the dates keep time order) and one
2-D ground-truth map.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .preprocessing import DataValidationError

PROCESSED_NAMES = {
    "t1": "hermiston_t1.npy",
    "t2": "hermiston_t2.npy",
    "ground_truth": "ground_truth.npy",
}


def is_processed(path) -> bool:
    p = Path(path)
    return all((p / name).exists() for name in PROCESSED_NAMES.values())


def _orient_cube(cube: np.ndarray, expected_bands: int | None) -> np.ndarray:
    """Return the cube as (height, width, bands)."""
    if cube.ndim != 3:
        raise DataValidationError(f"Expected a 3-D cube, got shape {cube.shape}.")
    if expected_bands and cube.shape[2] != expected_bands:
        for axis in range(3):
            if cube.shape[axis] == expected_bands:
                cube = np.moveaxis(cube, axis, 2)
                break
    return np.asarray(cube, dtype=np.float32)


def _orient_map(gt: np.ndarray, shape: tuple) -> np.ndarray:
    if gt.shape == shape:
        return gt
    if gt.shape == shape[::-1]:
        return gt.T
    raise DataValidationError(f"Ground-truth shape {gt.shape} does not match scene {shape}.")


def _read_hdf5(file: Path) -> dict:
    try:
        import h5py
    except ImportError as exc:
        raise DataValidationError(
            f"{file.name} is a MATLAB v7.3 file. Install h5py (pip install h5py) to read it."
        ) from exc
    out = {}
    with h5py.File(file, "r") as fh:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "biuf":
                # HDF5 stores MATLAB column-major arrays with reversed axes.
                out[name.split("/")[-1]] = np.asarray(obj).T
        fh.visititems(visit)
    return out


def _read_arrays(file: Path) -> dict:
    from scipy.io import loadmat

    try:
        raw = loadmat(file)
    except NotImplementedError:
        return _read_hdf5(file)
    return {
        k: np.asarray(v)
        for k, v in raw.items()
        if not k.startswith("__") and isinstance(v, np.ndarray) and v.dtype.kind in "biuf"
    }


def _pick_ground_truth_key(maps: dict, shape: tuple) -> str:
    preferred = [k for k in maps if any(tag in k.lower() for tag in ("gt", "truth", "label", "change"))]
    for key in preferred + list(maps):
        if maps[key].shape in (shape, shape[::-1]):
            return key
    raise DataValidationError(f"No 2-D ground-truth map matches the scene shape {shape}.")


def read_raw_mat(file, expected_bands: int | None = None, mat_keys: dict | None = None):
    """Read one raw .mat file. Returns (t1, t2, ground_truth_raw_classes, info)."""
    file = Path(file)
    arrays = _read_arrays(file)
    if mat_keys:
        t1_raw, t2_raw, gt_raw = (arrays[mat_keys[k]] for k in ("t1", "t2", "ground_truth"))
        used = dict(mat_keys)
    else:
        cubes = {k: v for k, v in arrays.items() if v.ndim == 3}
        maps = {k: v for k, v in arrays.items() if v.ndim == 2}
        if len(cubes) != 2:
            raise DataValidationError(
                f"Expected two 3-D hyperspectral cubes in {file.name}, found {sorted(cubes)}. "
                "Set dataset.mat_keys in config.json using the variable names from the readme."
            )
        if not maps:
            raise DataValidationError(f"No 2-D ground-truth map found in {file.name}.")
        k1, k2 = sorted(cubes)
        t1_raw, t2_raw = cubes[k1], cubes[k2]
        gt_key = _pick_ground_truth_key(maps, t1_raw.shape[:2])
        gt_raw = maps[gt_key]
        used = {"t1": k1, "t2": k2, "ground_truth": gt_key}

    t1 = _orient_cube(t1_raw, expected_bands)
    t2 = _orient_cube(t2_raw, expected_bands)
    gt = _orient_map(np.asarray(gt_raw), t1.shape[:2])
    info = {"source_file": file.name, "mat_keys": used}
    return t1, t2, gt, info


def _first_mat(folder: Path) -> Path:
    mats = sorted(folder.rglob("*.mat"))
    if not mats:
        raise FileNotFoundError(
            f"No .mat file in '{folder}'. Download the Hermiston dataset and place it there."
        )
    return mats[0]


def _named_array(arrays: dict, ndim: int, expected_bands: int | None = None) -> tuple[str, np.ndarray]:
    """Choose the largest numeric array of the requested dimensionality."""
    candidates = [(key, value) for key, value in arrays.items() if value.ndim == ndim]
    if ndim == 3 and expected_bands:
        with_band_axis = [
            (key, value) for key, value in candidates if expected_bands in value.shape
        ]
        if with_band_axis:
            candidates = with_band_axis
    if not candidates:
        raise DataValidationError(f"No numeric {ndim}-D array found in MATLAB file.")
    return max(candidates, key=lambda item: item[1].size)


def read_raw_folder(folder, expected_bands: int | None = None, mat_keys: dict | None = None):
    """Read Hermiston when its two dates and reference map are separate files.

    The public Hermiston archive stores the 2004 cube, 2007 cube, and
    five-class reference map in separate MATLAB files. Files are located
    recursively, so the archive may remain inside its extracted directory.
    A single combined MAT file continues to use :func:`read_raw_mat`.
    """
    folder = Path(folder)
    mats = sorted(folder.rglob("*.mat"))
    if not mats:
        raise FileNotFoundError(f"No .mat files found under '{folder}'.")

    by_name = {file.name.casefold(): file for file in mats}
    t1_file = next((p for name, p in by_name.items() if "hermiston" in name and "2004" in name), None)
    t2_file = next((p for name, p in by_name.items() if "hermiston" in name and "2007" in name), None)
    gt_file = next((p for name, p in by_name.items()
                    if "hermiston" in name and ("rdchanges" in name or "gt" in name or "truth" in name)), None)

    if t1_file is not None and t2_file is not None and gt_file is not None:
        arrays1, arrays2, arrays_gt = _read_arrays(t1_file), _read_arrays(t2_file), _read_arrays(gt_file)
        key1, raw1 = _named_array(arrays1, 3, expected_bands)
        key2, raw2 = _named_array(arrays2, 3, expected_bands)
        key_gt, raw_gt = _named_array(arrays_gt, 2)
        t1 = _orient_cube(raw1, expected_bands)
        t2 = _orient_cube(raw2, expected_bands)
        gt = _orient_map(np.asarray(raw_gt), t1.shape[:2])
        info = {
            "source_files": {"t1": str(t1_file), "t2": str(t2_file), "ground_truth": str(gt_file)},
            "mat_keys": {"t1": key1, "t2": key2, "ground_truth": key_gt},
        }
        return t1, t2, gt, info

    # Preserve support for a single MAT file that contains both cubes and GT.
    if len(mats) == 1:
        return read_raw_mat(mats[0], expected_bands, mat_keys)
    raise DataValidationError(
        "Could not identify separate Hermiston 2004, 2007, and reference-map files under "
        f"'{folder}'. Found MAT files: {[p.name for p in mats[:12]]}."
    )


def load_dataset(path, expected_bands: int | None = None, mat_keys: dict | None = None):
    """Contract function: return (t1, t2, ground_truth).

    ground_truth is binary uint8 (1 = changed). Multi-class labels stay in
    metadata.json when the dataset is prepared.
    """
    p = Path(path)
    if is_processed(p):
        t1 = np.load(p / PROCESSED_NAMES["t1"]).astype(np.float32)
        t2 = np.load(p / PROCESSED_NAMES["t2"]).astype(np.float32)
        gt = np.load(p / PROCESSED_NAMES["ground_truth"])
    else:
        if p.is_file():
            t1, t2, gt, _ = read_raw_mat(p, expected_bands, mat_keys)
        else:
            t1, t2, gt, _ = read_raw_folder(p, expected_bands, mat_keys)
    return t1, t2, (np.asarray(gt) > 0).astype(np.uint8)


def load_metadata(path) -> dict:
    meta_file = Path(path) / "metadata.json"
    if meta_file.exists():
        with open(meta_file, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def export_processed(raw_dir, out_dir, expected_bands: int | None = 242,
                     mat_keys: dict | None = None, name: str = "Hermiston") -> dict:
    """Read the raw .mat file and save NumPy arrays plus metadata.json.

    This is the 'Colab step' from the plan: it runs once, and every later run
    loads the fast .npy files instead of re-parsing the MATLAB file.
    """
    raw_path = Path(raw_dir)
    if raw_path.is_file():
        t1, t2, gt_raw, info = read_raw_mat(raw_path, expected_bands, mat_keys)
    else:
        t1, t2, gt_raw, info = read_raw_folder(raw_path, expected_bands, mat_keys)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / PROCESSED_NAMES["t1"], t1)
    np.save(out / PROCESSED_NAMES["t2"], t2)
    np.save(out / PROCESSED_NAMES["ground_truth"], np.asarray(gt_raw).astype(np.uint8))

    classes, counts = np.unique(gt_raw, return_counts=True)
    h, w, b = t1.shape
    meta = {
        "name": name,
        "sensor": "Hyperion (EO-1)",
        "acquisition_dates": {"t1": "2004-05-01", "t2": "2007-05-08"},
        "shape_height_width_bands": [h, w, b],
        "total_pixels": int(h * w),
        "changed_pixels": int(np.count_nonzero(gt_raw)),
        "class_counts": {str(int(c)): int(n) for c, n in zip(classes, counts)},
        "source_file": info.get("source_file", info.get("source_files")),
        "mat_keys_used": info["mat_keys"],
        "licence": "CC BY 4.0, CITIUS (Universidade de Santiago de Compostela)",
        "dataset_page": "https://citius.usc.es/t/17",
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return meta
