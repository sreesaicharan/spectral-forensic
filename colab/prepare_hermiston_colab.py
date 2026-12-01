# %% [markdown]
# # Spectral Forensics: Colab data-preparation notebook
# Run this once in Google Colab. It turns the raw Hermiston MATLAB file into
# fast NumPy arrays, which you then download and place in `dataset/processed/`.
# Each `# %%` block is one notebook cell (paste them into Colab, or upload this
# file to Colab and use "Open as notebook").

# %% Cell 1: install the libraries (Colab already has most of them)
# %pip install -q scipy numpy matplotlib

# %% Cell 2: upload the Hermiston .mat file from the CITIUS download
from google.colab import files  # only available inside Colab
uploaded = files.upload()        # choose the Hermiston .mat file
print("Uploaded:", list(uploaded))

# %% Cell 3: read the file and inspect it before anything else
import json, os
import numpy as np
from scipy.io import loadmat

mat_file = next(name for name in uploaded if name.endswith(".mat"))
raw = {k: v for k, v in loadmat(mat_file).items() if not k.startswith("__")}
for key, value in raw.items():
    print(f"{key:20s} shape={getattr(value, 'shape', None)} dtype={getattr(value, 'dtype', None)}")

# %% Cell 4: choose the variables (edit these names if the printout differs)
# The two 3-D arrays are the two dates; the 2-D array is the ground truth.
cubes = sorted(k for k, v in raw.items() if getattr(v, "ndim", 0) == 3)
maps = [k for k, v in raw.items() if getattr(v, "ndim", 0) == 2]
T1_KEY, T2_KEY = cubes[0], cubes[1]
GT_KEY = maps[0]
print("Using:", T1_KEY, T2_KEY, GT_KEY)

# %% Cell 5: orient to (height, width, bands) and check for invalid values
def orient(cube, bands=242):
    if cube.shape[2] != bands:
        for axis in range(3):
            if cube.shape[axis] == bands:
                cube = np.moveaxis(cube, axis, 2)
                break
    return cube.astype(np.float32)

t1 = orient(raw[T1_KEY]); t2 = orient(raw[T2_KEY])
gt = np.asarray(raw[GT_KEY])
if gt.shape != t1.shape[:2]:
    gt = gt.T
print("T1", t1.shape, "T2", t2.shape, "GT", gt.shape)
print("NaN/inf in T1:", int((~np.isfinite(t1)).sum()), " in T2:", int((~np.isfinite(t2)).sum()))
classes, counts = np.unique(gt, return_counts=True)
print("Class counts:", dict(zip(classes.tolist(), counts.tolist())))

# %% Cell 6: quick visual check (both dates as false colour, plus the reference map)
import matplotlib.pyplot as plt

def false_colour(cube):
    idx = [int(0.8 * (cube.shape[2] - 1)), int(0.5 * (cube.shape[2] - 1)), int(0.2 * (cube.shape[2] - 1))]
    rgb = cube[:, :, idx].astype(float)
    lo, hi = np.percentile(rgb, [2, 98])
    return np.clip((rgb - lo) / (hi - lo), 0, 1)

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(false_colour(t1)); ax[0].set_title("Date 1")
ax[1].imshow(false_colour(t2)); ax[1].set_title("Date 2")
ax[2].imshow(gt > 0, cmap="gray"); ax[2].set_title("Reference change")
for a in ax: a.axis("off")
plt.show()

# %% Cell 7: save processed arrays and metadata, then download them
os.makedirs("processed", exist_ok=True)
np.save("processed/hermiston_t1.npy", t1)
np.save("processed/hermiston_t2.npy", t2)
np.save("processed/ground_truth.npy", gt.astype(np.uint8))
meta = {
    "name": "Hermiston", "sensor": "Hyperion (EO-1)",
    "acquisition_dates": {"t1": "2004-05-01", "t2": "2007-05-08"},
    "shape_height_width_bands": list(t1.shape),
    "changed_pixels": int(np.count_nonzero(gt)),
    "total_pixels": int(gt.size),
    "class_counts": {str(int(c)): int(n) for c, n in zip(classes, counts)},
    "mat_keys_used": {"t1": T1_KEY, "t2": T2_KEY, "ground_truth": GT_KEY},
    "licence": "CC BY 4.0, CITIUS (Universidade de Santiago de Compostela)",
    "dataset_page": "https://citius.usc.es/t/17",
}
with open("processed/metadata.json", "w") as fh:
    json.dump(meta, fh, indent=2)

# %% Cell 8: zip and download (unzip into dataset/processed/ on your computer)
import shutil
shutil.make_archive("hermiston_processed", "zip", "processed")
files.download("hermiston_processed.zip")
