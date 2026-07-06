
# Fix bin-edge rounding by increasing interior margins
import numpy as np
import pandas as pd

eps_d = 0.05   # 0.05 mm -> avoids rounding to 0.00
eps_v = 0.005  # 0.005 cm3 -> avoids rounding to 0.000

# Re-sample diameter and volume again with safer margins
diam_bins = [(0, 10), (10, 20), (20, 30)]
diam_counts = [567, 297, 86]
diam_vals = []
for (lo, hi), c in zip(diam_bins, diam_counts):
    loi = lo + eps_d
    hii = hi - eps_d
    diam_vals.append(np.random.uniform(loi, hii, c))
diameter_mm = np.concatenate(diam_vals)

vol_bins = [(0, 0.52), (0.52, 4.19), (4.19, 14.14)]
vol_counts = [707, 188, 55]
vol_vals = []
for (lo, hi), c in zip(vol_bins, vol_counts):
    loi = lo + eps_v
    hii = hi - eps_v
    vol_vals.append(np.random.uniform(loi, hii, c))
volume_cm3 = np.concatenate(vol_vals)

np.random.shuffle(diameter_mm)
np.random.shuffle(volume_cm3)

df["diameter_mm"] = np.round(diameter_mm, 2)
df["volume_cm3"]  = np.round(volume_cm3, 3)

# Verify counts again
diam_cats = pd.cut(df["diameter_mm"], bins=pd.IntervalIndex.from_tuples(diam_bins, closed="right"))
vol_cats  = pd.cut(df["volume_cm3"],  bins=pd.IntervalIndex.from_tuples(vol_bins, closed="right"))
print("Diameter bin counts:", diam_cats.value_counts().sort_index().astype(int).to_dict())
print("Volume bin counts:",   vol_cats.value_counts().sort_index().astype(int).to_dict())

# Save updated files
csv_path = "/mnt/data/target_training_synthetic.csv"
xlsx_path = "/mnt/data/target_training_synthetic.xlsx"
df.to_csv(csv_path, index=False, encoding="utf-8")
df.to_excel(xlsx_path, index=False)
