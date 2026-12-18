import pandas as pd
import shutil
from pathlib import Path

# ================= CONFIG =================
BASE_DIR = Path(__file__).parent
ODIR_DIR = BASE_DIR / "datasets" / "retinal" / "ODIR-5K" / "ODIR-5K"
IMAGE_DIR = ODIR_DIR / "Training Images"
CSV_PATH = ODIR_DIR / "full_df.csv"

OUTPUT_DIR = BASE_DIR / "datasets" / "retinal_4class"

CLASS_MAP = {
    "N": "Normal",
    "D": "Diabetic_Retinopathy",
    "G": "Glaucoma",
    "A": "AMD"
}
# =========================================

print("=" * 60)
print("SPLITTING ODIR-5K INTO 4 CLASSES (LEFT + RIGHT)")
print("=" * 60)

# Create output folders
for cls in CLASS_MAP.values():
    (OUTPUT_DIR / cls).mkdir(parents=True, exist_ok=True)

# Load CSV
df = pd.read_csv(CSV_PATH)
df = df[["ID", "N", "D", "G", "A"]]

def get_class(row):
    if row["D"] == 1:
        return "D"
    elif row["G"] == 1:
        return "G"
    elif row["A"] == 1:
        return "A"
    elif row["N"] == 1:
        return "N"
    else:
        return None

df["class"] = df.apply(get_class, axis=1)
df = df.dropna()

copied = 0
skipped = 0

for _, row in df.iterrows():
    for eye in ["left", "right"]:
        img_name = f"{row['ID']}_{eye}.jpg"
        src = IMAGE_DIR / img_name

        if not src.exists():
            skipped += 1
            continue

        dst = OUTPUT_DIR / CLASS_MAP[row["class"]] / img_name
        shutil.copy(src, dst)
        copied += 1

print(f"\n✅ Images copied: {copied}")
print(f"⚠ Skipped (missing images): {skipped}")
print(f"📁 Output folder: {OUTPUT_DIR}")
print("\n🎉 ODIR-5K successfully split into 4 classes!")

