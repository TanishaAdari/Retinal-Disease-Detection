"""Quick script to check dataset distribution"""
import os
from pathlib import Path

script_dir = Path(__file__).parent
dataset_dir = script_dir / "datasets" / "retinal_4class"

print("=" * 60)
print("DATASET DISTRIBUTION")
print("=" * 60)

total = 0
for folder in sorted(dataset_dir.iterdir()):
    if folder.is_dir():
        count = len(list(folder.glob("*.*")))
        total += count
        print(f"{folder.name:25s}: {count:5d} images")

print("=" * 60)
print(f"{'TOTAL':25s}: {total:5d} images")
print("=" * 60)
