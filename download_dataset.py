from datasets import load_dataset
from pathlib import Path
import random

random.seed(42)

print("Loading Fashion Product Images dataset...")
ds = load_dataset("hgjun/fashion-product-images-small", split="train")

categories = {
    "shoes": lambda x: x["masterCategory"] == "Footwear" and x["subCategory"] == "Shoes",
    "bags": lambda x: x["masterCategory"] == "Accessories" and x["subCategory"] == "Bags",
    "watches": lambda x: x["masterCategory"] == "Accessories" and x["subCategory"] == "Watches",
}

for category, condition in categories.items():
    print(f"\nPreparing {category}...")
    selected = ds.filter(condition)
    selected = selected.shuffle(seed=42).select(range(60))

    for i, item in enumerate(selected):
        split = "train" if i < 50 else "validation"
        folder = Path("dataset") / split / category
        folder.mkdir(parents=True, exist_ok=True)

        image = item["image"].convert("RGB")
        image.save(folder / f"{category}_{i:03d}.jpg", quality=95)

    print(f"{category}: 50 training + 10 validation images")

print("\nDataset preparation complete!")
