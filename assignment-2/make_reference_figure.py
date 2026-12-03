from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

CAT_NAMES = ["Mr. Cat", "Mr. Whiskers", "Moon", "Sun"]
CATS_DIR = Path("data/cats")
OUTPUT_PATH = Path("assets/reference_cats.jpg")
SQUARE_SIZE = (512, 512)

fig, axes = plt.subplots(1, len(CAT_NAMES), figsize=(10, 2.8))
for i, (ax, name) in enumerate(zip(axes, CAT_NAMES), start=1):
    img = Image.open(CATS_DIR / f"{i}.jpg").convert("RGB")
    img_sq = ImageOps.fit(img, SQUARE_SIZE, method=Image.Resampling.LANCZOS)
    ax.imshow(img_sq)
    ax.set_title(name, fontsize=11)
    ax.axis("off")

plt.tight_layout(pad=0.6)
plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved {OUTPUT_PATH} with labels: {CAT_NAMES}")
