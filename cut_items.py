"""Cut the items out of one picture, to check what the detector sees."""

import pathlib
import sys

from PIL import Image, ImageOps

from matcher import OVERLAP, cut_items, overlap

if len(sys.argv) != 2 or not pathlib.Path(sys.argv[1]).is_file():
    sys.exit("Usage: python cut_items.py path/to/picture.jpg")

path = pathlib.Path(sys.argv[1])
photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")

folder = pathlib.Path(__file__).parent / "data" / "crops" / path.stem
folder.mkdir(parents=True, exist_ok=True)

items = []
for label, box, crop in cut_items(photo):
    if not any(label == other and overlap(box, seen) > OVERLAP for other, seen, _ in items):
        items.append((label, box, crop))

for number, (label, box, crop) in enumerate(items, start=1):
    name = label.split(",")[0].replace(" ", "_")
    crop.save(folder / f"{number}_{name}.jpg")
    print(f"{number}. {name}")
print(f"{len(items)} saved in {folder}")