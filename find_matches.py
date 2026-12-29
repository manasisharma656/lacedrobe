"""Find look-alike products for one cropped item and save them as a picture."""

import pathlib
import sys

from PIL import Image, ImageOps

from matcher import DATA, find_matches, products

if len(sys.argv) != 2 or not pathlib.Path(sys.argv[1]).is_file():
    sys.exit("Usage: python find_matches.py path/to/item.jpg")

photo = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")
item_type, matches = find_matches(photo)
print("Type:", item_type or "unknown")

sheet = Image.new("RGB", (1000, 266), "white")
for position, (product_id, score) in enumerate(matches):
    print(f"{score:.3f}  {products.loc[product_id]['productDisplayName']}")
    picture = Image.open(DATA / "images" / f"{product_id}.jpg").convert("RGB")
    sheet.paste(picture.resize((200, 266)), (position * 200, 0))
sheet.save(DATA / "matches.jpg")
print("Saved", DATA / "matches.jpg")