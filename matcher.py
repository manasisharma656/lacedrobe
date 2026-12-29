import collections
import pathlib

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import ImageStat
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from shop_links import build_shop_links

DATA = pathlib.Path(__file__).parent / "data" / "fashion"
DETECTOR = "valentinafeve/yolos-fashionpedia"
EMBEDDER = "hf-hub:Marqo/marqo-fashionSigLIP"

BROKEN_IDS = [44998]  # catalogue pictures that are completely blank
VOTERS = 15           # how many nearest products vote on the item type
TYPES = {
    "top": ["Tops", "Tshirts", "Shirts", "Tunics", "Sweaters", "Sweatshirts"],
    "jacket": ["Jackets", "Blazers", "Waistcoat", "Shrug"],
    "bottoms": ["Jeans", "Trousers", "Leggings", "Track Pants", "Jeggings", "Capris", "Skirts", "Shorts"],
    "dress": ["Dresses", "Jumpsuit"],
    "bag": ["Handbags", "Clutches", "Backpacks"],
    "shoes": ["Heels", "Sandals", "Flats", "Casual Shoes", "Sports Shoes", "Formal Shoes", "Flip Flops"],
    "scarf": ["Scarves", "Stoles", "Mufflers"],
    "earrings": ["Earrings"],
    "necklace": ["Pendant", "Necklace and Chains"],
    "bracelet": ["Bangle", "Bracelet"],
    "watch": ["Watches"],
    "sunglasses": ["Sunglasses"],
    "belt": ["Belts"],
    "hat": ["Caps", "Hat"],
}
TYPE_OF = {article: name for name, articles in TYPES.items() for article in articles}

device = "mps" if torch.backends.mps.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(DETECTOR)
detector = AutoModelForObjectDetection.from_pretrained(DETECTOR).eval()
embedder, _, preprocess = open_clip.create_model_and_transforms(EMBEDDER)
embedder.to(device).eval()

embeddings = np.load(DATA / "embeddings.npy")
ids = np.load(DATA / "ids.npy")
products = pd.read_csv(DATA / "catalogue.csv").set_index("id").fillna("")

in_order = products.loc[ids]  # same order as the embeddings
names = in_order["productDisplayName"].to_numpy()
types = in_order["articleType"].map(TYPE_OF).fillna("").to_numpy()
label = in_order["productDisplayName"]
for_kids = label.str.contains(r"\b(?:kids|kidswear|girl|girls|boy|boys)\b", case=False) & ~label.str.contains("Women")
allowed = (
    in_order["gender"].isin(["Women", "Unisex"]).to_numpy()
    & (in_order["subCategory"] != "Loungewear and Nightwear").to_numpy()
    & ~np.isin(ids, BROKEN_IDS)
    & ~for_kids.to_numpy()
)


def too_poor(crop):
    """True for crops that are tiny or one flat colour."""
    return min(crop.size) < 20 or ImageStat.Stat(crop.convert("L")).stddev[0] < 8


def cut_items(photo):
    with torch.no_grad():
        outputs = detector(**processor(images=photo, return_tensors="pt"))
    found = processor.post_process_object_detection(
        outputs, threshold=0.5, target_sizes=[(photo.height, photo.width)]
    )[0]
    best = {}
    for score, label, box in zip(found["scores"], found["labels"], found["boxes"]):
        label = label.item()
        if label < 27 and (label not in best or score > best[label][0]):
            best[label] = (score.item(), box.tolist())
    crops = [(detector.config.id2label[label], photo.crop(box)) for label, (score, box) in best.items()]
    return [(item, crop) for item, crop in crops if not too_poor(crop)]


def find_matches(crop, count=5):
    """Return (item type, [(product id, score), ...])."""
    with torch.no_grad():
        batch = preprocess(crop).unsqueeze(0).to(device)
        query = embedder.encode_image(batch, normalize=True).cpu().numpy()[0]
    scores = np.where(allowed, embeddings @ query, -1.0)

    nearest = np.argsort(scores)[::-1][:VOTERS]
    item_type = collections.Counter(types[row] for row in nearest).most_common(1)[0][0]
    if item_type:
        scores = np.where(types == item_type, scores, -1.0)

    matches, seen = [], set()
    for row in np.argsort(scores)[::-1]:
        if scores[row] < 0 or len(matches) == count:
            break
        if names[row] not in seen:
            seen.add(names[row])
            matches.append((int(ids[row]), float(scores[row])))
    return item_type, matches


def match_outfit(photo):
    results = []
    for detected, crop in cut_items(photo):
        item_type, matches = find_matches(crop)
        top = products.loc[matches[0][0]]
        query = f"{top['gender']} {top['baseColour']} {top['articleType']}"
        results.append({
            "item": item_type or detected,
            "matches": [
                {
                    "name": products.loc[product_id]["productDisplayName"],
                    "score": round(score, 3),
                    "image": f"/images/{product_id}.jpg",
                }
                for product_id, score in matches
            ],
            "shop_links": build_shop_links(query),
        })
    return results