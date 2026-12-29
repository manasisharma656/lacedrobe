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
THRESHOLD = 0.3       # how sure the detector must be
OVERLAP = 0.5         # boxes of one type sharing more than this are one item
VOTERS = 30           # how many nearest products vote on the item type
SHARPNESS = 30        # higher means closer products count for much more
MIN_AREA = 0.02       # ignore boxes smaller than this share of the picture
CLOSE_UP = 0.5        # a box this big means the picture is a close-up
NOT_SOLD = {"headband", "glove", "sock", "tights", "leg warmer", "hood", "umbrella", "tie"}
FIXED_BY_DETECTOR = {"bag": "bag", "shoe": "shoes"}  # the detector is trusted on these
ACCESSORIES = {"bag", "earrings", "necklace", "belt", "watch", "bracelet"}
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
usable = (
    (in_order["subCategory"] != "Loungewear and Nightwear").to_numpy()
    & ~np.isin(ids, BROKEN_IDS)
    & ~for_kids.to_numpy()
)
# which products can be shown, and how many there are of each type
allowed = {g: usable & in_order["gender"].isin([g, "Unisex"]).to_numpy() for g in ["Women", "Men"]}
type_counts = {g: collections.Counter(types[allowed[g]]) for g in allowed}


def too_poor(crop):
    """True for crops that are tiny or one flat colour."""
    return min(crop.size) < 20 or ImageStat.Stat(crop.convert("L")).stddev[0] < 8


def overlap(a, b):
    """How much of the smaller box is shared: 0 is none, 1 is all of it."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / smaller if smaller else 0


def cut_items(photo):
    """Return [(detector label, box, crop), ...], most confident first."""
    with torch.no_grad():
        outputs = detector(**processor(images=photo, return_tensors="pt"))
    found = processor.post_process_object_detection(
        outputs, threshold=THRESHOLD, target_sizes=[(photo.height, photo.width)]
    )[0]
    items = []
    detections = zip(found["scores"].tolist(), found["labels"].tolist(), found["boxes"].tolist())
    for score, label, box in sorted(detections, reverse=True):
        if label >= 27:  # parts such as sleeves and collars
            continue
        name = detector.config.id2label[label].split(",")[0]
        area = (box[2] - box[0]) * (box[3] - box[1]) / (photo.width * photo.height)
        if name in NOT_SOLD or area < MIN_AREA:
            continue
        crop = photo.crop(box)
        if not too_poor(crop):
            items.append((name, box, crop))
    return items


def vote_type(scores, gender):
    """Closer products count for more, and rare types are not drowned out."""
    order = np.argsort(scores)[::-1][:VOTERS]
    votes = collections.defaultdict(float)
    for row in order:
        closeness = np.exp((scores[row] - scores[order[0]]) * SHARPNESS)
        votes[types[row]] += closeness / type_counts[gender][types[row]] ** 0.5
    return max(votes, key=votes.get)


def find_matches(crop, gender="Women", count=5, item_type=None):
    """Return (item type, [(product id, score), ...])."""
    with torch.no_grad():
        batch = preprocess(crop).unsqueeze(0).to(device)
        query = embedder.encode_image(batch, normalize=True).cpu().numpy()[0]
    scores = np.where(allowed[gender], embeddings @ query, -1.0)

    if item_type is None:
        item_type = vote_type(scores, gender)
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


def match_outfit(photo, gender="Women"):
    results = []
    kept = []  # (item type, box) of the items already listed
    for detected, box, crop in cut_items(photo):
        fixed = FIXED_BY_DETECTOR.get(detected)
        item_type, matches = find_matches(crop, gender, item_type=fixed)
        area = (box[2] - box[0]) * (box[3] - box[1]) / (photo.width * photo.height)
        if not fixed and item_type in ACCESSORIES and area < CLOSE_UP:
            continue  # a small piece of clothing that only looks like an accessory
        if any(item_type == other and overlap(box, seen) > OVERLAP for other, seen in kept):
            continue  # the same item boxed twice
        kept.append((item_type, box))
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