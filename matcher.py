import pathlib

import numpy as np
import open_clip
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from shop_links import build_shop_links

DATA = pathlib.Path(__file__).parent / "data" / "fashion"
DETECTOR = "valentinafeve/yolos-fashionpedia"
EMBEDDER = "hf-hub:Marqo/marqo-fashionSigLIP"

device = "mps" if torch.backends.mps.is_available() else "cpu"
processor = AutoImageProcessor.from_pretrained(DETECTOR)
detector = AutoModelForObjectDetection.from_pretrained(DETECTOR).eval()
embedder, _, preprocess = open_clip.create_model_and_transforms(EMBEDDER)
embedder.to(device).eval()

embeddings = np.load(DATA / "embeddings.npy")
ids = np.load(DATA / "ids.npy")
products = pd.read_csv(DATA / "catalogue.csv").set_index("id").fillna("")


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
    return [
        (detector.config.id2label[label], photo.crop(box))
        for label, (score, box) in best.items()
    ]


def find_matches(crop, count=5):
    with torch.no_grad():
        batch = preprocess(crop).unsqueeze(0).to(device)
        query = embedder.encode_image(batch, normalize=True).cpu().numpy()[0]
    scores = embeddings @ query
    return [(int(ids[row]), float(scores[row])) for row in np.argsort(scores)[::-1][:count]]


def match_outfit(photo):
    results = []
    for item, crop in cut_items(photo):
        matches = find_matches(crop)
        top = products.loc[matches[0][0]]
        query = f"{top['gender']} {top['baseColour']} {top['articleType']}"
        results.append({
            "item": item,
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