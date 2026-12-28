import pathlib
import sys

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL = "valentinafeve/yolos-fashionpedia"

processor = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModelForObjectDetection.from_pretrained(MODEL).eval()

path = pathlib.Path(sys.argv[1])
photo = Image.open(path).convert("RGB")

with torch.no_grad():
    outputs = model(**processor(images=photo, return_tensors="pt"))

found = processor.post_process_object_detection(
    outputs, threshold=0.5, target_sizes=[(photo.height, photo.width)]
)[0]

best = {}
for score, label, box in zip(found["scores"], found["labels"], found["boxes"]):
    label = label.item()
    if label < 27 and (label not in best or score > best[label][0]):
        best[label] = (score.item(), box.tolist())

folder = pathlib.Path(__file__).parent / "data" / "crops" / path.stem
folder.mkdir(parents=True, exist_ok=True)

for label, (score, box) in best.items():
    name = model.config.id2label[label].split(",")[0].replace(" ", "_")
    photo.crop(box).save(folder / f"{name}.jpg")
    print(f"{name}  {score:.2f}")
print("Saved in", folder)