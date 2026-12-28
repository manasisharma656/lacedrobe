import pathlib
import sys

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

DATA = pathlib.Path(__file__).parent / "data" / "fashion"
MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL)
model.to(device).eval()

photo = Image.open(sys.argv[1]).convert("RGB")
with torch.no_grad():
    batch = preprocess(photo).unsqueeze(0).to(device)
    query = model.encode_image(batch, normalize=True).cpu().numpy()[0]

embeddings = np.load(DATA / "embeddings.npy")
ids = np.load(DATA / "ids.npy")
scores = embeddings @ query
best = np.argsort(scores)[::-1][:5]

names = pd.read_csv(DATA / "catalogue.csv").set_index("id")["productDisplayName"]
sheet = Image.new("RGB", (1000, 266), "white")
for position, row in enumerate(best):
    product_id = ids[row]
    print(f"{scores[row]:.3f}  {names[product_id]}")
    picture = Image.open(DATA / "images" / f"{product_id}.jpg").convert("RGB")
    sheet.paste(picture.resize((200, 266)), (position * 200, 0))
sheet.save(DATA / "matches.jpg")