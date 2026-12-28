import pathlib
import sys

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

DATA = pathlib.Path(__file__).parent / "data" / "fashion"
MODEL = "hf-hub:Marqo/marqo-fashionSigLIP"
BATCH = 64

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(MODEL)
model.to(device).eval()

products = pd.read_csv(DATA / "catalogue.csv")
if len(sys.argv) > 1:
    products = products.head(int(sys.argv[1]))

vectors = []
for start in range(0, len(products), BATCH):
    ids = products["id"].iloc[start:start + BATCH]
    images = [preprocess(Image.open(DATA / "images" / f"{i}.jpg").convert("RGB")) for i in ids]
    with torch.no_grad():
        output = model.encode_image(torch.stack(images).to(device), normalize=True)
    vectors.append(output.cpu().numpy())
    print(f"{start + len(ids)} / {len(products)}")

embeddings = np.vstack(vectors)
np.save(DATA / "embeddings.npy", embeddings)
np.save(DATA / "ids.npy", products["id"].to_numpy())
print("Saved", embeddings.shape)