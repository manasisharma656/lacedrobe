"""Lacedrobe server: takes an outfit picture and returns look-alike products and shop links."""

import io
from typing import Literal
import logging
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from matcher import DATA, match_outfit

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
STATIC = os.path.join(os.path.dirname(__file__), "static")

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Lacedrobe API", version="4.0")


def read_photo(data: bytes):
    try:
        photo = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
        if photo.width * photo.height > MAX_PIXELS:
            raise HTTPException(status_code=413, detail="That picture is too large.")
        return ImageOps.exif_transpose(photo).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="That file is not a usable JPG or PNG picture.")


@app.get("/")
def health_check():
    return {"status": "running"}


@app.post("/match-outfit")
def match_outfit_endpoint(file: UploadFile = File(...), gender: Literal["Women", "Men"] = Form("Women")):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Please use a picture under 8 MB.")
    photo = read_photo(data)
    try:
         return {"items": match_outfit(photo, gender)}
    except Exception:
        log.exception("Matching failed")
        raise HTTPException(status_code=500, detail="Something went wrong while reading the picture.")


@app.get("/demo-pins")
def demo_pins():
    names = sorted(os.listdir(os.path.join(STATIC, "demo_pins")))
    return [f"/app/demo_pins/{n}" for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]


app.mount("/images", StaticFiles(directory=DATA / "images"), name="images")
app.mount("/app", StaticFiles(directory=STATIC, html=True), name="app")