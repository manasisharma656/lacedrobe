"""
main.py
-------
The API server. Takes outfit images (Pinterest pin image links, or
uploaded photos), finds the fashion items in each with a free vision AI,
and returns shopping links for every item.

How to run (from the project folder, with (venv) showing):
    uvicorn main:app --reload
Then open http://127.0.0.1:8000/docs to try it.

Endpoints:
  GET  /                health check + current limits
  POST /analyze-image   one image   -> its items with shop links
  POST /analyze-pins    several images at once (up to MAX_PINS_PER_REQUEST)

HOW THE FREE LIMITS WORK (important):
  - Each image costs ONE request to the vision AI, however many items
    are in it. So the number of ITEMS per pin is free to change; the
    number of PINS is what uses up the daily allowance.
  - Free plans also limit requests per minute, so several pins are
    analysed one after another with a short pause in between.
  - Results are remembered (cached) while the server runs: analysing the
    same image again costs nothing. Handy for demos.

All limits can be changed below, or without editing code using
environment variables, e.g.  export MAX_PINS_PER_REQUEST=3
"""

import base64
import binascii
import hashlib
import os
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from shop_links import build_lens_link, build_shop_links
from vision import analyze_image
from matcher import DATA, match_outfit

# ---------------------------------------------------------------------------
# Limits (change these numbers to suit your free plan)
# ---------------------------------------------------------------------------
MAX_ITEMS_PER_PIN = int(os.getenv("MAX_ITEMS_PER_PIN", "6"))      # most items returned per image
MAX_PINS_PER_REQUEST = int(os.getenv("MAX_PINS_PER_REQUEST", "5"))  # most images in one /analyze-pins call
SECONDS_BETWEEN_PINS = float(os.getenv("SECONDS_BETWEEN_PINS", "15"))  # pause between images (stays under ~10 per minute)

app = FastAPI(title="Pinterest Shopping Assistant API", version="3.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# What the frontend sends
# ---------------------------------------------------------------------------
class ImageRequest(BaseModel):
    image_url: str | None = Field(default=None, description="Link to a pin image or any public image")
    image_base64: str | None = Field(default=None, description="An uploaded image as base64 (a data: prefix is fine)")
    max_items: int = Field(default=MAX_ITEMS_PER_PIN, ge=1, le=MAX_ITEMS_PER_PIN)


class PinsRequest(BaseModel):
    pins: list[ImageRequest] = Field(description="The images to analyse, each a link or an upload")
    max_items: int = Field(default=MAX_ITEMS_PER_PIN, ge=1, le=MAX_ITEMS_PER_PIN)


# ---------------------------------------------------------------------------
# Remembered results: the same image is only sent to the AI once
# ---------------------------------------------------------------------------
_cache: dict[str, dict] = {}
_last_ai_call = 0.0


def _wait_for_turn():
    """Keep AI calls at least SECONDS_BETWEEN_PINS apart (free-plan per-minute limit)."""
    global _last_ai_call
    wait = SECONDS_BETWEEN_PINS - (time.time() - _last_ai_call)
    if wait > 0:
        time.sleep(wait)
    _last_ai_call = time.time()


@app.get("/")
def health_check():
    return {
        "status": "running",
        "api_version": "3.1",
        "limits": {
            "max_items_per_pin": MAX_ITEMS_PER_PIN,
            "max_pins_per_request": MAX_PINS_PER_REQUEST,
            "seconds_between_pins": SECONDS_BETWEEN_PINS,
        },
        "images_remembered": len(_cache),
    }


def _decode_upload(data: str) -> tuple[bytes, str]:
    """Turn an uploaded base64 image into raw bytes plus its type (jpeg/png)."""
    mime_type = "image/jpeg"
    if data.startswith("data:"):
        header, _, data = data.partition(",")
        mime_type = header[5:].split(";")[0] or mime_type
    try:
        return base64.b64decode(data), mime_type
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="image_base64 is not a valid image.")


def _analyze_one(image: ImageRequest, max_items: int) -> dict:
    """Detect items in one image (or reuse a remembered result) and add shop links."""
    if image.image_base64:
        image_bytes, mime_type = _decode_upload(image.image_base64)
        image_url = None
        cache_key = "upload:" + hashlib.sha256(image_bytes).hexdigest()
    elif image.image_url:
        image_bytes, mime_type = None, "image/jpeg"
        image_url = image.image_url.strip()
        cache_key = "url:" + image_url
    else:
        return {"image_url": None, "find_similar_link": None, "items": [],
                "error": "Send either image_url or image_base64.", "from_cache": False}

    vision = _cache.get(cache_key)
    from_cache = vision is not None
    if not from_cache:
        _wait_for_turn()
        vision = analyze_image(image_url, image_bytes=image_bytes, mime_type=mime_type)
        if not vision["error"]:
            _cache[cache_key] = vision  # only remember successful results

    return {
        "image_url": image_url,
        "find_similar_link": build_lens_link(image_url),
        "items": [
            {
                "category": item["category"],
                "description": item["description"],
                "shop_links": build_shop_links(item["description"]),
            }
            for item in vision["items"][:max_items]
        ],
        "error": vision["error"],
        "from_cache": from_cache,
    }


@app.post("/analyze-image")
def analyze_image_endpoint(request: ImageRequest):
    """One image in, items with shopping links out."""
    if not request.image_url and not request.image_base64:
        raise HTTPException(status_code=400, detail="Send either image_url or image_base64.")
    return _analyze_one(request, request.max_items)


@app.post("/analyze-pins")
def analyze_pins(request: PinsRequest):
    """Several images in one go. One failing image doesn't stop the others."""
    if not request.pins:
        raise HTTPException(status_code=400, detail="Send at least one pin.")
    if len(request.pins) > MAX_PINS_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=f"Too many pins: send at most {MAX_PINS_PER_REQUEST} at a time.",
        )

    results = [_analyze_one(pin, request.max_items) for pin in request.pins]
    return {
        "pins_requested": len(request.pins),
        "pins_ok": sum(1 for r in results if not r["error"]),
        "items_found": sum(len(r["items"]) for r in results),
        "pins": results,
    }

app.mount("/images", StaticFiles(directory=DATA / "images"), name="images")


@app.post("/match-outfit")
def match_outfit_endpoint(file: UploadFile = File(...)):
    try:
        photo = Image.open(file.file).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="That file is not a JPG or PNG picture.")
    return {"items": match_outfit(photo)}