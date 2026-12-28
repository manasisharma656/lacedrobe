"""
vision.py
---------
Looks at one outfit image with a free AI vision model and returns the
fashion items in it (clothing, shoes, bags, jewelry, accessories).
Makeup and skincare are excluded.

WHY THIS CHANGED:
The previous version used Google's Gemini API, but Google switched the
free tier off for this account ("Free tier unavailable"). This version
talks to any provider that uses the common "OpenAI-compatible" format,
so switching provider is a settings change, not a code change.

Providers set up below (both free, no credit card):
  - "groq"   (default): Groq, key from console.groq.com, saved as GROQ_API_KEY
  - "github": GitHub Models, a GitHub token, saved as GITHUB_TOKEN

To switch provider:   export VISION_PROVIDER="github"
To switch model:      export VISION_MODEL="some/other-model"

Returns, for each item:
  {"category": "bag", "description": "black leather shoulder bag"}
"""

import base64
import json
import os
import re

import requests
from openai import BadRequestError, OpenAI

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "qwen/qwen3.8-27b",
    },
    "github": {
        "base_url": "https://models.github.ai/inference",
        "key_env": "GITHUB_TOKEN",
        "model": "openai/gpt-4o-mini",
    },
}

PROVIDER_NAME = os.getenv("VISION_PROVIDER", "groq").lower()
PROVIDER = PROVIDERS.get(PROVIDER_NAME, PROVIDERS["groq"])
MODEL_NAME = os.getenv("VISION_MODEL", PROVIDER["model"])
MAX_OUTPUT_TOKENS = int(os.getenv("VISION_MAX_TOKENS", "400"))


_client = None


def _get_client() -> OpenAI:
    """Create the API client the first time it's needed."""
    global _client
    if _client is None:
        api_key = os.getenv(PROVIDER["key_env"])
        if not api_key:
            raise RuntimeError(
                f"{PROVIDER['key_env']} is not set. Save your {PROVIDER_NAME} key "
                f"in ~/.zshrc and open a new terminal."
            )
        # max_retries: waits and tries again on "too many requests" and
        # temporary server errors, instead of failing straight away.
        _client = OpenAI(base_url=PROVIDER["base_url"], api_key=api_key, max_retries=4)
    return _client


VISION_PROMPT = """
You are a fashion item detector for a shopping app. Look at this image and
list every distinct fashion item a shopper could buy on its own: clothing,
shoes, bags, jewelry, or accessories (belts, scarves, sunglasses, hats,
hair accessories, watches).

Rules:
- Only include items that are clearly visible.
- Do NOT include makeup, skincare, nails, tattoos, hair, or body parts.
- One entry per item. Maximum 6 items, most noticeable first.

For each item give:
- "category": one of clothing, shoes, bag, jewelry, accessory
- "description": 3 to 7 search-friendly words with colour, material or
  pattern, and type, e.g. "white oversized linen blazer". No brand names.

Reply with ONLY this JSON and nothing else:
{"items": [{"category": "...", "description": "..."}]}
If there are no fashion items, reply {"items": []}
"""

EXCLUDED_CATEGORIES = {"makeup", "skincare", "beauty", "cosmetics"}
EXCLUDED_DESCRIPTION_KEYWORDS = [
    "makeup", "lipstick", "foundation", "mascara", "eyeshadow", "blush",
    "skincare", "moisturizer", "serum", "sunscreen", "cleanser", "toner",
    "perfume", "cologne", "nail polish", "tattoo",
]


def _is_excluded(item: dict) -> bool:
    category = str(item.get("category", "")).strip().lower()
    description = str(item.get("description", "")).strip().lower()
    if category in EXCLUDED_CATEGORIES:
        return True
    return any(keyword in description for keyword in EXCLUDED_DESCRIPTION_KEYWORDS)


def _download_image(image_url: str) -> tuple[bytes, str]:
    """Download image bytes from a link and work out the image type."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(image_url, headers=headers, timeout=15)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if "image/" in content_type:
        return response.content, content_type.split(";")[0].strip()
    lower = image_url.lower()
    if lower.endswith(".png"):
        return response.content, "image/png"
    if lower.endswith(".webp"):
        return response.content, "image/webp"
    return response.content, "image/jpeg"


def _parse_items(text: str) -> list:
    """Turn the model's reply into a list of items, repairing it if needed."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # hide "thinking" text
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # The reply had extra words around the JSON, or was cut off.
        return _salvage_items(text)

    if isinstance(data, dict):
        data = data.get("items", [])
    return data if isinstance(data, list) else []


def _salvage_items(text: str) -> list:
    """
    Rescue every complete item {"category": ..., "description": ...} found
    anywhere in the reply, ignoring extra words or a cut-off ending.
    """
    items = []
    for chunk in re.findall(r"\{[^{}]*\}", text):
        try:
            item = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and "description" in item:
            items.append(item)
    return items

def _ask_model(data_url: str):
    """
    Send the image and the prompt to the AI.

    On Groq we also ask the model NOT to "think out loud" first
    (reasoning_effort="none"): thinking uses up reply tokens, which the free
    plan limits. If a model doesn't support that option, we ask again
    without it.
    """
    def ask(extra_options: dict):
        return _get_client().chat.completions.create(
            model=MODEL_NAME,
            temperature=0.2,
            max_tokens=MAX_OUTPUT_TOKENS,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
            extra_body=extra_options,
        )

    if PROVIDER_NAME != "groq":
        return ask({})
    try:
        return ask({"reasoning_effort": "none"})
    except BadRequestError as e:
        if "reasoning" in str(e).lower():
            return ask({})
        raise

def analyze_image(image_url: str | None, image_bytes: bytes | None = None,
                  mime_type: str = "image/jpeg") -> dict:
    """
    Find the fashion items in one image (a link, or uploaded bytes).
    Returns {"items": [...], "error": None or "message"}.
    """
    result = {"items": [], "error": None}
    try:
        if image_bytes is None:
            image_bytes, mime_type = _download_image(image_url)
        data_url = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode()}"

        response = _ask_model(data_url)
        text = response.choices[0].message.content or ""
        items = _parse_items(text)
        result["items"] = [
            {"category": str(item.get("category", "other")).strip().lower(),
             "description": str(item["description"]).strip()}
            for item in items
            if isinstance(item, dict) and item.get("description") and not _is_excluded(item)
        ]
        if not result["items"] and "items" not in text:
            print(f"  [vision] Could not read the reply. It was:\n{text[:500]}")

    except requests.RequestException as e:
        result["error"] = f"Failed to download image: {e}"
    except Exception as e:
        result["error"] = f"Vision API call failed ({PROVIDER_NAME}, {MODEL_NAME}): {e}"
    return result