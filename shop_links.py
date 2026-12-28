"""
shop_links.py
-------------
Turns each detected fashion item into SHOPPING LINKS, instead of scraping
shopping sites ourselves.

Why this replaces search.py (the Google Shopping scraper):
The old approach ran automated browsers against Google and rotated
browser profiles to avoid being blocked. Google blocked it anyway, and
automating search engines like that goes against their terms of service.

The new approach never visits any shopping site. For each item, it just
BUILDS a link like:
    https://www.amazon.in/s?k=black+leather+shoulder+bag
The shopper clicks it, and the search runs in THEIR own browser, exactly
as if they had typed it. Free, nothing to block, nothing against anyone's
rules, and it can't break when a site changes its page layout.

To change which shops appear, edit SHOPS below. Each entry is a name and
a link template, where {q} is replaced by the item description.
"""

import urllib.parse

# Shops shown for every item, in this order.
# Test each link once by clicking it; if a shop changes its search address,
# just update its template here.
SHOPS = [
    ("Google Shopping", "https://www.google.com/search?q={q}&udm=28"),
    ("Amazon",          "https://www.amazon.in/s?k={q}"),
    ("Myntra",          "https://www.myntra.com/{slug}?rawQuery={q}"),
    ("Ajio",            "https://www.ajio.com/search/?text={q}"),
    ("Flipkart",        "https://www.flipkart.com/search?q={q}"),
]

# "Find visually similar" for the whole pin, using Google Lens.
# Only works when the image is a public link (pin images on i.pinimg.com are).
LENS_TEMPLATE = "https://lens.google.com/uploadbyurl?url={url}"


def build_shop_links(description: str) -> list[dict]:
    """Return [{"shop": "Amazon", "url": "https://..."}, ...] for one item."""
    query = " ".join(description.split())          # tidy extra spaces
    q = urllib.parse.quote_plus(query)             # "black bag" -> "black+bag"
    slug = urllib.parse.quote("-".join(query.lower().split()))  # "black-bag"
    return [
        {"shop": name, "url": template.format(q=q, slug=slug)}
        for name, template in SHOPS
    ]


def build_lens_link(image_url: str | None) -> str | None:
    """Google Lens link for a public image, or None for uploaded images."""
    if not image_url or not image_url.startswith("http"):
        return None
    return LENS_TEMPLATE.format(url=urllib.parse.quote(image_url, safe=""))