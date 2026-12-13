"""Wikimedia Commons client for the probe photos of scripts/diagnose.py: a polite
GET (about one request a second, honours Retry-After on 429), the files of a category, and
the file records of hand-picked titles. Request thumbnails at a standard width: unscaled
originals get rate limited."""
import html
import re
import time

import requests

UA = {"User-Agent": "ir-image-search/0.1 (university course project; python-requests)"}
_INFO = {"iiprop": "url|size|mime|extmetadata", "iiextmetadatafilter": "Artist|LicenseShortName"}


def plain_text(value: str) -> str:
    """Commons extmetadata values are HTML; keep the visible text."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def category_files(api: str, category: str, width: int) -> list[dict]:
    """Every file in a Commons category with size, MIME type, a thumbnail URL and attribution."""
    params = {"action": "query", "format": "json", "generator": "categorymembers",
              "gcmtitle": category, "gcmtype": "file", "gcmlimit": "max", "prop": "imageinfo",
              "iiurlwidth": width, **_INFO}
    pages = []
    while True:
        r = requests.get(api, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        data = r.json()
        pages += data.get("query", {}).get("pages", {}).values()
        if "continue" not in data:
            return pages
        params.update(data["continue"])


def get_politely(url: str, tries: int = 6) -> requests.Response:
    """GET at about one request a second; on 429 (Wikimedia's rate limit) wait as asked."""
    for attempt in range(tries):
        time.sleep(1.0)
        r = requests.get(url, headers=UA, timeout=60)
        if r.status_code != 429 or attempt == tries - 1:
            r.raise_for_status()
            return r
        wait = int(r.headers.get("Retry-After", 0) or 0) or 15 * (attempt + 1)
        print(f"   rate limited; waiting {wait}s", flush=True)
        time.sleep(wait)
    raise AssertionError("unreachable")


def record(page: dict) -> dict:
    """Title, thumbnail URL, file page and attribution of one API page."""
    info = page["imageinfo"][0]
    meta = info.get("extmetadata", {})
    return {"title": page["title"], "url": info["thumburl"], "source": info["descriptionurl"],
            "author": plain_text(meta.get("Artist", {}).get("value", "")),
            "license": plain_text(meta.get("LicenseShortName", {}).get("value", ""))}


def file_infos(titles: list[str], api: str, width: int) -> list[dict]:
    """Records (title, thumbnail URL at this width, file page, author, license) of the given
    titles, in that order. Raises ValueError naming the titles Commons does not know."""
    wanted = [t.replace("_", " ") for t in titles]
    found: dict[str, dict] = {}
    for i in range(0, len(wanted), 50):  # the API takes at most 50 titles
        time.sleep(1.0)
        params = {"action": "query", "format": "json", "prop": "imageinfo",
                  "titles": "|".join(wanted[i:i + 50]), "iiurlwidth": width, **_INFO}
        r = requests.get(api, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        for p in r.json().get("query", {}).get("pages", {}).values():
            if p.get("imageinfo"):
                found[p["title"]] = record(p)
    missing = [t for t in wanted if t not in found]
    if missing:
        raise ValueError(f"not on Commons: {missing}")
    return [found[t] for t in wanted]
