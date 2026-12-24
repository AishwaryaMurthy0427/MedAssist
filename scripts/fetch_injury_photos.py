"""Download a small, openly licensed photo set for measuring the photo pointers.

uv run python scripts/fetch_injury_photos.py

Photos come from Wikimedia Commons file pages: the robots.txt of commons.wikimedia.org allows
/wiki/ pages (its /w/ and /api/ paths are disallowed and not used), upload.wikimedia.org allows
all but /wikipedia/commons/archive/, and thumb.wikimedia.org has no robots.txt. The label
"wound" or "not a wound" comes from the Commons category each file is listed in. Only files
under CC0, CC BY, CC BY-SA, the Commons "Attribution" licence or public domain are kept, with
author and licence in the manifest. The files were picked after looking at them: a drawing listed
under skin lacerations and two files offered only under the GFDL were left out. The photos stay
in data/ (not committed).
"""

import hashlib
import html
import json
import re
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import quote, unquote

import requests

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"User-Agent": "medassist-eval/1.0 (small evaluation set)"}
PAGE = "https://commons.wikimedia.org/wiki/File:"
MIN_WIDTH = 378  # the photo model works on 378 x 378 pixels
PAUSE = 5  # seconds between requests; the image host answers 429 to faster clients
FILES = {
    "wound": ("Category:Abrasion_(medical) and Category:Skin_lacerations", [
        "Abrasion_on_hand_20050906.jpg", "Abrasion_wound_on_arm.jpg",
        "Bicycle_injury_-_Hand_Abrasion,_Day_1.jpg", "Finger_abrasion.jpg", "Wound_on_knee.jpg",
        "Hand_Abrasion_-_32_minutes_after_injury.JPG", "72-hour-old_abrasion.jpg",
        "Cellulitis_following_abrasion.jpg", "Abrasion_wound_on_arm_after_2_days.jpg",
    ]),
    "not_wound": ("Category:Human_hands, Category:Red_apples and Category:Coffee_cups", [
        "A_hand.jpg", "Applauding_hands.JPG", "Apple_and_hand.jpg",
        "A_child_reaching_for_an_adult_hand.jpg",
        "01_-_A_red_apple_with_heart-shaped_patch_on_a_plate.jpg", "2_envy_apples.jpg",
        "003Ab._Coffee_cup.jpg", "1960s_cup.jpg",
    ]),
}  # fmt: skip
OPEN = re.compile(r"^(?:CC0|CC BY(?:-SA)? \d|Public domain|PD\b|Attribution$)", re.I)
SHORT = re.compile(r'class="licensetpl(?:_|&#95;)short"[^>]*>([^<]+)<')
AUTHOR = re.compile(r'class="licensetpl(?:_|&#95;)attr"[^>]*>(.*?)</span>', re.S)
THUMB = re.compile(
    r"https://(?:thumb|upload)\.wikimedia\.org/wikipedia/commons/thumb/[^\"'? ]+?/(\d+)px-[^\"'? ]+"
)
ORIGINAL = re.compile(
    r'class="fullImageLink"[^>]*>\s*<a href="(https://upload\.wikimedia\.org/[^"?]+)'
)
TAGS = re.compile(r"<[^>]+>")


def info(name):
    """(licence, author, image url) from the file description page."""
    r = requests.get(PAGE + quote(name), headers=HEADERS, timeout=60)
    r.raise_for_status()
    page = r.text
    licence = html.unescape(SHORT.search(page).group(1)).strip() if SHORT.search(page) else ""
    m = AUTHOR.search(page)
    author = html.unescape(TAGS.sub("", m.group(1))).strip() if m else ""
    own = f"/{name}/"  # thumbnails of this file, not of icons elsewhere on the page
    thumbs = sorted({(int(t.group(1)), t.group(0)) for t in THUMB.finditer(page)
                     if own in unquote(t.group(0))})  # fmt: skip
    wide = [t for t in thumbs if t[0] >= MIN_WIDTH]
    pick = (wide[0] if wide else thumbs[-1])[1] if thumbs else None
    if pick is None and ORIGINAL.search(page):
        pick = ORIGINAL.search(page).group(1)
    return licence, author, pick


def download(url):
    """The image bytes, waiting once when the image host asks to slow down; None if refused."""
    for _ in range(2):
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code != 429:
            r.raise_for_status()
            return r.content
        time.sleep(min(int(r.headers.get("retry-after", "30") or 30), 60))
    return None


def main():
    folder = ROOT / "data" / "eval" / "injury_photos" / date.today().isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "MANIFEST.json"
    manifest = json.loads(path.read_text("utf-8")) if path.exists() else {
        "source": "Wikimedia Commons", "files": {}}  # fmt: skip
    done = {v["file_page"] for v in manifest["files"].values()}
    for label, (category, names) in FILES.items():
        (folder / label).mkdir(exist_ok=True)
        for name in names:
            if PAGE + quote(name) in done:
                continue
            time.sleep(PAUSE)
            try:
                licence, author, url = info(name)
            except (requests.RequestException, AttributeError) as err:
                print(f"skip {name}: {err}")
                continue
            if not OPEN.match(licence) or not url:
                print(f"skip {name}: licence {licence!r}")
                continue
            time.sleep(PAUSE)
            data = download(url)
            if data is None:
                print(f"skip {name}: the image host asked to slow down twice")
                continue
            target = folder / label / unquote(url.rsplit("/", 1)[-1])
            target.write_bytes(data)
            manifest["files"][f"{label}/{target.name}"] = {
                "label": label, "label_source": category, "file_page": PAGE + quote(name),
                "licence": licence, "author": author, "url": url, "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }  # fmt: skip
            path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"{label:<10} {licence:<14} {target.name}")
    print(f"{len(manifest['files'])} photos in {folder}")


if __name__ == "__main__":
    sys.exit(main())
