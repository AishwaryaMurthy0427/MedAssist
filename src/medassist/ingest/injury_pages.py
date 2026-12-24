"""Snapshot the public pages the injury check quotes (NHS and MedlinePlus).

uv run python -m medassist.ingest.injury_pages

Each page is saved once per day folder with its hash and the review date printed on the page.
Both sites' robots.txt files allow these two paths. After saving, every quoted sentence is
looked up on the new copy, and the run fails if one is missing.
"""

import re
from datetime import UTC, date, datetime

import requests

from medassist.ingest.snapshot import load_manifest, save_manifest, sha256_of, snapshot_dir
from medassist.injury import rules

PAGES = {
    "nhs_cuts_and_grazes.html": "https://www.nhs.uk/conditions/cuts-and-grazes/",
    "medlineplus_wounds_and_injuries.html": "https://medlineplus.gov/woundsandinjuries.html",
}
HEADERS = {"User-Agent": "medassist-snapshot/1.0"}
REVIEWED = [
    re.compile(r"Page last reviewed:\s*(?:<[^>]+>\s*)*([0-9]{1,2} [A-Z][a-z]+ [0-9]{4})"),
    re.compile(r"Last updated:?\s*(?:<[^>]+>\s*)*([A-Z][a-z]+ [0-9]{1,2}, [0-9]{4})"),
]


def page_date(html):
    """The review or update date printed on the page, as YYYY-MM-DD, or None."""
    for pattern, fmt in zip(REVIEWED, ("%d %B %Y", "%B %d, %Y"), strict=True):
        m = pattern.search(html)
        if m:
            return datetime.strptime(m.group(1), fmt).date().isoformat()
    return None


def download_pages(day=None):
    folder = snapshot_dir("injury", day or date.today().isoformat())
    manifest = load_manifest(folder)
    for name, url in PAGES.items():
        target = folder / name
        if name in manifest["files"] and target.exists():
            continue
        r = requests.get(url, headers=HEADERS, timeout=60)
        r.raise_for_status()
        target.write_bytes(r.content)
        manifest["files"][name] = {
            "url": url,
            "size": target.stat().st_size,
            "sha256": sha256_of(target),
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "source_updated": page_date(r.text),
        }
    save_manifest(folder, manifest)
    return folder


def report(folder):
    """Print the saved folder and any quoted sentence that is no longer on its page."""
    print(folder)
    missing = rules.missing_quotes(rules.load(), folder)
    for source, text in missing:
        print(f"not on the saved {source} page any more: {text}")
    if missing:
        raise SystemExit(
            "The page has changed. Update configs/injury_signs.yaml; until then answers keep the "
            "copy date of the newest saved copy that has every quote."
        )


if __name__ == "__main__":
    report(download_pages())
