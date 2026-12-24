"""Freshness check: how old is the label snapshot, and has the source published a newer one.

The saved injury pages are reported too. The NHS website terms ask for a refresh at least every
7 days, or a date next to the copied text; the injury check always shows that date, so an older
copy is reported but does not make the status stale.
"""

import datetime as dt
import json
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
DOWNLOAD_INFO = "https://api.fda.gov/download.json"
NHS_REFRESH_DAYS = 7  # NHS website terms, section 3.6(a)


def parse_date(text):
    return dt.date.fromisoformat(str(text)[:10])


def source_export_date(timeout=20):
    """Date of the newest openFDA label export, or None when the service cannot be read."""
    try:
        r = requests.get(DOWNLOAD_INFO, timeout=timeout)
        r.raise_for_status()
        return parse_date(r.json()["results"]["drug"]["label"]["export_date"])
    except (requests.RequestException, KeyError, ValueError):
        return None


def newest_index_dir(root=ROOT):
    folders = [p for p in (Path(root) / "data" / "index").glob("*") if (p / "meta.json").exists()]
    return max(folders, key=lambda p: (p / "meta.json").stat().st_mtime) if folders else None


def local_dates(root=ROOT):
    """(label snapshot date, index build date) from the data folder; None when missing."""
    labels = sorted((Path(root) / "data" / "raw" / "openfda_label").glob("*"))
    snap = parse_date(labels[-1].name) if labels else None
    folder = newest_index_dir(root)
    built = None
    if folder:
        built = dt.date.fromtimestamp((folder / "meta.json").stat().st_mtime)
    return snap, built


def check(snapshot, index_built, source_date, today=None, max_age_days=90):
    """The report as a dict. status is ok, stale or unknown; reasons say why."""
    today = today or dt.date.today()
    reasons = []
    if snapshot is None:
        reasons.append("no label snapshot found")
    else:
        age = (today - snapshot).days
        if age > max_age_days:
            reasons.append(f"label snapshot is {age} days old (limit {max_age_days})")
        if source_date and source_date > snapshot:
            reasons.append(f"the source has a newer export ({source_date}) than the snapshot")
    if snapshot and index_built and index_built < snapshot:
        reasons.append("the index was built before the snapshot date")
    status = "ok" if not reasons else "stale"
    if snapshot is None or source_date is None:
        status = "stale" if reasons else "unknown"
    return {
        "status": status, "reasons": reasons, "label_snapshot": str(snapshot),
        "index_built": str(index_built), "source_export": str(source_date),
        "today": str(today), "max_age_days": max_age_days,
    }  # fmt: skip


def injury_copy(root=ROOT, today=None):
    """Age of the newest saved copy of the injury pages, with a note."""
    folders = sorted(p for p in (Path(root) / "data" / "raw" / "injury").glob("*")
                     if (p / "MANIFEST.json").exists())  # fmt: skip
    if not folders:
        return {"injury_pages": "none saved (make injury-pages)"}
    copied = parse_date(folders[-1].name)
    age = ((today or dt.date.today()) - copied).days
    note = ("within the 7-day refresh period" if age <= NHS_REFRESH_DAYS else
            "older than 7 days: answers show the copy date; "
            "make injury-pages refreshes it")  # fmt: skip
    return {"injury_pages_copied": str(copied), "injury_pages_age_days": age,
            "injury_pages_note": note}  # fmt: skip


def run(root=ROOT, max_age_days=90, offline=False):
    snap, built = local_dates(root)
    report = check(snap, built, None if offline else source_export_date(),
                   max_age_days=max_age_days)  # fmt: skip
    report.update(injury_copy(root))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
