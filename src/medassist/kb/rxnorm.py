"""Cached, rate-limited lookups against the RxNorm REST API. Used at build time only.

Terms: https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html (limit is 20 requests per second
per IP; this client stays well under it and caches every answer).
"""

import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

BASE = "https://rxnav.nlm.nih.gov/REST"
CACHE = Path(__file__).resolve().parents[3] / "data" / "interim" / "rxnorm_cache.sqlite"


class RxNorm:
    def __init__(self, cache_path=CACHE, per_second=8):
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, body TEXT, fetched_at TEXT)"
        )
        self.gap = 1.0 / per_second
        self.last = 0.0
        self.calls = 0

    def get(self, path, **params):
        key = path + "?" + json.dumps(params, sort_keys=True)
        row = self.db.execute("SELECT body FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            return json.loads(row[0])
        for attempt in range(3):
            wait = self.gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.calls += 1
            try:
                r = requests.get(BASE + path, params=params, timeout=30)
                r.raise_for_status()
                body = r.json()
                break
            except (requests.RequestException, ValueError):
                time.sleep(2**attempt)
        else:
            return {}
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        self.db.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, json.dumps(body), stamp)
        )
        self.db.commit()
        return body

    def candidates(self, name):
        """RxCUIs RxNorm offers for a name (normalised search)."""
        body = self.get("/rxcui.json", name=name, search=1)
        return body.get("idGroup", {}).get("rxnormId", [])

    def related(self, rxcui, tty):
        """List of (rxcui, name) for related concepts of the given term types, e.g. 'IN BN'."""
        body = self.get(f"/rxcui/{rxcui}/related.json", tty=tty)
        out = {}
        for group in body.get("relatedGroup", {}).get("conceptGroup", []):
            out[group["tty"]] = [
                (c["rxcui"], c["name"]) for c in group.get("conceptProperties", [])
            ]
        return out
