import json

import pandas as pd

from medassist.ingest import snapshot
from medassist.ingest.build_tables import as_text, label_row
from medassist.ingest.load import read_ddinter
from medassist.ingest.scope import build_scope, clean_name, rank_ingredients


def test_clean_name_drops_strength():
    assert clean_name("Aspirin 81 MG") == "aspirin"
    assert clean_name("  Warfarin   Sodium ") == "warfarin sodium"
    assert clean_name("vitamin b12") == "vitamin b12"


def test_rank_splits_combinations():
    counts = [{"term": "A, B", "count": 5}, {"term": "A", "count": 2}]
    totals = rank_ingredients(counts)
    assert totals["a"] == 7 and totals["b"] == 5


def test_scope_adds_ddinter_partners():
    ddi = pd.DataFrame({"drug_a": ["X", "Y"], "drug_b": ["Z", "W"]})
    totals = rank_ingredients([{"term": "x", "count": 3}, {"term": "q", "count": 1}])
    top, extra = build_scope(totals, ddi, top_n=1)
    assert top == ["x"] and extra == ["z"]


def test_read_ddinter_dedupes_unordered_pairs(tmp_path):
    header = "DDInterID_A,Drug_A,DDInterID_B,Drug_B,Level\n"
    (tmp_path / "ddinter_downloads_code_A.csv").write_text(header + "D2,b,D1,a,Major\n")
    (tmp_path / "ddinter_downloads_code_B.csv").write_text(header + "D1,a,D2,b,Major\n")
    df = read_ddinter(tmp_path)
    assert len(df) == 1
    assert df.loc[0, "id_a"] == "D1" and df.loc[0, "drug_a"] == "a"


def test_as_text_joins_lists_and_skips_empty():
    assert as_text(["one", "", "two"]) == "one\n\ntwo"
    assert as_text(None) == ""


def test_label_row_without_openfda():
    row = label_row({"set_id": "s", "id": "i", "effective_time": "20240101"})
    assert row["has_openfda"] is False and row["generic_name"] == ""
    assert json.loads(row["rxcui"]) == []


def test_download_records_manifest_and_skips_repeat(tmp_path, monkeypatch):
    calls = []

    class Resp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, n):
            yield b"hello"

    def fake_get(url, **kw):
        calls.append(url)
        return Resp()

    monkeypatch.setattr(snapshot.requests, "get", fake_get)
    snapshot.download("http://x/f.csv", tmp_path, source_updated="2024-01-01")
    snapshot.download("http://x/f.csv", tmp_path)
    entry = snapshot.load_manifest(tmp_path)["files"]["f.csv"]
    assert entry["size"] == 5 and len(entry["sha256"]) == 64
    assert entry["source_updated"] == "2024-01-01"
    assert len(calls) == 1
