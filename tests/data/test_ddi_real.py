from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
GOLD = ROOT / "eval" / "gold_ddi.jsonl"
INDEXES = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)
needed = [KB / "ddi_ingredient_pairs.parquet", KB / "aliases.parquet", KB / "word_df.parquet"]

pytestmark = pytest.mark.skipif(
    not (INDEXES and all(p.exists() for p in needed)), reason="index or DDInter table not built"
)


@pytest.fixture(scope="module")
def engine():
    from medassist.engine.ddi import DdiEngine

    return DdiEngine.load()


@pytest.fixture(scope="module")
def gold():
    from medassist.eval.ddi_eval import load_gold

    return load_gold(GOLD)


def test_gold_set_size_and_status(gold):
    kinds = [g["expected"] for g in gold]
    assert len(gold) >= 60
    assert all(kinds.count(k) >= 20 for k in ("flag", "class_only", "no_flag"))
    assert all(g["reviewed"] is False for g in gold)
    assert len({g["id"] for g in gold}) == len(gold)


@pytest.mark.parametrize("a,b", [
    ("warfarin", "ibuprofen"), ("warfarin", "naproxen"), ("simvastatin", "clarithromycin"),
    ("sertraline", "phenelzine"), ("tramadol", "fluoxetine"),
])  # fmt: skip
def test_spec_smoke_pairs_are_flagged_with_quotes(engine, a, b):
    f = engine.check_pair(a, b)
    assert f is not None and f.severity in ("SERIOUS", "MODERATE")
    quotes = [e for e in f.evidence if e.source == "FDA_LABEL"]
    assert quotes and all(e.quote and e.url for e in quotes)


def test_nitrate_and_pde5_pair_is_flagged_by_class_text(engine):
    f = engine.check_pair("sildenafil", "nitroglycerin")
    assert f is not None and f.agreement == "label_class_only" and f.confidence == "LOW"


def test_quotes_exist_in_stored_label_text(engine):
    f = engine.check_pair("warfarin", "naproxen")
    stored = {c["text"] for k in ("warfarin", "naproxen") for c in engine.labels.chunks(k)}
    for e in f.evidence:
        if e.quote:
            assert any(e.quote in t for t in stored)


def test_gold_flag_quotes_are_in_raw_labels(gold):
    import duckdb

    con = duckdb.connect(str(ROOT / "data" / "processed" / "medassist.duckdb"), read_only=True)
    import pandas as pd

    from medassist.engine.labels import newest_index

    ch = pd.read_parquet(newest_index(), columns=["set_key", "set_id"]).drop_duplicates()
    set_id = dict(zip(ch.set_key, ch.set_id, strict=True))
    for g in [g for g in gold if g["expected"] in ("flag", "class_only")][:30]:
        rows = con.execute(
            "select text from label_sections where set_id = ?", [set_id[g["label_of"]]]
        ).fetchall()
        assert any(g["quote"] in t for (t,) in rows), g["id"]


def test_pair_check_is_fast(engine):
    import time

    start = time.perf_counter()
    for _ in range(20):
        engine.check_pair("warfarin", "ibuprofen")
    assert (time.perf_counter() - start) / 20 < 0.5
