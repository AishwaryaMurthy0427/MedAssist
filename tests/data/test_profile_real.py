from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
GOLD = ROOT / "eval" / "gold_ddc.jsonl"
INDEXES = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)
needed = [KB / "aliases.parquet", KB / "word_df.parquet", KB / "conditions.parquet"]

pytestmark = pytest.mark.skipif(
    not (INDEXES and all(p.exists() for p in needed)), reason="index or knowledge base not built"
)


@pytest.fixture(scope="module")
def engine():
    from medassist.engine.profile_check import ProfileEngine

    return ProfileEngine.load()


@pytest.fixture(scope="module")
def parser():
    from medassist.nlu.parser import rule_parser

    return rule_parser()


def run(engine, parser, text):
    r = parser.parse(text)
    return engine.check(list(r.drugs_asked) + list(r.profile_delta.current_meds), r.profile_delta)


def test_gold_set_size_and_status():
    from medassist.eval.ddc_eval import load_gold

    gold = load_gold(GOLD)
    kinds = [g["expected"] for g in gold]
    assert len(gold) >= 80 and kinds.count("none") >= 30
    assert all(g["reviewed"] is False for g in gold)
    assert len({g["id"] for g in gold}) == len(gold)


def test_asthma_with_naproxen_is_flagged_from_contraindications(engine, parser):
    r = run(engine, parser, "I have asthma, can I take naproxen?")
    f = r.flags[0]
    assert (f.type, f.severity, f.condition) == ("DRUG_CONDITION", "SERIOUS", "Asthma")
    assert f.evidence[0].section == "CONTRAINDICATIONS" and "asthma" in f.evidence[0].quote.lower()


def test_penicillin_allergy_with_amoxicillin(engine, parser):
    r = run(engine, parser, "I'm allergic to penicillin. Can I take amoxicillin?")
    f = [f for f in r.flags if f.type == "ALLERGY"][0]
    assert f.severity == "SERIOUS" and "penicillin" in f.evidence[0].quote.lower()


def test_pregnancy_with_lisinopril_quotes_boxed_warning(engine, parser):
    r = run(engine, parser, "I'm pregnant, can I take lisinopril?")
    f = r.flags[0]
    assert f.type == "PREGNANCY" and f.severity == "SERIOUS"
    assert f.evidence[0].section == "BOXED_WARNING"


def test_kidney_disease_with_metformin_uses_renal_status(engine, parser):
    r = run(engine, parser, "I have kidney disease, can I take metformin?")
    assert any(f.type == "RENAL" and f.severity == "SERIOUS" for f in r.flags)


def test_every_quote_is_in_stored_label_text(engine, parser):
    r = run(engine, parser, "I have asthma and I am pregnant, can I take naproxen and lisinopril?")
    stored = {c["text"] for k in ("naproxen", "lisinopril") for c in engine.labels.chunks(k)}
    quotes = [e.quote for f in r.flags for e in f.evidence if e.quote]
    assert quotes and all(any(q in t for t in stored) for q in quotes)


def test_no_label_drug_is_reported_not_skipped_silently(engine, parser):
    r = engine.check(["no such ingredient"], parser.parse("I have asthma").profile_delta)
    assert r.no_label == ["no such ingredient"] and r.flags == []


def test_profile_check_is_fast(engine, parser):
    import time

    r = parser.parse("I have asthma and kidney disease, I'm pregnant. Can I take naproxen?")
    start = time.perf_counter()
    for _ in range(10):
        engine.check(r.drugs_asked, r.profile_delta)
    assert (time.perf_counter() - start) / 10 < 0.5
