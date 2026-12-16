import pandas as pd
import pytest

from medassist.engine.ddi import DdiEngine
from medassist.engine.ddi_build import build_pairs
from medassist.engine.labels import LabelText, Terms, phrase_regex, sentence_around
from medassist.kb.classes import ClassIndex
from medassist.kb.words import WordStats

PAIRS = [
    ("alpha", "beta", "Major"),
    ("alpha", "gamma", "Minor"),
    ("beta", "delta", "Unknown"),
    ("delta", "epsilon", "Moderate"),
    ("alpha", "nolabel", "Moderate"),
]
ALIASES = [
    ("coumadex", "coumadex", "alpha", "brand", 3),
    ("zeta", "zeta", "beta", "brand", 2),
    ("light", "light", "gamma", "brand", 2),  # a common English word used as a brand
]
CLASSES = [
    ("eta", "epc", "Widget Inhibitor [EPC]", 1),
    ("theta", "epc", "Widget Inhibitor [EPC]", 1),
    ("theta", "moa", "Cytochrome P450 3A4 Inhibitors [MoA]", 1),
    ("iota", "epc", "Gadget Blocker [EPC]", 1),
    ("lambda", "moa", "Cytochrome P450 3A4 Inhibitors [MoA]", 1),
]
TEXT = {
    # set_key: [(section, text)]
    "alpha": [("DRUG_INTERACTIONS", "Intro line. Taking beta with this drug raises levels. End.")],
    "beta": [("CONTRAINDICATIONS", "Do not use with alpha. Other text.")],
    "gamma": [("DRUG_INTERACTIONS", "Nothing relevant is said here about other medicines.")],
    "delta": [("BOXED_WARNING", "Warning. Combined use with Coumadex may cause bleeding.")],
    "epsilon": [("DRUG_INTERACTIONS", "No named drugs are listed.")],
    "eta": [("DRUG_INTERACTIONS", "Avoid other widget inhibitors. Also avoid iota.")],
    "theta": [("DRUG_INTERACTIONS", "Strong CYP3A4 inhibitors raise exposure of this drug.")],
    "iota": [("WARNINGS_PRECAUTIONS", "The text is outside the three sections searched.")],
    "kappa": [("DRUG_INTERACTIONS", "Mentions zeta once.")],
    "lambda": [("DRUG_INTERACTIONS", "Nothing named.")],
}


def chunks():
    rows = []
    for key, items in TEXT.items():
        for section, text in items:
            rows.append({"set_id": f"id-{key}", "set_key": key, "section": section, "also": "",
                         "text": text, "url": f"https://example.org/{key}",
                         "effective_time": "20250102", "source": "openfda"})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ddi")
    df = pd.DataFrame(
        [
            {
                "ing_a": a,
                "ing_b": b,
                "level": lv,
                "id_a": "x",
                "id_b": "y",
                "drug_a": a.title(),
                "drug_b": b.title(),
            }  # fmt: skip
            for a, b, lv in PAIRS
        ]
    )
    df.to_parquet(folder / "p.parquet")
    classes = ClassIndex(
        pd.DataFrame(CLASSES, columns=["set_key", "class_type", "class_name", "n_labels"])
    )
    aliases = pd.DataFrame(ALIASES, columns=["alias", "alias_norm", "set_key", "kind", "n_labels"])
    words = WordStats({"light": 0.5})
    terms = Terms(aliases, classes, words)
    return DdiEngine((folder / "p.parquet").as_posix(), LabelText(chunks()), terms, classes,
                     {"openfda_label": "2026-12-14", "ddinter": "2026-12-14"})  # fmt: skip


def test_ddinter_found_in_either_order(engine):
    assert engine.ddinter("alpha", "beta")[0] == "Major"
    assert engine.ddinter("beta", "alpha")[0] == "Major"
    assert engine.ddinter("alpha", "epsilon") is None


def test_combination_expands_to_ingredients(engine):
    assert engine.ddinter("alpha + zzz", "gamma")[0] == "Minor"
    assert engine.ddinter("epsilon", "beta + delta")[0] == "Moderate"


def test_both_sources_give_high_confidence_and_serious(engine):
    f = engine.check_pair("alpha", "beta")
    assert (f.severity, f.confidence, f.agreement, f.ddinter_level) == (
        "SERIOUS", "HIGH", "both", "Major")  # fmt: skip
    sources = {e.source for e in f.evidence}
    assert sources == {"DDINTER", "FDA_LABEL"}


def test_label_only_is_medium_and_section_sets_severity(engine):
    f = engine.check_pair("delta", "alpha")  # boxed warning names Coumadex, a brand of alpha
    assert (f.agreement, f.confidence, f.severity) == ("label_only", "MEDIUM", "SERIOUS")
    assert f.ddinter_level is None and "DDInter has no record" in f.notes[0]


def test_ddinter_only_records_that_labels_are_silent(engine):
    f = engine.check_pair("alpha", "gamma")
    assert (f.agreement, f.confidence, f.severity) == ("ddinter_only", "MEDIUM", "MINOR")
    assert "do not name the other drug" in f.notes[0]


def test_ddinter_unknown_level_stays_unknown(engine):
    f = engine.check_pair("beta", "delta")
    assert (f.agreement, f.severity, f.ddinter_level) == ("ddinter_only", "UNKNOWN", "Unknown")


def test_missing_label_is_stated_in_the_flag(engine):
    f = engine.check_pair("alpha", "nolabel")
    assert f.agreement == "ddinter_only" and "No indexed label text for nolabel" in f.notes[0]


def test_class_only_is_low_confidence(engine):
    f = engine.check_pair("eta", "theta")
    assert (f.agreement, f.confidence) == ("label_class_only", "LOW")
    assert f.severity == "MODERATE"
    f = engine.check_pair("theta", "eta")
    assert f is not None and f.agreement == "label_class_only"


def test_cyp_class_phrase_matches_short_form(engine):
    f = engine.check_pair("theta", "lambda")
    assert f.agreement == "label_class_only" and "CYP3A4 inhibitors" in f.evidence[0].quote


def test_sections_outside_the_three_are_not_searched(engine):
    assert engine.check_pair("eta", "iota").agreement == "label_only"
    assert engine.check_pair("iota", "epsilon") is None


def test_quotes_are_verbatim_substrings(engine):
    texts = {c["text"] for key in TEXT for c in engine.labels.chunks(key)}
    for a, b in [("alpha", "beta"), ("delta", "alpha"), ("eta", "theta"), ("eta", "iota")]:
        for ev in engine.check_pair(a, b).evidence:
            if ev.quote:
                assert any(ev.quote in t for t in texts)
                assert ev.url and ev.set_id and ev.source_updated == "2025-01-02"
                assert ev.retrieved_at == "2026-12-14"


def test_common_word_brand_is_not_a_name(engine):
    assert engine.terms.names("gamma").search("a light meal") is None
    assert engine.terms.names("beta").search("take Zeta daily")


def test_no_flag_when_nothing_is_reported(engine):
    assert engine.check_pair("epsilon", "gamma") is None


def test_same_set_is_not_an_interaction(engine):
    assert engine.check_pair("alpha", "alpha") is None


def test_duplication_same_ingredient_and_same_class(engine):
    same = engine.duplication("alpha + beta", "beta + gamma", "A", "B")
    assert same[0].type == "DUPLICATION" and "beta" in same[0].why_flagged
    cls = engine.duplication("eta", "theta", "E", "T")
    assert cls[0].confidence == "LOW" and "Widget Inhibitor" in cls[0].why_flagged
    assert engine.duplication("eta", "iota", "E", "I") == []
    assert engine.duplication("alpha", "alpha", "A", "A")[0].agreement == "ingredient"


def test_check_list_orders_and_numbers_flags(engine):
    r = engine.check_list(["alpha", "beta", "gamma", "epsilon"])
    assert [f.id for f in r.flags] == [f"F{i}" for i in range(1, len(r.flags) + 1)]
    severities = [f.severity for f in r.flags]
    assert severities[0] == "SERIOUS" and "dose" in r.not_checked
    assert r.checked


def test_check_list_can_limit_pairs(engine):
    r = engine.check_list(["alpha", "beta", "gamma"], pairs=[(0, 2)])
    assert [f.drugs for f in r.flags] == [["alpha", "gamma"]]


def test_no_label_is_reported(engine):
    r = engine.check_list(["alpha", "unknownium"])
    assert r.no_label == ["unknownium"]


def test_accepts_resolved_drug_objects(engine):
    from medassist.nlu.schemas import ResolvedDrug

    d = [ResolvedDrug(input="Coumadex", ingredients=["alpha"], set_key="alpha", match="alias",
                      confidence=0.9),
         ResolvedDrug(input="beta", ingredients=["beta"], set_key="beta", match="exact",
                      confidence=1.0)]  # fmt: skip
    r = engine.check_list(d)
    assert r.flags[0].drugs == ["Coumadex", "beta"]


def test_no_flag_text_never_claims_safety(engine):
    r = engine.check_list(["alpha", "beta", "gamma", "delta", "eta", "theta"])
    blob = " ".join(
        [f.why_flagged + f.suggested_action + " ".join(f.notes) for f in r.flags]
        + r.checked
        + r.not_checked
    ).lower()
    assert " safe" not in blob and "no interaction" not in blob


def test_phrase_regex_variants():
    import re

    rx = re.compile(phrase_regex("Cytochrome P450 3A4 Inhibitors [MoA]".split(" [")[0]), re.I)
    assert rx.search("strong CYP3A4 inhibitors") and rx.search("cytochrome p450 3a4 inhibitor")
    rx = re.compile(phrase_regex("Nonsteroidal Anti-inflammatory Drug"), re.I)
    assert rx.search("other nonsteroidal anti inflammatory drugs (NSAIDs)")
    assert not re.compile(phrase_regex("statin"), re.I).search("prostatin")


def test_sentence_around_is_a_substring():
    text = "First one. The key drug is named here, and more follows. Last sentence."
    i = text.index("key")
    q = sentence_around(text, i, i + 3)
    assert q in text and q.startswith("The key") and q.endswith("follows.")
    long = "x" * 2000 + " drug " + "y" * 2000
    q = sentence_around(long, 2001, 2005)
    assert q in long and len(q) < 900


def test_build_pairs_dedupes_unordered_and_keeps_highest_level():
    raw = pd.DataFrame(
        [("1", "Aspirin", "2", "Warfarin", "Moderate"), ("2", "Warfarin", "1", "Aspirin", "Major"),
         ("3", "Mystery", "1", "Aspirin", "Major")],
        columns=["id_a", "drug_a", "id_b", "drug_b", "level"],
    )  # fmt: skip
    mapping = pd.DataFrame({"ddinter_name": ["Aspirin", "Warfarin", "Mystery"],
                            "ingredient": ["aspirin", "warfarin", None]})  # fmt: skip
    out = build_pairs(raw, mapping)
    assert len(out) == 1
    assert (out.ing_a[0], out.ing_b[0], out.level[0]) == ("aspirin", "warfarin", "Major")
