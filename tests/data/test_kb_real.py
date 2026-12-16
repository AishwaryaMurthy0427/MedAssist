import pytest

from medassist.kb.classes import ClassIndex
from medassist.kb.conditions import ConditionIndex
from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex

pytestmark = pytest.mark.skipif(
    not (KB_DIR / "aliases.parquet").exists(), reason="knowledge base not built"
)


@pytest.fixture(scope="module")
def index():
    return NameIndex.load()


@pytest.mark.parametrize(
    "query,expected",
    [
        ("warfarin", ("warfarin",)),
        ("Warfarin Sodium", ("warfarin",)),
        ("ibuprofen", ("ibuprofen",)),
        ("Advil", ("ibuprofen",)),
        ("Zestril", ("lisinopril",)),
        ("Tylenol", ("acetaminophen",)),
        ("paracetamol", ("acetaminophen",)),
        ("salbutamol", ("albuterol",)),
        ("Coumadin", ("warfarin",)),
        ("hydrocodone and acetaminophen", ("acetaminophen", "hydrocodone")),
        ("metformin hydrochloride", ("metformin",)),
    ],
)
def test_common_names_resolve_to_the_expected_ingredients(index, query, expected):
    m = index.resolve(query)
    assert m.status == "resolved", m
    assert m.ingredients == expected


def test_doliprane_is_unknown_to_the_us_label_corpus(index):
    m = index.resolve("Doliprane")
    assert m.status == "unresolved" and m.ingredients == () and m.question


def test_typo_is_never_accepted_silently(index):
    m = index.resolve("ibuprophen")
    assert m.status == "unresolved" and "ibuprofen" in m.candidates


def test_resolved_fuzzy_matches_always_ask_for_confirmation(index):
    for typo in ("sertralin", "lisinoprill", "amoxicilin", "simvastatine"):
        m = index.resolve(typo)
        assert m.match != "fuzzy" or m.status != "resolved" or m.question


def test_conditions_and_broader_terms():
    ix = ConditionIndex.load(KB_DIR)
    ckd = ix.resolve("CKD")
    assert [ix.name(u) for u in ckd["uis"]] == ["Renal Insufficiency, Chronic"]
    ulcer = ix.resolve("peptic ulcer")
    assert ulcer["status"] == "resolved"
    assert "Gastrointestinal Diseases" in ix.broader(ulcer["uis"][0])


def test_classes_exist_for_a_common_drug():
    assert ClassIndex.load(KB_DIR).classes_of("ibuprofen")
