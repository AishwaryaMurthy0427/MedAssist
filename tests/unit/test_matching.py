import pytest

from tests.unit.conftest import SETS

SINGLE = [s for s in SETS if " + " not in s]

EXACT = [
    "warfarin", "ibuprofen", "metformin", "WARFARIN", "  Sertraline  ", "lisinopril",
    "tramadol", "atorvastatin", "Omeprazole", "albuterol", "sodium chloride", "calcium carbonate",
    "clavulanate",
]  # fmt: skip


@pytest.mark.parametrize("query", EXACT)
def test_exact(index, query):
    m = index.resolve(query)
    assert m.status == "resolved" and m.match == "exact" and m.confidence == 1.0
    assert m.question is None


ALIAS = [
    ("advil", ("ibuprofen",)),
    ("ADVIL", ("ibuprofen",)),
    ("Motrin", ("ibuprofen",)),
    ("coumadin", ("warfarin",)),
    ("Tylenol", ("acetaminophen",)),
    ("zestril", ("lisinopril",)),
    ("norco", ("acetaminophen", "hydrocodone")),
    ("Augmentin", ("amoxicillin", "clavulanate")),
    ("paracetamol", ("acetaminophen",)),
    ("Paracetamol", ("acetaminophen",)),
    ("frusemide", ("furosemide",)),
    ("warfarin sodium", ("warfarin",)),
    ("prozac", ("fluoxetine",)),
    ("levothyroxine sodium", ("levothyroxine",)),
]


@pytest.mark.parametrize("query,expected", ALIAS)
def test_alias(index, query, expected):
    m = index.resolve(query)
    assert m.status == "resolved" and m.match == "alias"
    assert m.ingredients == expected


def test_brand_stem_has_lower_confidence_than_generic(index):
    assert index.resolve("tylenol").confidence < index.resolve("warfarin sodium").confidence


NORMALIZED = [
    ("warfarin sodium tablets", ("warfarin",)),
    ("Ibuprofen Tablets", ("ibuprofen",)),
    ("ibuprofen 400 mg", ("ibuprofen",)),
    ("metformin ER 500mg", ("metformin",)),
    ("Sertraline Hydrochloride", ("sertraline",)),
    ("sertraline HCl", ("sertraline",)),
    ("tramadol hydrochloride", ("tramadol",)),
    ("aspirin 81 mg", ("aspirin",)),
    ("Atorvastatin Calcium", ("atorvastatin",)),
    ("clavulanate potassium", ("clavulanate",)),
]


@pytest.mark.parametrize("query,expected", NORMALIZED)
def test_normalized(index, query, expected):
    m = index.resolve(query)
    assert m.status == "resolved" and m.match == "normalized"
    assert m.ingredients == expected


COMBOS = [
    ("hydrocodone and acetaminophen", ("acetaminophen", "hydrocodone")),
    ("Hydrocodone/Acetaminophen", ("acetaminophen", "hydrocodone")),
    ("hydrocodone + acetaminophen", ("acetaminophen", "hydrocodone")),
    ("amoxicillin and clavulanate potassium", ("amoxicillin", "clavulanate")),
    ("acetaminophen, diphenhydramine", ("acetaminophen", "diphenhydramine")),
    ("warfarin and ibuprofen", ("ibuprofen", "warfarin")),
]


@pytest.mark.parametrize("query,expected", COMBOS)
def test_combinations_resolve_to_sorted_set(index, query, expected):
    m = index.resolve(query)
    assert m.status == "resolved" and m.ingredients == expected


def test_combination_with_unknown_part_is_unresolved(index):
    m = index.resolve("warfarin and doliprane")
    assert m.status == "unresolved" and m.ingredients == ()


FUZZY_ACCEPT = [
    ("sertralin", "sertraline"),
    ("lisinoprill", "lisinopril"),
    ("amoxicilin", "amoxicillin"),
    ("metformine", "metformin"),
    ("simvastatine", "simvastatin"),
    ("atorvastatn", "atorvastatin"),
    ("omeprazol", "omeprazole"),
    ("warfarine", "warfarin"),
    ("clonidin", "clonidine"),
]


@pytest.mark.parametrize("query,expected", FUZZY_ACCEPT)
def test_fuzzy_accepts_one_letter_slips_in_long_names_but_asks_to_confirm(index, query, expected):
    m = index.resolve(query)
    assert m.status == "resolved" and m.match == "fuzzy"
    assert m.ingredients == (expected,)
    assert m.question and "confirm" in m.question
    assert 0.92 <= m.confidence < 1.0


FUZZY_ASK = [
    ("ibuprophen", "ibuprofen"),
    ("ibuprofin", "ibuprofen"),
    ("lisinopryl", "lisinopril"),
    ("metfromin", "metformin"),
    ("clonazepan", "clonazepam"),
    ("hydroxyzyne", "hydroxyzine"),
    ("sertralyne", "sertraline"),
    ("tramadal", "tramadol"),
]


@pytest.mark.parametrize("query,suggestion", FUZZY_ASK)
def test_fuzzy_below_threshold_asks_and_does_not_resolve(index, query, suggestion):
    m = index.resolve(query)
    assert m.status == "unresolved" and m.ingredients == ()
    assert suggestion in m.candidates
    assert m.question.startswith("Did you mean")


LOOKALIKES = [
    ("hydralazine", ("hydralazine",)),
    ("hydroxyzine", ("hydroxyzine",)),
    ("clonidine", ("clonidine",)),
    ("clonazepam", ("clonazepam",)),
]


@pytest.mark.parametrize("query,expected", LOOKALIKES)
def test_look_alike_names_that_exist_never_swap(index, query, expected):
    m = index.resolve(query)
    assert m.match == "exact" and m.ingredients == expected


UNKNOWN = ["doliprane", "zzzz", "qwertyuiop", "metoprolol", "123", "", "   ", "ab", "xyz"]


@pytest.mark.parametrize("query", UNKNOWN)
def test_unknown_asks_instead_of_guessing(index, query):
    m = index.resolve(query)
    assert m.status == "unresolved" and m.ingredients == () and m.candidates == []
    assert m.question


def test_generic_looking_alias_shared_with_combinations_resolves_to_the_plain_ingredient(index):
    m = index.resolve("Diphenhydramine Hydrochloride")
    assert m.status == "resolved" and m.ingredients == ("diphenhydramine",)


def test_ambiguous_brand_lists_candidates(index):
    m = index.resolve("relief")
    assert m.status == "unresolved" and m.match == "ambiguous"
    assert set(m.candidates) == {"ibuprofen", "acetaminophen"}
    assert "relief" in m.question


@pytest.mark.parametrize("name", SINGLE)
def test_case_and_spacing_never_change_the_answer(index, name):
    expected = index.resolve(name).ingredients
    for variant in (name.upper(), f"  {name}  ", name.title(), f"{name}."):
        assert index.resolve(variant).ingredients == expected


@pytest.mark.parametrize("name", SINGLE)
def test_resolved_fuzzy_always_carries_a_question(index, name):
    typo = name[:-1]  # drop the last letter
    m = index.resolve(typo)
    if m.match == "fuzzy" and m.status == "resolved":
        assert m.question
