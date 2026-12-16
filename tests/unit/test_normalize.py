import pytest

from medassist.kb.names import fold, ingredient_set, normalize, split_combo

NORMALIZE = [
    ("WARFARIN SODIUM", "warfarin"),
    ("Warfarin Sodium", "warfarin"),
    ("Atorvastatin Calcium Trihydrate", "atorvastatin"),
    ("Amlodipine Besylate", "amlodipine"),
    ("Metoprolol Tartrate", "metoprolol"),
    ("Metoprolol Succinate", "metoprolol"),
    ("Lisinopril Dihydrate", "lisinopril"),
    ("Sertraline Hydrochloride", "sertraline"),
    ("Sertraline HCl", "sertraline"),
    ("Morphine Sulfate", "morphine"),
    ("Hydrocodone Bitartrate", "hydrocodone"),
    ("Hydrocortisone Sodium Succinate", "hydrocortisone"),
    ("Dexamethasone Sodium Phosphate", "dexamethasone"),
    ("Doxycycline Hyclate", "doxycycline"),
    ("Lithium Carbonate", "lithium"),
    ("Clavulanate Potassium", "clavulanate"),
    ("Sodium Chloride", "sodium chloride"),
    ("Potassium Chloride", "potassium chloride"),
    ("Calcium Carbonate", "calcium carbonate"),
    ("Zinc Sulfate", "zinc sulfate"),
    ("Magnesium Sulfate", "magnesium sulfate"),
    ("sodium", "sodium"),
    ("Metformin ER", "metformin"),
    ("Metformin Hydrochloride Extended-Release Tablets", "metformin"),
    ("Ibuprofen 400 mg", "ibuprofen"),
    ("ibuprofen 200mg tablets", "ibuprofen"),
    ("Aspirin 81 MG", "aspirin"),
    ("Lisinopril (as dihydrate)", "lisinopril"),
    ("Acétaminophène", "acetaminophene"),
    ("  Ibuprofen   ", "ibuprofen"),
    ("IBUPROFEN.", "ibuprofen"),
    ("ibuprofen/", "ibuprofen"),
    ("vitamin b12", "vitamin b12"),
    ("risankizumab-rzaa", "risankizumab"),
    ("Adalimumab-fkjp", "adalimumab"),
    ("etanercept-szzs", "etanercept"),
    ("co-trimoxazole", "co trimoxazole"),
    ("beta-lactam", "beta lactam"),
    ("Estradiol Valerate", "estradiol"),
    ("Tramadol HCl USP", "tramadol"),
]


@pytest.mark.parametrize("raw,expected", NORMALIZE)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_fold_handles_accents_and_punctuation():
    assert fold("Crème-Brûlée!") == "creme brulee"


COMBOS = [
    ("hydrocodone and acetaminophen", ("acetaminophen", "hydrocodone")),
    ("Hydrocodone/Acetaminophen", ("acetaminophen", "hydrocodone")),
    ("hydrocodone, acetaminophen", ("acetaminophen", "hydrocodone")),
    ("hydrocodone + acetaminophen", ("acetaminophen", "hydrocodone")),
    ("Amoxicillin; Clavulanate Potassium", ("amoxicillin", "clavulanate")),
    ("warfarin and warfarin sodium", ("warfarin",)),
    ("ibuprofen", ("ibuprofen",)),
    ("", ()),
]


@pytest.mark.parametrize("raw,expected", COMBOS)
def test_combo_sets_are_sorted_and_deduplicated(raw, expected):
    assert ingredient_set(split_combo(raw)) == expected
