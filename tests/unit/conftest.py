import pandas as pd
import pytest

from medassist.kb.match import NameIndex

SETS = [
    "warfarin", "ibuprofen", "acetaminophen", "acetaminophen + hydrocodone", "lisinopril",
    "metformin", "sertraline", "amoxicillin", "amoxicillin + clavulanate", "hydroxyzine",
    "hydralazine", "clonidine", "clonazepam", "tramadol", "simvastatin", "sodium chloride",
    "calcium carbonate", "aspirin", "atorvastatin", "omeprazole", "albuterol", "diphenhydramine",
    "acetaminophen + diphenhydramine", "levothyroxine", "fluoxetine", "furosemide",
]  # fmt: skip

# (alias, set_key, kind, n_labels)
ALIASES = [
    ("advil", "ibuprofen", "brand", 7),
    ("motrin", "ibuprofen", "brand_stem", 13),
    ("coumadin", "warfarin", "brand", 4),
    ("tylenol", "acetaminophen", "brand_stem", 37),
    ("zestril", "lisinopril", "brand", 1),
    ("norco", "acetaminophen + hydrocodone", "brand", 5),
    ("augmentin", "amoxicillin + clavulanate", "brand", 3),
    ("relief", "ibuprofen", "brand", 5),
    ("relief", "acetaminophen", "brand", 4),
    ("warfarin sodium", "warfarin", "generic", 20),
    ("levothyroxine sodium", "levothyroxine", "generic", 30),
    ("paracetamol", "acetaminophen", "seed", 1),
    ("frusemide", "furosemide", "seed", 1),
    ("prozac", "fluoxetine", "brand", 2),
    ("diphenhydramine hydrochloride", "diphenhydramine", "brand", 9),
    ("diphenhydramine hydrochloride", "acetaminophen + diphenhydramine", "brand", 3),
]  # fmt: skip


@pytest.fixture(scope="session")
def index():
    from medassist.kb.names import normalize

    sets = pd.DataFrame(
        {"set_key": SETS, "n_labels": 1, "n_ingredients": [len(s.split(" + ")) for s in SETS]}
    )
    aliases = pd.DataFrame(
        [(a, normalize(a), k, kind, n) for a, k, kind, n in ALIASES],
        columns=["alias", "alias_norm", "set_key", "kind", "n_labels"],
    )
    return NameIndex(sets, aliases)
