import json

import pandas as pd

from medassist.kb import aliases as A
from medassist.kb import fallback as F
from medassist.kb import ingredients as I
from medassist.kb import rxnorm
from medassist.kb.classes import ClassIndex


def label(set_id, generic="", substance="", brand="", epc=(), moa=()):
    return {
        "set_id": set_id,
        "effective_time": "20240101",
        "product_type": "HUMAN PRESCRIPTION DRUG",
        "generic_name": generic,
        "brand_name": brand,
        "substance_name": substance,
        "pharm_class_epc": json.dumps(list(epc)),
        "pharm_class_moa": json.dumps(list(moa)),
        "pharm_class_cs": "[]",
        "pharm_class_pe": "[]",
    }


def tiny():
    return pd.DataFrame(
        [
            label(
                "a",
                "WARFARIN SODIUM",
                "WARFARIN SODIUM",
                "Coumadin",
                epc=["Vitamin K Antagonist [EPC]"],
            ),
            label("b", "WARFARIN", "WARFARIN SODIUM", "Jantoven"),
            label(
                "c",
                "AMLODIPINE AND ATORVASTATIN",
                "AMLODIPINE BESYLATE; ATORVASTATIN CALCIUM TRIHYDRATE",
                "Caduet",
            ),
            label("d", "Ibuprofen", "", "Advil Liqui-Gels; Advil Migraine"),
            label("e", "Ibuprofen", "IBUPROFEN", "Advil Cold"),
            label("f", "", "", ""),
        ]
    )


def test_ingredient_sets_strip_salts_and_sort():
    sets, *_ = I.build(tiny())
    keys = set(sets.set_key)
    assert {"warfarin", "amlodipine + atorvastatin", "ibuprofen"} <= keys
    assert sets.set_index("set_key").loc["warfarin", "n_labels"] == 2


def test_label_without_any_name_is_dropped():
    _, _, _, labels = I.build(tiny())
    assert "f" not in set(labels.set_id)


def test_generic_name_used_when_substance_missing():
    _, _, _, labels = I.build(tiny())
    assert labels.set_index("set_id").loc["d", "set_key"] == "ibuprofen"


def test_brands_are_split_on_semicolon():
    _, aliases, _, _ = I.build(tiny())
    brands = set(aliases[aliases.kind == "brand"].alias)
    assert {"coumadin", "jantoven", "caduet", "advil liqui gels", "advil migraine"} <= brands


def test_brand_stem_needs_one_dominant_single_ingredient():
    _, aliases, _, _ = I.build(tiny())
    stems = aliases[aliases.kind == "brand_stem"].set_index("alias")
    assert stems.loc["advil", "set_key"] == "ibuprofen"


def test_brand_stem_dropped_when_split_between_ingredients():
    sets = pd.DataFrame({"set_key": ["a", "b"], "n_labels": 1, "n_ingredients": 1})
    aliases = pd.DataFrame(
        [("zorix one", "zorix one", "a", "brand", 5), ("zorix two", "zorix two", "b", "brand", 5)],
        columns=["alias", "alias_norm", "set_key", "kind", "n_labels"],
    )
    assert I.brand_stems(aliases, sets).empty


def test_stem_is_a_whole_word_not_a_prefix():
    sets = pd.DataFrame({"set_key": ["a"], "n_labels": 1, "n_ingredients": 1})
    aliases = pd.DataFrame(
        [
            ("ultramicrosize thing", "x", "a", "brand", 5),
            ("ultramicrosize other", "y", "a", "brand", 5),
        ],
        columns=["alias", "alias_norm", "set_key", "kind", "n_labels"],
    )
    stems = I.brand_stems(aliases, sets)
    assert "ultram" not in set(stems.alias)


def test_classes_are_collected_per_set():
    _, _, classes, _ = I.build(tiny())
    row = classes[classes.set_key == "warfarin"].iloc[0]
    assert row.class_name == "Vitamin K Antagonist [EPC]" and row.class_type == "epc"


def test_class_index_unions_combination_with_singles():
    classes = pd.DataFrame(
        {
            "set_key": ["a", "b", "a + b"],
            "class_type": ["epc", "moa", "epc"],
            "class_name": ["A class", "B class", "Combo class"],
            "n_labels": [1, 1, 1],
        }
    )
    ix = ClassIndex(classes)
    assert ix.classes_of("a") == [("epc", "A class")]
    assert ix.classes_of("a + b") == [
        ("epc", "Combo class"),
        ("epc", "A class"),
        ("moa", "B class"),
    ]
    assert ix.classes_of("zzz") == []


def test_seed_with_missing_target_is_reported(tmp_path):
    seed = tmp_path / "s.csv"
    seed.write_text("alias,ingredient\nparacetamol,acetaminophen\nfoo,nothing\n")
    sets = pd.DataFrame({"set_key": ["acetaminophen + hydrocodone"]})
    aliases, missing = A.apply_seeds(pd.DataFrame(columns=A.COLUMNS), sets, seed)
    assert aliases.alias.tolist() == ["paracetamol"] and aliases.kind.tolist() == ["seed"]
    assert missing.alias.tolist() == ["foo"]


# fallback from label text
VOCAB = {"doxycycline", "ibuprofen", "alcohol", "water", "glycerin", "menthol"}


def test_fallback_vocabulary_drops_salt_metal_and_form_words():
    sets = pd.DataFrame({"set_key": ["warfarin + sodium", "cream + menthol", "ibuprofen"]})
    assert F.vocabulary(sets) == {"warfarin", "menthol", "ibuprofen"}


def test_find_names_takes_longest_match_and_strips_salts():
    vocab = {"doxycycline", "doxycycline hyclate x"}
    assert F.find_names("Doxycycline Hyclate", vocab) == {"doxycycline": 1}


def test_active_ingredient_text_is_cut_at_purpose():
    text = "Active ingredient Menthol 5% Purpose Pain reliever ibuprofen"
    assert F.resolve_label(text, "", VOCAB) == ("menthol",)


def test_product_text_needs_two_mentions():
    product = "Brandex DOXYCYCLINE HYCLATE DOXYCYCLINE HYCLATE GLYCERIN LACTOSE"
    assert F.resolve_label("", product, VOCAB) == ("doxycycline",)


def test_too_many_actives_is_not_a_medicine():
    vocab = {f"drug{i}x" for i in range(6)}
    text = "Active ingredients " + " ".join(sorted(vocab))
    assert F.resolve_label(text, "", vocab) == ()


# RxNorm client with a fake network
class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_rxnorm_caches_and_parses(tmp_path, monkeypatch):
    calls = []
    body = {
        "relatedGroup": {
            "conceptGroup": [
                {"tty": "IN", "conceptProperties": [{"rxcui": "1", "name": "warfarin"}]},
                {"tty": "BN", "conceptProperties": [{"rxcui": "2", "name": "Coumadin"}]},
                {"tty": "XX"},
            ]
        }
    }

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        return FakeResponse(body)

    monkeypatch.setattr(rxnorm.requests, "get", fake_get)
    rx = rxnorm.RxNorm(tmp_path / "c.sqlite", per_second=1000)
    first = rx.related("1", "IN BN")
    second = rx.related("1", "IN BN")
    assert first == second == {"IN": [("1", "warfarin")], "BN": [("2", "Coumadin")], "XX": []}
    assert len(calls) == 1


def test_rxnorm_gives_up_quietly_after_failures(tmp_path, monkeypatch):
    def broken(url, params=None, timeout=None):
        raise rxnorm.requests.ConnectionError("down")

    monkeypatch.setattr(rxnorm.requests, "get", broken)
    monkeypatch.setattr(rxnorm.time, "sleep", lambda s: None)
    rx = rxnorm.RxNorm(tmp_path / "c.sqlite", per_second=1000)
    assert rx.candidates("warfarin") == []


def test_combination_label_aliases_each_substance_to_itself_not_to_the_combination():
    df = pd.DataFrame(
        [
            label(
                "x",
                "GLIPIZIDE AND METFORMIN HYDROCHLORIDE",
                "GLIPIZIDE; METFORMIN HYDROCHLORIDE",
                "",
            ),
            label("y", "METFORMIN HYDROCHLORIDE", "METFORMIN HYDROCHLORIDE", ""),
        ]
    )
    _, aliases, _, _ = I.build(df)
    hits = aliases[aliases.alias == "metformin hydrochloride"]
    assert set(hits.set_key) == {"metformin"}
    whole = aliases[aliases.alias == "glipizide and metformin hydrochloride"]
    assert set(whole.set_key) == {"glipizide + metformin"}
