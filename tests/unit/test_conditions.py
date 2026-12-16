import json

import pandas as pd
import pytest

from medassist.kb.conditions import ConditionIndex, load_seed

ROWS = [
    ("D1", "Digestive System Diseases", ["C06"], []),
    ("D2", "Gastrointestinal Diseases", ["C06.405"], []),
    ("D3", "Stomach Diseases", ["C06.405.748"], []),
    ("D4", "Peptic Ulcer", ["C06.405.748.598"], ["Peptic Ulcers", "Ulcer, Peptic"]),
    ("D5", "Renal Insufficiency, Chronic", ["C12.777.419.780.750"], ["Chronic Kidney Disease"]),
    ("D6", "Hypertension", ["C14.907.489"], ["High Blood Pressure"]),
    ("D7", "Skin Ulcer", ["C17.800.862"], ["Ulcer"]),
    ("D8", "Foot Ulcer", ["C17.800.862.310"], ["Ulcer"]),
]


@pytest.fixture(scope="module")
def lexicon(tmp_path_factory):
    conditions = pd.DataFrame(
        [(ui, n, json.dumps(t), json.dumps(s)) for ui, n, t, s in ROWS],
        columns=["ui", "name", "tree_numbers", "terms"],
    )
    seed = pd.DataFrame(
        {
            "abbreviation": ["ckd", "htn", "xyz"],
            "mesh_name": ["Renal Insufficiency, Chronic", "Hypertension", "Not A Disease"],
        }
    )
    path = tmp_path_factory.mktemp("seed") / "seed.csv"
    seed.to_csv(path, index=False)
    ok, missing = load_seed(conditions, path)
    return ConditionIndex(conditions, ok), missing


def test_seed_with_unknown_mesh_name_is_reported(lexicon):
    _, missing = lexicon
    assert missing.abbreviation.tolist() == ["xyz"]


@pytest.mark.parametrize(
    "text,name",
    [
        ("Peptic Ulcer", "Peptic Ulcer"),
        ("peptic ulcer", "Peptic Ulcer"),
        ("PEPTIC ULCER", "Peptic Ulcer"),
        ("peptic ulcers", "Peptic Ulcer"),
        ("Ulcer, Peptic", "Peptic Ulcer"),
        ("high blood pressure", "Hypertension"),
        ("chronic kidney disease", "Renal Insufficiency, Chronic"),
        ("CKD", "Renal Insufficiency, Chronic"),
        ("htn", "Hypertension"),
        ("hypertensionn", "Hypertension"),
    ],
)
def test_resolve(lexicon, text, name):
    ix, _ = lexicon
    r = ix.resolve(text)
    assert r["status"] == "resolved"
    assert [ix.name(u) for u in r["uis"]] == [name]


def test_ambiguous_term_is_not_guessed(lexicon):
    ix, _ = lexicon
    r = ix.resolve("ulcer")
    assert r["status"] == "unresolved" and r["match"] == "ambiguous"
    assert r["uis"] == ["D7", "D8"]


def test_close_but_not_close_enough_suggests(lexicon):
    ix, _ = lexicon
    r = ix.resolve("hypertention")
    assert r["status"] == "unresolved" and r["candidates"] == ["Hypertension"]


@pytest.mark.parametrize("text", ["banana", "", "xx", "kidney zebra"])
def test_unknown(lexicon, text):
    ix, _ = lexicon
    r = ix.resolve(text)
    assert r["status"] == "unresolved" and r["candidates"] == []


def test_broader_terms_nearest_first(lexicon):
    ix, _ = lexicon
    assert ix.broader("D4") == [
        "Stomach Diseases",
        "Gastrointestinal Diseases",
        "Digestive System Diseases",
    ]
    assert ix.broader("D6") == []


def test_synonyms_include_preferred_name(lexicon):
    ix, _ = lexicon
    assert ix.synonyms("D4") == ["Peptic Ulcer", "Peptic Ulcers", "Ulcer, Peptic"]
