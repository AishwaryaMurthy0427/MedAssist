import pandas as pd
import pytest

from medassist.kb.bdpm import (
    COMPO_COLUMNS,
    PRODUCT_COLUMNS,
    LayoutError,
    brand_name,
    build_bridge,
    check_composition,
    check_products,
    cleaned,
    map_substance,
    substances,
    variants,
)
from medassist.kb.match import NameIndex
from medassist.nlu.schemas import ResolvedDrug
from medassist.safety import language
from medassist.safety.pipeline import french_notice


def products(rows):
    full = [
        [cis, name, "comprime", "orale", status, "Procedure nationale", "Commercialisee",
         "01/01/2000", "", "", "LAB", "Non"]
        for cis, name, status in rows
    ]  # fmt: skip
    return pd.DataFrame(full, columns=PRODUCT_COLUMNS)


def compo(rows):
    full = [[c, "comprime", "00001", s, "1 mg", "un comprime", n, str(k)] for c, s, n, k in rows]
    return pd.DataFrame(full, columns=COMPO_COLUMNS)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("DOLIPRANE 1000 mg, comprimé", "doliprane"),
        ("Voltarène Emulgel 1 %, gel", "voltarene emulgel"),
        ("A 313 200 000 UI POUR CENT, pommade", "a"),
        ("TAHOR 10 mg, comprimé pelliculé", "tahor"),
        ("PARACETAMOL BIOGARAN 500 mg, gélule", "paracetamol biogaran"),
    ],
)
def test_brand_name(text, expected):
    assert brand_name(text) == expected


def test_layout_checks_pass_on_good_frames_and_stop_on_bad_ones():
    ok = products([("60234100", "DOLIPRANE 500 mg", "Autorisation active")])
    check_products(ok)
    with pytest.raises(LayoutError):
        check_products(products([("123", "X", "Autorisation active")]))
    with pytest.raises(LayoutError):
        check_products(products([("60234100", "X", "Active")]))
    bad_date = ok.copy()
    bad_date["authorised"] = "2000-01-01"
    with pytest.raises(LayoutError):
        check_products(bad_date)
    check_composition(compo([("60234100", "PARACETAMOL", "SA", 1)]))
    with pytest.raises(LayoutError):
        check_composition(compo([("60234100", "PARACETAMOL", "XX", 1)]))
    with pytest.raises(LayoutError):
        check_composition(compo([("60234100", "PARACETAMOL", "SA", "a")]))
    with pytest.raises(LayoutError):
        check_composition(pd.DataFrame(columns=COMPO_COLUMNS))


def test_moiety_row_is_preferred_over_the_salt_row():
    c = compo([
        ("60004932", "CHLORHYDRATE DE METFORMINE", "SA", 1),
        ("60004932", "METFORMINE", "FT", 1),
        ("60004932", "VILDAGLIPTINE", "SA", 2),
    ])  # fmt: skip
    assert substances(c) == {"60004932": ["METFORMINE", "VILDAGLIPTINE"]}


def test_cleaning_and_variants():
    assert cleaned("CHLORHYDRATE DE TRAMADOL") == "tramadol"
    assert cleaned("LOSARTAN POTASSIQUE") == "losartan"
    assert cleaned("MALÉATE D'ÉNALAPRIL") == "enalapril"
    assert "ibuprofen" in variants("ibuprofène")
    assert "metformin" in variants("metformine")
    assert "acetylsalicylic acid" in variants("acide acétylsalicylique")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("PARACÉTAMOL", "acetaminophen"),  # an English alias of the knowledge base
        ("CHLORHYDRATE DE TRAMADOL", "tramadol"),
        ("TRAMADOL", "tramadol"),
        ("LEVOTHYROXINE SODIQUE", "levothyroxine"),
        ("IBUPROFÈNE (LYSINATE D')", "ibuprofen"),
        ("METFORMINE", "metformin"),
    ],
)
def test_substance_is_mapped(index, name, expected):
    key, _ = map_substance(name, index)
    assert key == expected


@pytest.mark.parametrize(
    "name,why",
    [
        ("TITANE (DIOXYDE DE)", "parenthesis"),
        ("CHLORURE DE SODIUM", "unmatched"),  # the salt is the substance: no cation shortcut
        ("MOTRIN", "unmatched"),  # a brand stem is not a substance name
        ("ARNICA MONTANA POUR PRÉPARATIONS HOMÉOPATHIQUES", "unmatched"),
    ],
)
def test_substance_is_not_guessed(index, name, why):
    key, how = map_substance(name, index)
    assert key is None and how == why


def test_seed_pairs_are_used_only_when_the_target_exists(index):
    assert map_substance("zorglub", index, {"zorglub": "warfarin"}) == ("warfarin", "seed")
    assert map_substance("zorglub", index, {"zorglub": "nothere"})[0] is None


def test_bridge_keeps_only_fully_mapped_active_products(index):
    p = products([
        ("60000001", "DOLIPRANE 1000 mg, comprimé", "Autorisation active"),
        ("60000002", "DOLIPRANE 500 mg, comprimé", "Autorisation active"),
        ("60000003", "IXPRIM 37,5 mg/325 mg, comprimé", "Autorisation active"),
        ("60000004", "OLDDRUG 5 mg, comprimé", "Autorisation abrogée"),
        ("60000005", "ZORGLUB 5 mg, comprimé", "Autorisation active"),
        ("60000006", "ADVIL 200 mg, comprimé", "Autorisation active"),
        ("60000007", "XY 5 mg, comprimé", "Autorisation active"),
        ("60000008", "MIXTE 5 mg, comprimé", "Autorisation active"),
    ])  # fmt: skip
    c = compo([
        ("60000001", "PARACÉTAMOL", "SA", 1),
        ("60000002", "PARACÉTAMOL", "SA", 1),
        ("60000003", "PARACÉTAMOL", "SA", 1),
        ("60000003", "CHLORHYDRATE DE TRAMADOL", "SA", 2),
        ("60000004", "METFORMINE", "SA", 1),
        ("60000005", "SUBSTANCE INCONNUE", "SA", 1),
        ("60000006", "IBUPROFÈNE", "SA", 1),
        ("60000007", "METFORMINE", "SA", 1),
        ("60000008", "PARACÉTAMOL", "SA", 1),
        ("60000008", "SUBSTANCE INCONNUE", "SA", 2),
    ])  # fmt: skip
    aliases, report, unmatched = build_bridge(p, c, index)
    got = dict(zip(aliases.alias, aliases.set_key, strict=True))
    assert got == {"doliprane": "acetaminophen", "ixprim": "acetaminophen + tramadol"}
    assert set(aliases.kind) == {"fr_brand"}
    assert aliases.set_index("alias").loc["doliprane", "n_labels"] == 2
    assert report["products_active"] == 7
    assert report["brands_already_known_in_english"] == 1  # advil keeps its English meaning
    assert report["skipped"]["brand name too short"] == 1
    assert dict(unmatched) == {"SUBSTANCE INCONNUE": 2}


def test_bridge_is_off_by_default_and_marks_the_source(index, tmp_path, monkeypatch):
    sets = pd.DataFrame({"set_key": ["acetaminophen", "ibuprofen"], "n_labels": 1,
                         "n_ingredients": 1})  # fmt: skip
    aliases = pd.DataFrame(
        [("advil", "advil", "ibuprofen", "brand", 7)],
        columns=["alias", "alias_norm", "set_key", "kind", "n_labels"],
    )
    bridge = pd.DataFrame(
        [("doliprane", "doliprane", "acetaminophen", "fr_brand", 3)], columns=aliases.columns
    )
    sets.to_parquet(tmp_path / "ingredient_sets.parquet")
    aliases.to_parquet(tmp_path / "aliases.parquet")
    bridge.to_parquet(tmp_path / "bdpm_brands.parquet")
    monkeypatch.delenv("MEDASSIST_FRENCH_BRANDS", raising=False)
    assert NameIndex.load(tmp_path).resolve("Doliprane").status == "unresolved"
    monkeypatch.setenv("MEDASSIST_FRENCH_BRANDS", "1")
    on = NameIndex.load(tmp_path).resolve("Doliprane")
    assert on.status == "resolved" and on.ingredients == ("acetaminophen",)
    assert on.source == "french" and on.confidence == 0.9
    english = NameIndex.load(tmp_path, french=True).resolve("Advil")
    assert english.source is None
    assert NameIndex.load(tmp_path, french=False).resolve("Doliprane").status == "unresolved"


def test_notice_names_the_reading_and_the_us_label_caveat():
    d = ResolvedDrug(input="Doliprane", ingredients=["acetaminophen"], set_key="acetaminophen",
                     match="alias", confidence=0.9, source="french")  # fmt: skip
    text = french_notice([d], "2026-11-30")
    assert "updated 2026-11-30" in text
    assert "Doliprane as acetaminophen" in text and "US drug labels" in text
    assert "French product information" in text
    assert language.is_clean(text)
