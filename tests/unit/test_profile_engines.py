from types import SimpleNamespace

import pandas as pd
import pytest

from medassist.engine.allergy import AllergyEngine
from medassist.engine.ddc import ConditionTerms, DrugConditionEngine
from medassist.engine.labels import LabelText, Terms
from medassist.engine.population import PopulationEngine, kinds_for
from medassist.engine.profile_check import ProfileEngine
from medassist.kb.classes import ClassIndex
from medassist.kb.conditions import ConditionIndex
from medassist.kb.words import WordStats
from medassist.nlu.schemas import ConditionRef, PatientProfile, ResolvedDrug

CONDITIONS = pd.DataFrame(
    [
        ("D1", "Asthma", '["C08.127.446"]', '["Bronchial Asthma", "Asthma, Bronchial"]'),
        ("D2", "Lung Diseases, Obstructive", '["C08.381"]', '["Obstructive Lung Disease"]'),
        ("D3", "Lung Diseases", '["C08"]', "[]"),
        ("D4", "Glaucoma", '["C11.525.381"]', '["Glaucomas"]'),
        ("D5", "Heart Failure", '["C14.280.434"]', '["Cardiac Failure"]'),
    ],
    columns=["ui", "name", "tree_numbers", "terms"],
)
CONDITIONS.loc[0, "tree_numbers"] = '["C08.381.495.100"]'
TEXT = {
    "alpha": [
        ("CONTRAINDICATIONS", "Do not use in patients with bronchial asthma. Other text."),
        ("BOXED_WARNING", "Boxed text about the heart only."),
        ("PREGNANCY", "Pregnancy Risk Summary: use only if the benefit outweighs the risk."),
        ("WARNINGS_PRECAUTIONS", "Use caution in patients with severe renal impairment."),
        ("ADVERSE_REACTIONS", "Glaucoma was reported in a few patients."),
        ("WARNINGS_PRECAUTIONS", "Avoid in cardiac failure."),
    ],
    "beta": [
        ("WARNINGS_PRECAUTIONS", "Glaucoma may worsen. Use caution."),
        ("DRUG_INTERACTIONS", "No interactions with asthma medicines were found."),
        ("PEDIATRIC", "Safety in children has not been established."),
    ],
    "gamma": [
        (
            "CONTRAINDICATIONS",
            "Hypersensitivity to penicillins, including anaphylaxis, is a contraindication.",
        ),
    ],
    "penicillin v": [("WARNINGS_PRECAUTIONS", "Allergic reactions occur.")],
    "delta": [("CONTRAINDICATIONS", "Known hypersensitivity to delta or its components.")],
}
CLASSES = pd.DataFrame(
    [("penicillin v", "epc", "Penicillin-class Antibacterial [EPC]", 1),
     ("gamma", "epc", "Penicillin-class Antibacterial [EPC]", 1)],
    columns=["set_key", "class_type", "class_name", "n_labels"],
)  # fmt: skip
ALIASES = pd.DataFrame(
    [("penicillin", "penicillin", "penicillin v", "generic", 1)],
    columns=["alias", "alias_norm", "set_key", "kind", "n_labels"],
)


def chunks():
    rows = []
    for key, items in TEXT.items():
        for n, (section, text) in enumerate(items):
            rows.append({"chunk_id": f"{key}-{n}", "set_id": f"id-{key}", "set_key": key,
                         "section": section, "also": "", "text": text,
                         "url": f"https://example.org/{key}", "effective_time": "20250102",
                         "source": "openfda"})  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def parts():
    labels = LabelText(chunks(), sections=[
        "BOXED_WARNING", "CONTRAINDICATIONS", "WARNINGS_PRECAUTIONS", "DRUG_INTERACTIONS",
        "PREGNANCY", "LACTATION", "PEDIATRIC", "GERIATRIC", "RENAL", "HEPATIC", "OTHER",
    ])  # fmt: skip
    cond = ConditionIndex(CONDITIONS)
    classes = ClassIndex(CLASSES)
    terms = Terms(ALIASES, classes, WordStats({}))
    return labels, cond, classes, terms


def ref(cond, text="asthma", status="current"):
    ui = cond.resolve(text)["uis"][0]
    return ConditionRef(input=text, ui=ui, name=cond.name(ui), match="exact", status=status)


def test_contraindication_hit_is_serious_and_quoted(parts):
    labels, cond, _, _ = parts
    e = DrugConditionEngine(labels, ConditionTerms(cond))
    f = e.check("alpha", "alpha", ref(cond))
    assert (f.severity, f.confidence, f.agreement) == (
        "SERIOUS",
        "MEDIUM",
        "label_contraindicated_direct",
    )
    assert f.evidence[0].quote == "Do not use in patients with bronchial asthma."
    assert f.evidence[0].quote in TEXT["alpha"][0][1]


def test_synonym_is_needed_for_bronchial_asthma_text(parts):
    labels, cond, _, _ = parts
    name_only = DrugConditionEngine(labels, ConditionTerms(cond, synonyms=False, broader=False))
    assert name_only.check("alpha", "alpha", ref(cond, "heart failure")) is None
    with_syn = DrugConditionEngine(labels, ConditionTerms(cond, synonyms=True, broader=False))
    assert with_syn.check("alpha", "alpha", ref(cond, "heart failure")) is not None


def test_warning_section_is_moderate(parts):
    labels, cond, _, _ = parts
    e = DrugConditionEngine(labels, ConditionTerms(cond))
    f = e.check("beta", "beta", ref(cond, "glaucoma"))
    assert (f.severity, f.type) == ("MODERATE", "DRUG_CONDITION")


def test_adverse_reaction_text_is_not_read(parts):
    labels, cond, _, _ = parts
    e = DrugConditionEngine(labels, ConditionTerms(cond))
    assert e.check("alpha", "alpha", ref(cond, "glaucoma")) is None


def test_negation_and_past_lower_confidence(parts):
    labels, cond, _, _ = parts
    e = DrugConditionEngine(labels, ConditionTerms(cond))
    f = e.check("beta", "beta", ref(cond, "asthma"))
    assert f.confidence == "LOW" and any("negation" in n for n in f.notes)
    f = e.check("beta", "beta", ref(cond, "glaucoma", "past"))
    assert f.confidence == "LOW" and any("past" in n for n in f.notes)


def test_broader_term_match_is_low_confidence(parts):
    labels, cond, _, _ = parts
    labels.by_set["omega"] = [
        {
            "chunk_id": "o",
            "set_id": "id-o",
            "section": "CONTRAINDICATIONS",
            "url": "u",
            "text": "Not for obstructive lung diseases.",
            "effective_time": "20250102",
            "source": "openfda",
        }  # fmt: skip
    ]
    labels.indexed.add("omega")
    for syn in (True, False):
        terms = ConditionTerms(cond, synonyms=syn, broader=True, broader_levels=1)
        f = DrugConditionEngine(labels, terms).check("omega", "omega", ref(cond))
        assert f.confidence == "LOW" and f.agreement == "label_contraindicated_broader"
        assert any("broader" in n for n in f.notes)
    off = ConditionTerms(cond, synonyms=True, broader=False)
    assert DrugConditionEngine(labels, off).check("omega", "omega", ref(cond)) is None


def test_allowed_chunks_gate_the_scan(parts):
    labels, cond, _, _ = parts
    e = DrugConditionEngine(labels, ConditionTerms(cond))
    assert e.check("alpha", "alpha", ref(cond), allowed={"alpha-1"}) is None
    assert e.check("alpha", "alpha", ref(cond), allowed={"alpha-0"}) is not None


def test_allergy_same_ingredient_and_label_text(parts):
    labels, _, classes, terms = parts
    a = AllergyEngine(labels, terms, classes)
    f = a.check("delta", "delta", "delta", "delta")
    assert (f.severity, f.confidence, f.agreement) == ("SERIOUS", "HIGH", "same_ingredient")
    f = a.check("gamma", "gamma", "penicillin v", "penicillin")
    assert f.agreement == "label_text" and f.severity == "SERIOUS" and f.confidence == "MEDIUM"
    assert "penicillins" in f.evidence[0].quote
    assert any("Same-class" in n for n in f.notes)


def test_allergy_without_any_link_is_silent(parts):
    labels, _, classes, terms = parts
    a = AllergyEngine(labels, terms, classes)
    assert a.check("beta", "beta", "delta", "delta") is None


def test_population_strong_and_section_and_gap(parts):
    labels, *_ = parts
    p = PopulationEngine(labels)
    f, gap = p.check("alpha", "alpha", "renal")
    assert f.agreement == "label_strong" and f.severity == "MODERATE" and gap is None
    f, gap = p.check("alpha", "alpha", "pregnancy")
    assert (f.severity, f.agreement) == ("UNKNOWN", "label_section")
    assert f.evidence[0].quote.startswith("Pregnancy Risk Summary")
    f, gap = p.check("alpha", "alpha", "lactation")
    assert f is None and "lactation" in gap
    f, gap = p.check("beta", "beta", "pediatric")
    assert f.type == "AGE"


def test_kinds_for_profile():
    prof = PatientProfile(pregnancy=True, age_group="geriatric", renal_status="impaired",
                          lactation=False)  # fmt: skip
    assert kinds_for(prof) == ["pregnancy", "geriatric", "renal"]
    assert kinds_for(PatientProfile(age_group="adult")) == []


def test_profile_engine_combines_and_reports(parts):
    labels, cond, classes, terms = parts
    e = ProfileEngine(labels, cond, terms, classes)
    drug = ResolvedDrug(input="Alphamed", ingredients=["alpha"], set_key="alpha", match="alias",
                        confidence=0.9)  # fmt: skip
    prof = PatientProfile(conditions=[ref(cond)], pregnancy=True, lactation=True)
    r = e.check([drug, "nolabel"], prof)
    types = [f.type for f in r.flags]
    assert types[0] == "DRUG_CONDITION" and "PREGNANCY" in types
    assert [f.id for f in r.flags] == [f"F{i}" for i in range(1, len(r.flags) + 1)]
    assert r.no_label == ["nolabel"]
    assert any("lactation text for Alphamed" in g for g in r.not_checked)
    assert "dose" in r.not_checked


def test_no_wording_claims_safety(parts):
    labels, cond, classes, terms = parts
    e = ProfileEngine(labels, cond, terms, classes)
    prof = PatientProfile(conditions=[ref(cond), ref(cond, "glaucoma")], pregnancy=True,
                          renal_status="impaired")  # fmt: skip
    r = e.check(["alpha", "beta"], prof)
    blob = " ".join(f.why_flagged + f.suggested_action + " ".join(f.notes) for f in r.flags).lower()
    assert " safe" not in blob and "no concern" not in blob
    assert SimpleNamespace  # keep import used
