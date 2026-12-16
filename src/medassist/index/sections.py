"""Map openFDA label fields to section types and split section text at numbered headings."""

import re

BOXED = "BOXED_WARNING"
CONTRA = "CONTRAINDICATIONS"
WARN = "WARNINGS_PRECAUTIONS"
DDI = "DRUG_INTERACTIONS"
PREG = "PREGNANCY"
LACT = "LACTATION"
PED = "PEDIATRIC"
GER = "GERIATRIC"
RENAL = "RENAL"
HEPATIC = "HEPATIC"
ADVERSE = "ADVERSE_REACTIONS"
INDIC = "INDICATIONS"
DOSAGE = "DOSAGE"
OTHER = "OTHER"

SECTION_TYPES = [BOXED, CONTRA, WARN, DDI, PREG, LACT, PED, GER, RENAL, HEPATIC, ADVERSE, INDIC,
                 DOSAGE, OTHER]  # fmt: skip

# field name -> section type. Fields not listed here are not indexed.
FIELD_TYPES = {
    "boxed_warning": BOXED,
    "contraindications": CONTRA,
    "warnings": WARN, "warnings_and_cautions": WARN, "precautions": WARN,
    "general_precautions": WARN, "do_not_use": WARN, "ask_doctor": WARN,
    "ask_doctor_or_pharmacist": WARN, "stop_use": WARN, "when_using": WARN,
    "other_safety_information": WARN,
    "drug_interactions": DDI,
    "pregnancy": PREG, "teratogenic_effects": PREG, "labor_and_delivery": PREG,
    "pregnancy_or_breast_feeding": PREG,
    "nursing_mothers": LACT,
    "pediatric_use": PED,
    "geriatric_use": GER,
    "use_in_specific_populations": OTHER,  # split by heading, see HEADING_RULES
    "adverse_reactions": ADVERSE,
    "indications_and_usage": INDIC,
    "dosage_and_administration": DOSAGE, "dosage_forms_and_strengths": DOSAGE,
    "information_for_patients": OTHER, "overdosage": OTHER, "spl_unclassified_section": OTHER,
    "drug_abuse_and_dependence": OTHER, "laboratory_tests": OTHER,
    "drug_and_or_laboratory_test_interactions": OTHER,
}  # fmt: skip

# a field can count for a second type: the OTC line covers both pregnancy and breast-feeding
ALSO = {"pregnancy_or_breast_feeding": LACT}

# fields where the heading decides the type
SPLIT_BY_HEADING = {"use_in_specific_populations"}
HEADING_RULES = [
    (re.compile(r"pregnan|females and males|reproductive", re.I), PREG),
    (re.compile(r"lactation|nursing|breast", re.I), LACT),
    (re.compile(r"pediatric|paediatric", re.I), PED),
    (re.compile(r"geriatric", re.I), GER),
    (re.compile(r"renal", re.I), RENAL),
    (re.compile(r"hepatic", re.I), HEPATIC),
]

# "8.6 Renal Impairment" or "5.2 Vitamin B 12 Deficiency": a section number followed by a capital,
# at the start of the text or after the end of a sentence or bracket
NUMBERED = re.compile(
    r"(?:(?<=^)|(?<=[.)\]:;]\s)|(?<=\s\s))(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s+(?=[A-Z])"
)
HEADING_WORDS = 7


def field_type(field):
    return FIELD_TYPES.get(field)


def heading_type(heading):
    """Type from the first words after the section number."""
    words = " ".join(heading.split()[1:4])
    for rx, kind in HEADING_RULES:
        if rx.search(words):
            return kind
    return OTHER


def split_subsections(text):
    """Return (heading, start, end) spans covering the text; heading is '' before the first one."""
    marks = [m.start() for m in NUMBERED.finditer(text)]
    if not marks or marks[0] > 0:
        marks = [0] + marks
    spans = []
    for i, start in enumerate(marks):
        end = marks[i + 1] if i + 1 < len(marks) else len(text)
        head = ""
        if NUMBERED.match(text, start):
            head = " ".join(text[start:end].split()[:HEADING_WORDS])
        spans.append((head, start, end))
    return spans
