from medassist.index.sections import (
    CONTRA,
    FIELD_TYPES,
    HEPATIC,
    LACT,
    PREG,
    RENAL,
    heading_type,
    split_subsections,
)

TEXT = (
    "8 USE IN SPECIFIC POPULATIONS - Geriatric Use: Assess. (8.5) 8.1 Pregnancy Risk Summary "
    "Limited data. The dose was 2.5 mg. 8.2 Lactation Risk Summary Some. "
    "8.6 Renal Impairment Metformin is. 8.7 Hepatic Impairment Avoid."
)


def test_split_at_numbered_headings_only():
    spans = split_subsections(TEXT)
    heads = [h.split()[0] for h, _, _ in spans if h]
    assert heads == ["8.1", "8.2", "8.6", "8.7"]
    assert spans[0][0] == ""


def test_spans_cover_the_text_without_gaps():
    spans = split_subsections(TEXT)
    assert spans[0][1] == 0 and spans[-1][2] == len(TEXT)
    assert all(a[2] == b[1] for a, b in zip(spans, spans[1:], strict=False))


def test_decimal_dose_is_not_a_heading():
    assert len(split_subsections("Give 2.5 mg twice. 3.5 Tablets are small.")) == 2


def test_no_headings_gives_one_span():
    assert split_subsections("plain text") == [("", 0, 10)]


def test_heading_types():
    assert heading_type("8.1 Pregnancy Risk Summary") == PREG
    assert heading_type("8.2 Lactation Risk") == LACT
    assert heading_type("8.6 Renal Impairment Metformin") == RENAL
    assert heading_type("8.7 Hepatic Impairment Avoid") == HEPATIC
    assert heading_type("8.9 Something else entirely") == "OTHER"


def test_heading_type_ignores_body_words():
    assert heading_type("8.9 Other uses Women who are pregnant may") == "OTHER"


def test_known_fields():
    assert FIELD_TYPES["contraindications"] == CONTRA
    assert "package_label_principal_display_panel" not in FIELD_TYPES
