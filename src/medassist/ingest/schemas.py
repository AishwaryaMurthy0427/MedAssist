import pandera.pandas as pa

LEVELS = ["Major", "Moderate", "Minor", "Unknown"]

labels_schema = pa.DataFrameSchema(
    {
        "set_id": pa.Column(str, nullable=False, unique=True),
        "id": pa.Column(str, nullable=False),
        "effective_time": pa.Column(str, pa.Check.str_matches(r"^\d+$"), nullable=False),
        "has_openfda": pa.Column(bool),
        "generic_name": pa.Column(str),
    },
    coerce=True,
)

sections_schema = pa.DataFrameSchema(
    {
        "set_id": pa.Column(str, nullable=False),
        "section": pa.Column(str, nullable=False),
        "n_chars": pa.Column(int, pa.Check.gt(0), nullable=False),
    },
    unique=["set_id", "section"],
    coerce=True,
)

ddi_schema = pa.DataFrameSchema(
    {
        "id_a": pa.Column(str, nullable=False),
        "drug_a": pa.Column(str, nullable=False),
        "id_b": pa.Column(str, nullable=False),
        "drug_b": pa.Column(str, nullable=False),
        "level": pa.Column(str, pa.Check.isin(LEVELS), nullable=False),
    },
    unique=["id_a", "id_b"],
    coerce=True,
)


def check_text_rate(sections, section, minimum, labels_total):
    """Fail if too few labels carry a non-empty section; catches a source dropping a field."""
    have = sections.loc[sections["section"] == section, "set_id"].nunique()
    rate = have / labels_total
    if rate < minimum:
        raise ValueError(
            f"{section}: {rate:.1%} of labels have text, expected at least {minimum:.0%}"
        )
    return rate


def check_date_rate(labels, minimum=0.999):
    """effective_time should be YYYYMMDD; a few source records are not. Return those set_ids."""
    odd = labels.loc[labels["effective_time"].str.len() != 8, "set_id"].tolist()
    rate = 1 - len(odd) / len(labels)
    if rate < minimum:
        raise ValueError(f"only {rate:.2%} of effective_time values are 8 digits")
    return odd


def check_row_count(new, previous, tolerance=0.2):
    """Fail if the row count moved more than tolerance against the previous snapshot."""
    if previous and abs(new - previous) / previous > tolerance:
        raise ValueError(
            f"row count {new} differs from previous {previous} by more than {tolerance:.0%}"
        )


def validate(labels, sections, ddi, previous_counts=None):
    labels_schema.validate(labels, lazy=True)
    sections_schema.validate(sections, lazy=True)
    ddi_schema.validate(ddi, lazy=True)
    missing = set(sections["set_id"]) - set(labels["set_id"])
    if missing:
        raise ValueError(f"{len(missing)} sections point to unknown labels")
    if previous_counts:
        for name, frame in (("labels", labels), ("ddi_pairs", ddi)):
            check_row_count(len(frame), previous_counts.get(name))
