import duckdb
import pandas as pd
import pandera.errors
import pytest

from medassist.ingest.load import DB
from medassist.ingest.schemas import (
    check_row_count,
    check_text_rate,
    ddi_schema,
    labels_schema,
    sections_schema,
)


def good_labels():
    return pd.DataFrame(
        {
            "set_id": ["a", "b"],
            "id": ["1", "2"],
            "effective_time": ["20240101", "20230505"],
            "has_openfda": [True, False],
            "generic_name": ["ibuprofen", ""],
        }
    )


def good_sections():
    return pd.DataFrame(
        {
            "set_id": ["a", "a", "b"],
            "section": ["contraindications", "warnings", "warnings"],
            "n_chars": [8, 8, 10],
        }
    )


def good_ddi():
    return pd.DataFrame(
        {
            "id_a": ["D1", "D1"],
            "drug_a": ["x", "x"],
            "id_b": ["D2", "D3"],
            "drug_b": ["y", "z"],
            "level": ["Major", "Unknown"],
        }
    )


def test_good_frames_pass():
    labels_schema.validate(good_labels())
    sections_schema.validate(good_sections())
    ddi_schema.validate(good_ddi())


def test_duplicate_set_id_fails():
    bad = good_labels()
    bad.loc[1, "set_id"] = "a"
    with pytest.raises(pandera.errors.SchemaErrors):
        labels_schema.validate(bad, lazy=True)


def test_bad_date_fails():
    bad = good_labels()
    bad.loc[0, "effective_time"] = "2024-01-01"
    with pytest.raises(pandera.errors.SchemaErrors):
        labels_schema.validate(bad, lazy=True)


def test_empty_section_text_fails():
    bad = good_sections()
    bad.loc[0, "n_chars"] = 0
    with pytest.raises(pandera.errors.SchemaErrors):
        sections_schema.validate(bad, lazy=True)


def test_unknown_severity_fails():
    bad = good_ddi()
    bad.loc[0, "level"] = "Severe"
    with pytest.raises(pandera.errors.SchemaErrors):
        ddi_schema.validate(bad, lazy=True)


def test_text_rate_drop_fails():
    sections = good_sections()
    with pytest.raises(ValueError):
        check_text_rate(sections, "boxed_warning", 0.1, 2)
    assert check_text_rate(sections, "warnings", 0.5, 2) == 1.0


def test_row_count_tolerance():
    check_row_count(95, 100)
    with pytest.raises(ValueError):
        check_row_count(50, 100)


@pytest.mark.skipif(not DB.exists(), reason="no local snapshot")
def test_real_snapshot_passes():
    con = duckdb.connect(str(DB), read_only=True)
    cols = "set_id, id, effective_time, has_openfda, generic_name"
    labels = con.execute(f"SELECT {cols} FROM labels").df()
    labels_schema.validate(labels, lazy=True)
    ddi = con.execute("SELECT * FROM ddi_pairs").df()
    ddi_schema.validate(ddi, lazy=True)
