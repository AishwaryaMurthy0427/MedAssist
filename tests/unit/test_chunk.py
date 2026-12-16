import pandas as pd

from medassist.index.chunk import chunk_frame, chunk_section, text_hash, windows


def test_windows_cover_text_and_overlap():
    text = ("Sentence number one is here. " * 40).strip()
    spans = list(windows(text, 0, len(text), 300, 60))
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert all(b - a <= 300 for a, b in spans)
    assert all(nxt[0] < prev[1] for prev, nxt in zip(spans, spans[1:], strict=False))
    assert all(nxt[0] > prev[0] for prev, nxt in zip(spans, spans[1:], strict=False))


def test_short_text_is_one_window():
    assert list(windows("short text", 0, 10, 300, 60)) == [(0, 10)]


def test_chunk_text_is_exact_slice():
    text = "8.1 Pregnancy Some risk text. " * 30 + "8.6 Renal Impairment Reduce exposure. " * 5
    for _, _, _, a, b in chunk_section(text, "use_in_specific_populations", 200, 40):
        assert text[a:b] == text[a:b].strip()
    kinds = {k for k, *_ in chunk_section(text, "use_in_specific_populations", 200, 40)}
    assert {"PREGNANCY", "RENAL"} <= kinds


def test_field_sets_the_type_and_also():
    out = list(chunk_section("Ask a doctor if pregnant.", "pregnancy_or_breast_feeding", 300, 40))
    assert out[0][0] == "PREGNANCY" and out[0][1] == "LACTATION"


def frame(rows):
    return pd.DataFrame(
        rows, columns=["set_id", "set_key", "source", "effective_time", "field", "text"]
    )


def test_chunk_frame_shared_count_and_vec_ids():
    shared = "Keep out of reach of children and ask a doctor first."
    sections = frame([
        ("a", "drug a", "openfda", "20250101", "warnings", shared),
        ("b", "drug b", "openfda", "20250101", "warnings", shared),
        ("b", "drug b", "openfda", "20250101", "contraindications", "Not for kidney disease."),
    ])  # fmt: skip
    df = chunk_frame(sections, 300, 40)
    assert len(df) == 3
    assert df.vec_id.nunique() == 2
    assert df[df.text == shared].shared_by_n_labels.tolist() == [2, 2]
    assert df.chunk_id.is_unique


def test_min_chars_drops_stubs():
    sections = frame([("a", "x", "openfda", "2025", "warnings", "8")])
    assert len(chunk_frame(sections, 300, 40, min_chars=10)) == 0


def test_hash_ignores_case_and_spacing():
    assert text_hash("Do  not use") == text_hash("do not use")


def test_vec_ids_do_not_depend_on_input_order():
    rows = [
        ("a", "drug a", "openfda", "2025", "warnings", "Avoid with kidney disease and similar."),
        ("b", "drug b", "openfda", "2025", "warnings", "Bleeding risk is listed here."),
        ("c", "drug c", "openfda", "2025", "contraindications", "Not for use in children at all."),
    ]
    first = chunk_frame(frame(rows), 300, 40)
    second = chunk_frame(frame(rows[::-1]), 300, 40)
    assert first[["chunk_id", "vec_id"]].equals(second[["chunk_id", "vec_id"]])
