import numpy as np
import pandas as pd
import pytest

from medassist.eval.metrics import hit_at_k, percentile, reciprocal_rank
from medassist.eval.seed import find_gold, usable_terms
from medassist.index import bm25, faiss_store
from medassist.index.build import write_bm25
from medassist.index.select import pick_labels, scope_sets
from medassist.retrieval import hybrid
from medassist.retrieval.hybrid import Retriever, rrf


def test_rrf_scores_and_order():
    order, fused = rrf([[1, 2, 3], [3, 1, 4]], constant=60)
    assert order[:2] == [1, 3]
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert 4 in order


def test_rrf_single_list_keeps_order():
    assert rrf([[5, 6, 7]])[0] == [5, 6, 7]


def test_metrics():
    assert hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0
    assert percentile([1, 2, 3, 4, 5], 0.95) == 5


def test_bm25_finds_stemmed_terms():
    idx = bm25.build(["peptic ulcers are listed", "take with water", "kidney disease warning"])
    s = bm25.scores(idx, "ulcer")
    assert s.argmax() == 0 and s[1] == 0
    assert bm25.scores(idx, "zzzz").sum() == 0


def test_faiss_filtered_search():
    vecs = np.eye(4, dtype=np.float32)
    index = faiss_store.build(vecs)
    q = np.array([0, 1, 0, 0], dtype=np.float32)
    assert faiss_store.search(index, q, 2)[0][0] == 1
    assert faiss_store.search(index, q, 2, allowed={0, 2})[0][1] == 0.0
    assert faiss_store.search(index, q, 2, allowed=set()) == []


def chunks_frame():
    rows = [
        ("a:w:0", "a", "ibuprofen", "WARNINGS_PRECAUTIONS", "", "Avoid with a peptic ulcer."),
        ("a:p:0", "a", "ibuprofen", "PREGNANCY", "LACTATION", "Avoid in late pregnancy."),
        ("b:w:0", "b", "warfarin", "WARNINGS_PRECAUTIONS", "", "Bleeding risk, peptic ulcer."),
        ("b:c:0", "b", "warfarin", "CONTRAINDICATIONS", "", "Hemorrhagic tendencies."),
    ]  # fmt: skip
    df = pd.DataFrame(rows, columns=["chunk_id", "set_id", "set_key", "section", "also", "text"])
    df["heading"], df["url"], df["effective_time"], df["source"] = "", "u", "2025", "openfda"
    df["vec_id"] = range(len(df))
    return df


@pytest.fixture
def retriever(tmp_path):
    df = chunks_frame()
    df.to_parquet(tmp_path / "chunks.parquet")
    write_bm25(tmp_path, df)
    return Retriever(tmp_path)


def test_filter_by_ingredient_and_section(retriever):
    hits = retriever.retrieve("warfarin", ["WARNINGS_PRECAUTIONS"], "peptic ulcer", mode="bm25")
    assert [h.chunk_id for h in hits] == ["b:w:0"]


def test_corpus_wide_search_returns_both_drugs(retriever):
    hits = retriever.retrieve(None, None, "peptic ulcer", mode="bm25")
    assert {h.set_key for h in hits} == {"ibuprofen", "warfarin"}


def test_also_type_matches_filter(retriever):
    hits = retriever.retrieve(["ibuprofen"], ["LACTATION"], "pregnancy", mode="bm25")
    assert [h.chunk_id for h in hits] == ["a:p:0"]


def test_unknown_drug_and_empty_query_give_nothing(retriever):
    assert retriever.retrieve("nosuchdrug", None, "ulcer", mode="bm25") == []
    assert retriever.retrieve("warfarin", None, "  ", mode="bm25") == []


def test_dense_without_index_fails_loudly(retriever):
    with pytest.raises(RuntimeError):
        retriever.retrieve("warfarin", None, "ulcer", mode="dense")


def test_select_scope_and_pick():
    sets = pd.DataFrame({"set_key": ["warfarin", "a + b + c + d + e", "zzz"],
                         "n_ingredients": [1, 5, 1]})  # fmt: skip
    got = scope_sets(sets, ["Warfarin Sodium", "a"], max_ingredients=4)
    assert got.set_key.tolist() == ["warfarin"]
    li = pd.DataFrame({
        "set_id": ["1", "2", "3"], "set_key": ["warfarin"] * 3,
        "effective_time": ["20200101", "20250101", "20260101"],
        "source": ["openfda", "openfda", "text_match"],
    })  # fmt: skip
    assert pick_labels(li, {"1", "2"}, got).set_id.tolist() == ["2"]
    assert pick_labels(li, {"1", "2", "3"}, got).set_id.tolist() == ["2"]


def test_seed_helpers():
    assert usable_terms(
        ["Renal Insufficiency, Chronic", "Kidney Failure", "CKD", "kidney failure"]
    ) == ["Kidney Failure"]
    df = chunks_frame()
    found = find_gold(df, ["peptic ulcer"])
    assert set(found) == {"ibuprofen", "warfarin"}
    assert list(found["warfarin"]) == ["b:w:0"]


class FakeEncoder:
    """Maps a query to the unit vector of the chunk it should find."""

    def encode(self, texts):
        return np.eye(4, dtype=np.float32)[[2 if "bleeding" in t else 0 for t in texts]]


def test_dense_and_hybrid_with_vectors(tmp_path, monkeypatch):
    import faiss

    df = chunks_frame()
    df.to_parquet(tmp_path / "chunks.parquet")
    write_bm25(tmp_path, df)
    faiss.write_index(
        faiss_store.build(np.eye(4, dtype=np.float32)), str(tmp_path / "medcpt.faiss")
    )
    monkeypatch.setitem(hybrid.QUERY_ENCODERS, "medcpt", FakeEncoder)
    r = Retriever(tmp_path)
    dense = r.retrieve("warfarin", None, "bleeding", mode="dense")
    assert dense[0].chunk_id == "b:w:0"
    fused = r.retrieve(None, None, "bleeding peptic ulcer", mode="hybrid")
    assert fused[0].chunk_id == "b:w:0"
    assert len({h.chunk_id for h in fused}) == len(fused)
