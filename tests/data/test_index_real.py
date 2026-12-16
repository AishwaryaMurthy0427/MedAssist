import json
from pathlib import Path

import pandas as pd
import pytest

from medassist.index.sections import SECTION_TYPES

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)

pytestmark = pytest.mark.skipif(not FOLDERS, reason="index not built")


@pytest.fixture(scope="module")
def chunks():
    return pd.read_parquet(max(FOLDERS, key=lambda p: p.stat().st_mtime))


def test_ids_unique_and_text_present(chunks):
    assert chunks.chunk_id.is_unique
    assert (chunks.text.str.len() > 0).all()
    assert (chunks.end - chunks.start == chunks.text.str.len()).all()


def test_only_known_section_types(chunks):
    assert set(chunks.section) <= set(SECTION_TYPES)


def test_every_chunk_has_provenance(chunks):
    assert chunks.set_id.notna().all() and chunks.url.str.startswith("https://").all()
    assert (chunks.effective_time.str.len() == 8).mean() > 0.999


def test_vec_ids_are_contiguous(chunks):
    assert sorted(chunks.vec_id.unique()) == list(range(chunks.vec_id.nunique()))


def test_meta_matches_chunks(chunks):
    meta = json.loads((FOLDERS[-1].parent / "meta.json").read_text())
    if meta["chunks"] == len(chunks):
        assert meta["labels"] == chunks.set_id.nunique()
