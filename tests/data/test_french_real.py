import json
from pathlib import Path

import pytest

from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex

pytestmark = pytest.mark.skipif(
    not (KB_DIR / "bdpm_brands.parquet").exists(), reason="French brand bridge not built"
)
GOLD = Path(__file__).resolve().parents[2] / "eval" / "gold_french.jsonl"
CASES = [json.loads(x) for x in GOLD.read_text("utf-8").splitlines() if x]


@pytest.fixture(scope="module")
def index():
    return NameIndex.load(french=True)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_french_brand(index, case):
    m = index.resolve(case["brand"])
    got = m.set_key if m.status == "resolved" else None
    assert got == case["expect"]
    if case["expect"]:
        assert m.source == "french"


def test_english_names_keep_their_english_reading(index):
    plain = NameIndex.load(french=False)
    for name in ["Advil", "Tylenol", "Coumadin", "Zestril", "warfarin"]:
        a, b = plain.resolve(name), index.resolve(name)
        assert (a.status, a.ingredients) == (b.status, b.ingredients)
        assert b.source is None
