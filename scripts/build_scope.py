"""Rank ingredients by FAERS report count and write configs/scope_ingredients.csv."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.ingest.load import read_ddinter  # noqa: E402
from medassist.ingest.scope import build_scope, event_counts, rank_ingredients, to_frame  # noqa: E402
from medassist.settings import load_settings  # noqa: E402

ddi = read_ddinter(sys.argv[1])
counts = event_counts()
totals = rank_ingredients(counts)
top_n = load_settings().scope.scope_top_n
top, extra = build_scope(totals, ddi, top_n)
frame = to_frame(top, extra, totals)
out = Path(__file__).resolve().parents[1] / "configs" / "scope_ingredients.csv"
frame.to_csv(out, index=False)
print("name strings from API:", len(counts), "| single ingredients:", len(totals))
print("top_n:", len(top), "| ddinter partners added:", len(extra), "| total:", len(frame))
print("top 10:", top[:10])
