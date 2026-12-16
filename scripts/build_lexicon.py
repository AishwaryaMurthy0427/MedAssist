"""Write data/processed/kb/word_df.parquet from the chunks of the newest index."""

import sys
from pathlib import Path

import pandas as pd

from medassist.kb import words

ROOT = Path(__file__).resolve().parents[1]


def main():
    folders = sorted(
        (ROOT / "data" / "index").glob("*/chunks.parquet"), key=lambda p: p.stat().st_mtime
    )
    if not folders:
        raise SystemExit("no index found; run make index first")
    chunks = pd.read_parquet(folders[-1], columns=["set_id", "text"])
    df = words.word_fractions(chunks)
    words.save(df, ROOT / "data" / "processed" / "kb")
    common = (df.frac >= words.COMMON_FRAC).sum()
    print(f"{folders[-1].parent.name}: {len(df):,} words from {chunks.set_id.nunique():,} labels, "
          f"{common:,} common (>= {words.COMMON_FRAC:.0%} of labels)")  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
