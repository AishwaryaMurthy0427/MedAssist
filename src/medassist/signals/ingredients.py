"""Map the active-ingredient text of FAERS drug rows to knowledge-base ingredients."""

from medassist.nlu.schemas import UnresolvedItem

SEPARATOR = "\\"  # combination products list their ingredients as A\B
SURE = {"exact", "alias", "normalized"}  # fuzzy matches are not used for signals


def tokens(prod_ai):
    return [t.strip() for t in (prod_ai or "").upper().split(SEPARATOR) if t.strip()]


def map_tokens(names, normalizer):
    """{token: ingredient} for the tokens that resolve by an exact, alias or normalised match.

    A match to a combination set is split into its ingredients; the result then lists one
    ingredient per row of the output.
    """
    out = []
    for token in names:
        got = normalizer.drug(token.lower())
        if isinstance(got, UnresolvedItem) or got.match not in SURE:
            continue
        for part in got.set_key.split(" + "):
            out.append((token, part))
    return out
