"""Adapter for the French public medicine database (BDPM): French brand -> active substance.

Reads two files and maps each French product's active substances to ingredients of the English
label corpus. A product is mapped only when every one of its active substances is found; a name
that cannot be matched is counted and left out, never guessed. The data is not altered: the
brand text is only folded (case and accents) to be matched, as the licence requires.

The source is announced to change in January 2027, so the reader checks the file layout first and
stops with a clear message if it differs.
"""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from medassist.kb.names import fold, set_key

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "configs" / "fr_substances_seed.csv"
ENCODING = "cp1252"
PRODUCT_COLUMNS = [
    "cis", "name", "form", "route", "status", "procedure", "market", "authorised",
    "bdm_status", "eu_number", "holder", "reinforced",
]  # fmt: skip
COMPO_COLUMNS = ["cis", "element", "code", "substance", "dosage", "reference", "nature", "link"]
MIN_BRAND_LEN = 4
KIND = "fr_brand"


class LayoutError(ValueError):
    """The downloaded files do not have the layout this adapter was written for."""


def _read(path, columns):
    frame = pd.read_csv(
        path, sep="\t", header=None, encoding=ENCODING, dtype=str, keep_default_na=False,
        quoting=3, on_bad_lines="skip",
    )  # fmt: skip
    if frame.shape[1] != len(columns):
        raise LayoutError(f"{Path(path).name}: {frame.shape[1]} columns, expected {len(columns)}")
    frame.columns = columns
    return frame


def read_products(path):
    frame = _read(path, PRODUCT_COLUMNS)
    check_products(frame)
    return frame


def read_composition(path):
    frame = _read(path, COMPO_COLUMNS)
    check_composition(frame)
    return frame


def check_products(frame):
    if frame.empty:
        raise LayoutError("product file is empty")
    if not frame.cis.str.fullmatch(r"\d{8}").all():
        raise LayoutError("product file: a product code is not 8 digits")
    if not frame.authorised.str.fullmatch(r"\d\d/\d\d/\d{4}|").all():
        raise LayoutError("product file: the authorisation date is not dd/mm/yyyy")
    if not frame.status.str.startswith("Autorisation").all():
        raise LayoutError("product file: the status column does not start with 'Autorisation'")


def check_composition(frame):
    if frame.empty:
        raise LayoutError("composition file is empty")
    if not frame.cis.str.fullmatch(r"\d{8}").all():
        raise LayoutError("composition file: a product code is not 8 digits")
    if not set(frame.nature) <= {"SA", "FT"}:
        raise LayoutError(f"composition file: unexpected role codes {sorted(set(frame.nature))}")
    if not frame.link.str.fullmatch(r"\d+").all():
        raise LayoutError("composition file: the link number is not a number")


def brand_name(denomination):
    """Brand part of a product name: 'DOLIPRANE 1000 mg, comprime' -> 'doliprane'."""
    head = fold(str(denomination).split(",")[0])
    kept = []
    for word in head.split():
        if word[0].isdigit() and kept:
            break
        kept.append(word)
    return " ".join(kept)


def substances(compo):
    """{cis: [substance, ...]}: the active moiety (FT row) where there is one, else the SA row."""
    out = {}
    for cis, group in compo.groupby("cis", sort=False):
        by_link = {}
        for r in group.itertuples():
            if r.link not in by_link or r.nature == "FT":
                by_link[r.link] = r.substance
        out[cis] = sorted(set(by_link.values()))
    return out


# French salt and form words: "chlorhydrate de tramadol" is tramadol; "losartan potassique" is
# losartan. Language handling only; the ingredient must still exist in the knowledge base.
FR_SALTS = {
    "chlorhydrate", "dichlorhydrate", "bromhydrate", "fumarate", "hemifumarate", "maleate",
    "acetate", "propionate", "dipropionate", "nitrate", "sulfate", "hydrogenosulfate", "tartrate",
    "bitartrate", "succinate", "citrate", "phosphate", "mesilate", "besilate", "valerate",
    "benzoate", "lactate", "gluconate", "oxalate", "carbonate", "bicarbonate", "chlorure",
    "bromure", "iodure", "hydroxyde", "oxyde", "palmitate", "stearate", "tosilate", "pamoate",
    "furoate", "decanoate", "caproate", "butyrate", "dihydrochlorure",
}  # fmt: skip
FR_TRAILING = {
    "sodique", "potassique", "calcique", "magnesique", "anhydre", "base", "monohydrate",
    "dihydrate", "trihydrate", "hemihydrate", "hydrate", "element", "disodique", "dipotassique",
}  # fmt: skip
ELISION = re.compile(r"^(?:de |d )")
# A result that is only a metal or a chemical radical is not an active ingredient on its own:
# "chlorure de sodium" must not become "sodium", nor "benzoate de benzyle" "benzyl".
ELEMENTS = {
    "sodium", "potassium", "calcium", "magnesium", "zinc", "cobalt", "gallium", "rubidium",
    "nickel", "manganese", "bismuth", "fer", "iron", "cuivre", "copper", "lithium", "aluminium",
    "strontium", "baryum", "titane", "iode", "chlore", "soufre", "argent", "or",
}  # fmt: skip
PAREN = re.compile(r"\(([^)]*)\)")


def cleaned(name):
    """Folded name without a leading French salt word or trailing salt/form words."""
    words = fold(name).split()
    while len(words) > 1 and words[-1] in FR_TRAILING:
        words.pop()
    if len(words) > 2 and words[0] in FR_SALTS:
        rest = ELISION.sub("", " ".join(words[1:]))
        words = rest.split()
    return " ".join(words)


def variants(name):
    """Folded French name and the English-like spellings it may correspond to, in order."""
    out = []
    for f in (fold(name), cleaned(name)):
        out.append(f)
        if f.startswith("acide ") and len(f) > 6:
            rest = f[6:]
            out.append((rest[:-4] if rest.endswith("ique") else rest) + "ic acid")
        if f.endswith("e"):
            out.append(f[:-1])
        if f.endswith("ine"):
            out.append(f[:-3] + "in")
        if f.endswith("ene"):
            out.append(f[:-3] + "en")
        if f.endswith("ique"):
            out.append(f[:-4] + "ic")
    return list(dict.fromkeys(out))


def source_updated(folder=None):
    """Update date of the French database snapshot the bridge was built from, or None."""
    import json

    from medassist.kb.ingredients import KB_DIR

    path = Path(folder or KB_DIR) / "bdpm_report.json"
    return json.loads(path.read_text())["source_updated"] if path.exists() else None


def load_seed(path=SEED):
    """Hand-written French substance -> English ingredient pairs (for names the rules miss)."""
    if not Path(path).exists():
        return {}
    frame = pd.read_csv(path)
    return {fold(a): b for a, b in zip(frame.french, frame.ingredient, strict=True)}


SUBSTANCE_KINDS = {"name", "generic", "seed"}  # not brand stems or brands: those are product names


def _substance_sets(index, text):
    found = index.strict_entries(text)
    return {k: v for k, v in found.items() if v[1] in SUBSTANCE_KINDS}


def _is_bare(text):
    word = text.split()
    return len(word) == 1 and (word[0] in ELEMENTS or word[0].endswith(("yle", "yl")))


def _head(name):
    """The name to match, or None when a parenthesis changes what the substance is.

    The files write "IBUPROFENE (LYSINATE D')" for a salt of the substance and "ASCORBIQUE
    (ACIDE)" for the acid; any other parenthesis ("TITANE (DIOXYDE DE)") is not read.
    """
    inner = PAREN.findall(str(name))
    if not inner:
        return name
    head = PAREN.sub(" ", str(name))
    words = [fold(x).split() for x in inner]
    if all(w == ["acide"] for w in words):
        return "acide " + head
    if all(w and (w[0] in FR_SALTS or w[0] in FR_TRAILING or w[0].endswith("ate")) for w in words):
        return head
    return None


def map_substance(name, index, seed=None):
    """(ingredient set key, how) or (None, why). index is a NameIndex."""
    seed = seed or {}
    name = _head(name)
    if name is None:
        return None, "parenthesis"
    f = fold(name)
    if f in seed:
        target = _substance_sets(index, seed[f])
        return (next(iter(target)), "seed") if len(target) == 1 else (None, "seed target unknown")
    for v in variants(name):
        if v != f and _is_bare(v):
            continue
        found = _substance_sets(index, v)
        if len(found) == 1:
            return next(iter(found)), "exact" if v == f else "rule"
        if len(found) > 1:
            return None, "ambiguous"
    return None, "unmatched"


def build_bridge(products, compo, index, seed=None):
    """Return (aliases frame, report dict, unmatched substances Counter-like frame)."""
    active = products[products.status == "Autorisation active"]
    subs = substances(compo)
    cache = {}
    unmatched = defaultdict(int)
    by_brand = defaultdict(lambda: defaultdict(int))
    skipped = defaultdict(int)
    for r in active.itertuples():
        names = subs.get(r.cis)
        if not names:
            skipped["no composition"] += 1
            continue
        brand = brand_name(r.name)
        if len(brand) < MIN_BRAND_LEN:
            skipped["brand name too short"] += 1
            continue
        keys = []
        for n in names:
            if n not in cache:
                cache[n] = map_substance(n, index, seed)
            key, _ = cache[n]
            if key is None:
                unmatched[n] += 1
                break
            keys.append(key)
        else:
            by_brand[brand][set_key(sorted({p for k in keys for p in k.split(" + ")}))] += 1
            continue
        skipped["a substance not matched"] += 1
    rows, conflicts = [], 0
    for brand, sets in sorted(by_brand.items()):
        if index.strict_entries(brand):
            conflicts += 1  # the English side already knows this name; it keeps priority
            continue
        for key, n in sets.items():
            rows.append((brand, brand, key, KIND, n))
    aliases = pd.DataFrame(rows, columns=["alias", "alias_norm", "set_key", "kind", "n_labels"])
    how_counts = defaultdict(int)
    for _, how in cache.values():
        how_counts[how] += 1
    report = {
        "products_total": len(products),
        "products_active": len(active),
        "products_mapped": int(sum(sum(s.values()) for s in by_brand.values())),
        "skipped": dict(skipped),
        "substances_distinct": len(cache),
        "substances_by_method": dict(how_counts),
        "brands_mapped": len(by_brand),
        "brands_already_known_in_english": conflicts,
        "brands_written": int(aliases.alias.nunique()),
        "brands_with_more_than_one_ingredient_set": int(
            sum(1 for s in by_brand.values() if len(s) > 1)
        ),
    }
    top = sorted(unmatched.items(), key=lambda kv: -kv[1])
    return aliases, report, top
