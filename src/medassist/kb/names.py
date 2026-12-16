import re
import unicodedata

SALTS = {
    "hydrochloride", "dihydrochloride", "hcl", "hydrobromide", "hbr", "sodium", "disodium",
    "potassium", "dipotassium", "calcium", "magnesium", "sulfate", "sulphate", "bisulfate",
    "phosphate", "monophosphate", "diphosphate", "acetate", "diacetate", "maleate", "tartrate",
    "bitartrate", "succinate", "citrate", "mesylate", "besylate", "fumarate", "hemifumarate",
    "nitrate", "lactate", "gluconate", "tosylate", "bromide", "chloride", "iodide", "oxalate",
    "napsylate", "valerate", "propionate", "dipropionate", "furoate", "benzoate", "carbonate",
    "bicarbonate", "hyclate", "medoxomil", "axetil", "proxetil", "pivoxil", "pamoate",
    "decanoate", "enanthate", "cypionate", "stearate", "palmitate", "tromethamine",
    "hydrate", "monohydrate", "dihydrate", "trihydrate", "tetrahydrate", "hemihydrate",
    "hexahydrate", "sesquihydrate", "anhydrous", "dibasic", "monobasic",
}  # fmt: skip
# "zinc sulfate" or "sodium chloride" are the compound itself; do not cut them down to the metal
METALS = {"zinc", "iron", "ferrous", "ferric", "magnesium", "aluminum", "aluminium", "calcium",
          "potassium", "sodium", "copper", "manganese"}  # fmt: skip
FORMS = {
    "tablet", "tablets", "capsule", "capsules", "oral", "injection", "injectable", "solution",
    "cream", "gel", "ointment", "patch", "suspension", "syrup", "topical", "ophthalmic",
    "er", "xr", "sr", "dr", "cr", "ec", "odt", "usp", "orally", "disintegrating",
    "extended", "release", "delayed", "chewable",
}  # fmt: skip

STRENGTH = re.compile(r"\s+\d[\d.,/]*\s*(mg|mcg|g|ml|%|iu|unit\w*|meq)(?![a-z]).*$")
SPLIT = re.compile(r"\s*(?:;|,|/|\+|&|\band\b)\s*")


def fold(text):
    """Lower-case, strip accents and punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9%./ ]+", " ", text).replace(".", " ")
    return re.sub(r"\s+", " ", text).strip(" /")


def strip_suffixes(name):
    """Drop dosage-form words, then salt and hydrate words from the end of a name."""
    words = name.split()
    # FDA adds a four-letter suffix to biologic names: "risankizumab-rzaa" is risankizumab
    if len(words) == 2 and words[0].endswith(("mab", "cept")) and len(words[1]) == 4:
        words.pop()
    while len(words) > 1 and words[-1] in FORMS:
        words.pop()
    while len(words) > 1 and words[-1] in SALTS:
        if words[-2] in METALS and len(words) == 2:
            break
        words.pop()
    return " ".join(words)


def normalize(name):
    return strip_suffixes(STRENGTH.sub("", fold(name)))


def split_combo(text):
    """Split 'a and b', 'a/b', 'a, b' into folded parts."""
    return [p for p in (fold(x) for x in SPLIT.split(str(text).lower())) if p]


def ingredient_set(parts):
    """Normalised, de-duplicated, sorted tuple: the key for a combination product."""
    return tuple(sorted({normalize(p) for p in parts if normalize(p)}))


def set_key(ingredients):
    return " + ".join(ingredients)
