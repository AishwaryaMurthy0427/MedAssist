"""Pick one label per in-scope ingredient set and pull its indexable sections."""

import duckdb
import pandas as pd

from medassist.index.sections import FIELD_TYPES
from medassist.kb.names import normalize

SAFETY_FIELDS = (
    "boxed_warning", "contraindications", "warnings", "warnings_and_cautions", "precautions",
    "do_not_use", "ask_doctor", "stop_use", "when_using",
)  # fmt: skip


def scope_sets(sets, scope_names, max_ingredients):
    """Ingredient sets with at most max_ingredients parts, one of which is a scope name."""
    names = {normalize(n) for n in scope_names}
    keep = sets.set_key.map(lambda k: any(p in names for p in k.split(" + ")))
    return sets[keep & (sets.n_ingredients <= max_ingredients)]


def pick_labels(label_ingredients, has_safety, sets):
    """Per set: labels with safety text first, then openfda over text_match, then newest."""
    li = label_ingredients[label_ingredients.set_key.isin(sets.set_key)].copy()
    li["safety"] = li.set_id.isin(has_safety)
    li["from_openfda"] = li.source == "openfda"
    li = li.sort_values(
        ["set_key", "safety", "from_openfda", "effective_time", "set_id"], ascending=False
    )
    return li.drop_duplicates("set_key")


def pull_sections(con, picked):
    """Text of the indexable fields for the picked labels."""
    ids = picked[["set_id", "set_key", "source", "effective_time"]]
    con.register("picked", ids)
    fields = ", ".join(f"'{f}'" for f in FIELD_TYPES)
    q = f"""select p.set_id, p.set_key, p.source, p.effective_time, s.section as field, s.text
            from label_sections s join picked p using (set_id)
            where s.section in ({fields}) and length(s.text) > 0"""
    return con.execute(q).df()


def has_safety_text(con, set_ids):
    con.register("cand", pd.DataFrame({"set_id": list(set_ids)}))
    fields = ", ".join(f"'{f}'" for f in SAFETY_FIELDS)
    q = f"""select distinct s.set_id from label_sections s join cand using (set_id)
            where s.section in ({fields})"""
    return set(con.execute(q).df().set_id)


def select(db_path, kb_dir, scope_file, max_ingredients):
    sets = pd.read_parquet(f"{kb_dir}/ingredient_sets.parquet")
    li = pd.read_parquet(f"{kb_dir}/label_ingredients.parquet")
    scope = pd.read_csv(scope_file)
    chosen = scope_sets(sets, scope.ingredient, max_ingredients)
    cand = li[li.set_key.isin(chosen.set_key)]
    con = duckdb.connect(str(db_path), read_only=True)
    safety = has_safety_text(con, cand.set_id)
    picked = pick_labels(li, safety, chosen)
    return picked, pull_sections(con, picked)
