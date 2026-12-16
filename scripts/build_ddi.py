"""Write the ingredient-level DDInter table used by the interaction engine."""

from medassist.engine.ddi_build import run

if __name__ == "__main__":
    mapping, pairs, out = run()
    mapped = mapping.ingredient.notna().sum()
    print(f"DDInter names {len(mapping)}, mapped to one ingredient {mapped}")
    print(mapping[mapping.ingredient.isna()].match.value_counts().to_dict())
    print(f"raw pairs {len(pairs)}, ingredient pairs {len(out)}")
    print(out.level.value_counts().to_dict())
