# Scope

The scope is the set of ingredients the first version covers. It is written to `configs/scope_ingredients.csv` by `scripts/build_scope.py`, and the settings are in `configs/scope.yaml`.

## How it was chosen

1. Ranking: the openFDA event API (`/drug/event`, count of `patient.drug.openfda.generic_name.exact`) was queried with the largest limit that works without an API key, 500. It returned 500 generic-name strings. Combination strings were split on commas and trailing strengths such as "81 mg" were dropped, which left 503 distinct names. Counts are FAERS report counts, not use or risk.
2. Top N: the first 400 of those names (`scope_top_n: 400`).
3. DDInter partners: every drug that DDInter pairs with one of the 400 was added, so no interaction is cut in half. This added 1,584 names.

Total: 1,984 names, listed with the reason (`top_n` or `ddinter_partner`).

## What to know about it

- The partner rule pulls in almost the whole DDInter drug list (DDInter names 1,939 distinct drugs in its CSV files). The top-400 cap therefore decides little; the interaction data decides most of the scope.
- The names are still raw strings. Salts and dosage forms ("methotrexate sodium", "ibuprofen tablets") are not merged yet. The ingredient knowledge base normalises them, and the scope should be rebuilt from ingredients then.
- The keyless API limit gave only 503 names to rank, so "top 400" is 400 of 503.
- FAERS counts favour drugs that are reported often (biologics, common painkillers), not the drugs people most often take.
- DDInter's download covers eight ATC letters only (A, B, D, H, L, P, R, V). A drug from another group appears only as a partner of a drug in those files.

## Label duplicates

Of the 265,657 labels, 86,553 have an openfda generic name. They fall into 14,551 distinct lower-cased generic-name strings. 9,797 of these strings have one label, 1,708 have two, and the largest are zinc oxide (1,954), alcohol (1,712), salicylic acid (997), acetaminophen (963) and ibuprofen (947). The `one_label_per_ingredient_set` rule (most recent label) therefore removes many labels for common ingredients.

The 179,104 labels without an openfda block are not covered by this count.
