# Results

All numbers come from runs on one machine: 4 physical cores, 7.8 GB RAM, NVIDIA MX230 (2 GB), Windows 11, Python 3.14. Label snapshot openfda_label 2026-12-14 (265,657 labels), DDInter downloaded 2026-12-14, MeSH 2027 (file dated 2026-12-01), RxNorm API queried 2026-12-15.

## Phase 2: ingredient knowledge base

Knowledge base size: 8,828 ingredient sets (8,005 from labels with an openfda block, 823 found only through label text), 62,711 name aliases, 5,206 MeSH disease descriptors, RxCUIs for 1,143 ingredients.

### Scope coverage

The scope is the 1,984 names in `configs/scope_ingredients.csv` (400 top-ranked plus 1,584 interaction partners). Each name was passed through the matcher.

| Measure | Count | Share |
|---|---|---|
| Scope names | 1,984 | |
| Names resolved to an ingredient | 1,744 | 87.9% of names |
| Distinct ingredient sets after resolving | 1,504 | |
| Sets with at least one label that has an openfda block | 1,235 | 82.1% of sets |
| Sets with at least one label, including labels matched by text | 1,383 | 92.0% of sets |
| Sets with at least one FDA pharmacologic class | 667 | 44.4% of sets |

Resolved names by match type: exact 1,539, alias 176, normalized 21, fuzzy 8. Names not resolved: unknown 140, fuzzy suggestions only 91, ambiguous 9 (total 240).

Labels matched by text are a low-confidence source (see the field map: 67.4% of labels have no openfda block). They are marked `text_match` in `label_ingredients`.

### Matcher latency

600 scope names drawn at random, one lookup each, index already loaded: median 0.01 ms, 95th percentile 7.4 ms, maximum 25.0 ms. The slow cases are the fuzzy path. Loading the index takes about 3 seconds.

### RxNorm cross-check of the 25 hand-written international aliases

RxNorm returns the same concept identifier for the alias and for the target ingredient in 25 of 25 cases (19 in the build, 6 checked by hand afterwards).

### Tests

Name-matching tests: 123 matcher cases and 49 normaliser cases on a small fixture index, plus 16 cases against the real knowledge base (skipped when the data is absent). Full suite: 243 passed.
