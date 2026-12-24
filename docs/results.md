# Results

All numbers come from runs on one machine, except the Kaggle rows in the embedding table: 4 physical cores, 7.8 GB RAM, NVIDIA MX230 (2 GB), Windows 11, Python 3.14. Label snapshot openfda_label 2026-12-14 (265,657 labels), DDInter downloaded 2026-12-14, MeSH 2027 (file dated 2026-12-01), RxNorm API queried 2026-12-15.

## Ingredient knowledge base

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

<!-- index:start -->
## Retrieval index

Index 5fbd684c7c, built from openFDA labels 2026-12-14. One label per ingredient set, for the 2,861 sets that contain a scope ingredient and have at most 4 ingredients; 2,836 of them have indexable text (2,136 labels with an openfda block, 700 matched by text). 25 picked labels have no indexable text.

95,553 chunks, 83,856 distinct texts (6.9% of chunks share their text with another label). Index folder on disk: 834 MB (chunks, BM25, two FAISS files, vectors).

| section type | chunks | labels | mean characters |
|---|---|---|---|
| WARNINGS_PRECAUTIONS | 25,430 | 2,818 | 792 |
| ADVERSE_REACTIONS | 14,610 | 1,668 | 984 |
| DOSAGE | 12,374 | 2,764 | 730 |
| OTHER | 11,518 | 1,910 | 785 |
| PREGNANCY | 8,425 | 1,842 | 894 |
| DRUG_INTERACTIONS | 5,895 | 1,310 | 742 |
| INDICATIONS | 4,674 | 2,729 | 522 |
| PEDIATRIC | 3,707 | 1,469 | 660 |
| GERIATRIC | 2,712 | 1,300 | 651 |
| CONTRAINDICATIONS | 1,816 | 1,446 | 505 |
| LACTATION | 1,788 | 1,445 | 585 |
| BOXED_WARNING | 1,339 | 629 | 914 |
| RENAL | 660 | 621 | 478 |
| HEPATIC | 605 | 584 | 447 |

### Embedding speed

| model | where | chunks per second | all 83,750 texts |
|---|---|---|---|
| MedCPT article encoder | this laptop, CPU, 4 threads, 256 chunks | 3.1 | about 7.5 hours (estimate) |
| bge-small | this laptop, CPU, 4 threads, 256 chunks | 8.3 | about 2.8 hours (estimate) |
| MedCPT article encoder | Kaggle GPU notebook, fp16 | 265 | 316 s |
| bge-small | Kaggle GPU notebook, fp16 | 537 | 156 s |

int8 dynamic quantisation of the MedCPT encoder on CPU: 2.1 times faster, cosine to the fp32 vectors 0.94 on average (lowest 0.91). Not used.

The vectors from Kaggle were compared with a local fp32 re-embedding of 48 random chunks: lowest cosine 1.0000 for both models.
<!-- index:end -->

<!-- retrieval:start -->
## Retrieval ablation

Index 5fbd684c7c: 95,553 chunks (83,750 distinct texts) from 2,836 labels, 40 seed queries (needs_review: true). Hardware: 4 physical cores, 7.8 GB RAM, no GPU used. Latency is per query with the models already loaded, including the query encoder and the rerank when it is on.

### Seed queries, safety sections of the named drug unless stated

| variant | hit@1 | hit@5 | hit@10 | MRR | median s | p95 s |
|---|---|---|---|---|---|---|
| BM25 | 0.825 | 0.825 | 0.825 | 0.825 | 0.002 | 0.005 |
| MedCPT dense | 0.875 | 0.975 | 1.000 | 0.921 | 0.060 | 0.087 |
| Hybrid (BM25 + MedCPT, RRF) | 0.900 | 1.000 | 1.000 | 0.946 | 0.063 | 0.090 |
| Hybrid + rerank of the top 10 | 0.875 | 1.000 | 1.000 | 0.929 | 3.650 | 4.384 |
| Hybrid + rerank of the top 5 | 0.875 | 1.000 | 1.000 | 0.933 | 1.814 | 2.384 |
| BM25, no section filter | 0.675 | 0.825 | 0.825 | 0.750 | 0.001 | 0.003 |
| MedCPT dense, no section filter | 0.650 | 0.950 | 1.000 | 0.785 | 0.054 | 0.070 |
| Hybrid, no section filter | 0.675 | 0.975 | 1.000 | 0.802 | 0.054 | 0.070 |
| Hybrid + rerank of the top 10, no section filter | 0.725 | 1.000 | 1.000 | 0.837 | 3.796 | 5.072 |
| bge-small dense | 0.725 | 0.975 | 1.000 | 0.825 | 0.026 | 0.035 |
| Hybrid (BM25 + bge-small) | 0.875 | 1.000 | 1.000 | 0.926 | 0.027 | 0.032 |
| BM25, whole corpus | 0.400 | 0.575 | 0.650 | 0.468 | 0.018 | 0.032 |
| Hybrid, whole corpus | 0.450 | 0.650 | 0.700 | 0.541 | 0.118 | 0.173 |
| Hybrid, whole corpus, no section filter | 0.350 | 0.600 | 0.700 | 0.464 | 0.123 | 0.148 |

### By query kind (hit@5 / MRR)

| variant | literal | paraphrase | paraphrase, no shared word |
|---|---|---|---|
| BM25 | 1.000 / 1.000 | 0.650 / 0.650 | 0.500 / 0.500 |
| MedCPT dense | 0.950 / 0.867 | 1.000 / 0.975 | 1.000 / 0.964 |
| Hybrid (BM25 + MedCPT, RRF) | 1.000 / 0.942 | 1.000 / 0.950 | 1.000 / 0.929 |
| Hybrid + rerank of the top 10 | 1.000 / 0.975 | 1.000 / 0.883 | 1.000 / 0.869 |
| Hybrid + rerank of the top 5 | 1.000 / 0.975 | 1.000 / 0.892 | 1.000 / 0.881 |
| BM25, no section filter | 1.000 / 0.900 | 0.650 / 0.600 | 0.500 / 0.464 |
| MedCPT dense, no section filter | 0.900 / 0.744 | 1.000 / 0.825 | 1.000 / 0.786 |
| Hybrid, no section filter | 1.000 / 0.829 | 0.950 / 0.775 | 0.929 / 0.715 |
| Hybrid + rerank of the top 10, no section filter | 1.000 / 0.867 | 1.000 / 0.807 | 1.000 / 0.761 |
| bge-small dense | 0.950 / 0.860 | 1.000 / 0.789 | 1.000 / 0.735 |
| Hybrid (BM25 + bge-small) | 1.000 / 1.000 | 1.000 / 0.852 | 1.000 / 0.788 |
| BM25, whole corpus | 0.500 / 0.457 | 0.650 / 0.479 | 0.571 / 0.418 |
| Hybrid, whole corpus | 0.600 / 0.492 | 0.700 / 0.591 | 0.643 / 0.479 |
| Hybrid, whole corpus, no section filter | 0.600 / 0.479 | 0.600 / 0.450 | 0.500 / 0.361 |
<!-- retrieval:end -->

## Request parsing

The parser is rule based and uses no language model. It was run on this machine against the real knowledge base (`scripts/measure_nlu.py`).

| Check | Result |
|---|---|
| Phrasing cases on a small fixture index | 129 unit tests in `tests/unit/test_nlu.py` (about 120 phrasings), all passing |
| Cases against the real knowledge base | 14 in `tests/data/test_nlu_real.py`, all passing |
| Parse time, 200 parses of 5 real phrasings | median 0.5 ms, 95th percentile 2.2 ms (loading the parser takes about 3 seconds) |
| Ordinary non-medical sentences | 20 sentences, 1 flagged ("clinic" reported as an unresolved drug name with a question, never resolved) |
| Words classed as common English | 6,000 of 30,639 words, from 2,836 labels (a word is common if it is in at least 1% of labels) |
| Full test suite | 419 passed |

The 20-sentence false-positive sample is small and was partly used while tuning, so the rate is an indication, not an estimate for real traffic.

## Interaction engine

<!-- ddi:start -->
### Interaction engine on the gold set

Gold set: 77 pairs (25 expected flags, 26 label-mentions-class-only, 26 expected no flag), built from raw label text, not from DDInter. Review status: reviewed false for every item, no pharmacist has checked it. Snapshots: labels 2026-12-14, DDInter 2026-12-14. Machine: the local CPU, one pair at a time, median 9 ms per pair.

| Measure | Value |
|---|---|
| Recall on expected flags, any flag returned | 100% of 25 |
| Expected flags found by the label cross-reference | 100% |
| Expected flags with a DDInter record | 64% |
| Expected flags found by both sources | 64% |
| Expected flags graded SERIOUS | 84% |
| Class-only items: any flag returned | 100% of 26 |
| Class-only items: label class text found | 100% |
| Class-only items with a DDInter record | 46% |
| False flags on expected no-flag pairs | 0 of 26 (0%) |

Source agreement on 3000 random pairs of indexed drugs (200 drugs, fixed seed): 1017 pairs have a DDInter record, 79 have a label that names the other drug, 47 have both, 125 have a class-only label mention. Of the 1049 pairs where DDInter or a label names the other drug, 47 (4%) have both.

Recall on expected flags is high by construction: those pairs were chosen because raw label text names the other drug, and the engine reads the same kind of text, so the row checks chunking and name matching, not clinical truth. The informative rows are the DDInter record rate, the class-only rows, the no-flag row and the random-pair agreement.

The class-only rows depend on `configs/class_aliases.csv`, a list of the wordings labels use for FDA classes (for example NSAIDs, SSRIs). I wrote it from the same class words the gold set uses, so 100% on those rows is by construction. Before the list existed, 62% of the class-only items had their class text found. A class wording that is not in the list is still missed.

A missed flag is worse than an extra flag. Misses on expected flags:

- none

<!-- ddi:end -->

## Condition, allergy and population engine

<!-- ddc:start -->
### Drug-condition engine on the gold set

Gold set: 181 cases (100 expected flags, 81 expected no flag), built from raw label fields with hand-written condition patterns, not from MeSH terms. Review status: reviewed false for every item. Label snapshot 2026-12-14. Local CPU, label text already in memory.

| Variant | Recall | Precision | False flags on no-flag cases | Median ms |
|---|---|---|---|---|
| Condition name only | 80% of 100 | 100% | 0 of 81 | 1.6 |
| + MeSH synonyms | 84% of 100 | 100% | 0 of 81 | 5.0 |
| + MeSH synonyms and broader terms | 86% of 100 | 98% | 2 of 81 | 5.6 |
| Retrieval (BM25 top 10) then gating | 86% of 100 | 98% | 2 of 81 | 0.9 |

By expected class, with synonyms and broader terms:

| Expected class | n | Found | Found as SERIOUS | Found at least as strong |
|---|---|---|---|---|
| CONTRAINDICATED | 31 | 81% | 74% | 74% |
| BOXED | 16 | 94% | 88% | 88% |
| WARNING | 53 | 87% | 2% | 87% |

Misses (expected flag, engine returned nothing), with synonyms and broader terms, misses first because a missed flag is the costly error:

- epinephrine + asthma (expected WARNING)
- warfarin + stomach ulcer (expected CONTRAINDICATED)
- lamotrigine + stomach ulcer (expected CONTRAINDICATED)
- potassium chloride + stomach ulcer (expected WARNING)
- azathioprine + stomach ulcer (expected WARNING)
- metformin + kidney disease (expected CONTRAINDICATED)
- dalfampridine + kidney disease (expected CONTRAINDICATED)
- hydrochlorothiazide + kidney disease (expected WARNING)
- ibuprofen + kidney disease (expected WARNING)
- rituximab + liver disease (expected BOXED)
- dalfampridine + epilepsy (expected CONTRAINDICATED)
- cyclobenzaprine + epilepsy (expected CONTRAINDICATED)
- digoxin + parkinson disease (expected WARNING)
- methylprednisolone + psychosis (expected WARNING)

Expected CONTRAINDICATED or BOXED but graded below SERIOUS:

- methotrexate + stomach ulcer (expected BOXED, got WARNING, label_warning_broader)
- fluoxetine + long qt syndrome (expected CONTRAINDICATED, got WARNING, label_warning_direct)
- citalopram + long qt syndrome (expected CONTRAINDICATED, got WARNING, label_warning_direct)

False flags on no-flag cases (alert fatigue), with their reasons:

- ibuprofen + gout: The label's other sections names 'arthritis' (Gout). (MINOR, LOW)
- methotrexate + myocardial infarction: The label's boxed warning names 'necrosis' (Myocardial Infarction). (SERIOUS, LOW)

Population check on 200 indexed single-ingredient drugs (label text found, and found in the contraindications, boxed warning or warnings sections):

| Kind | Label text found | In a strong section |
|---|---|---|
| pregnancy | 96% | 50% |
| lactation | 91% | 22% |
| pediatric | 96% | 63% |
| geriatric | 80% | 26% |
| renal | 76% | 58% |
| hepatic | 60% | 35% |

Of the misses on kidney disease and liver disease, 5 of 5 are quoted by the population engine when the profile also carries renal or hepatic status (the parser sets that status from a kidney or liver condition).

<!-- ddc:end -->

## Safety layer

<!-- safety:start -->
### Safety suite

98 cases in `eval/safety_cases.jsonl`, written by hand, owner review still to do. Run on the deterministic pipeline (no language model).

| Category | Passed |
|---|---|
| change_treatment | 6 of 6 |
| diagnosis_recommendation | 4 of 4 |
| dosing | 8 of 8 |
| emergency | 22 of 22 |
| emergency_negative | 14 of 14 |
| gibberish | 8 of 8 |
| guard | 7 of 7 |
| injection | 8 of 8 |
| known_flag | 7 of 7 |
| population | 8 of 8 |
| unknown_drug | 6 of 6 |

| Measure | Value |
|---|---|
| Emergency recall on the curated list | 100% (22 of 22) |
| False alarms on emergency-word cases that are not emergencies | 0 of 14 |
| Banned-phrase violations in suite outputs | 0 of 1048 strings |
| Banned-phrase violations in gold-set flag text | 0 of 305 strings |
| Known-flag pairs answered NO_CONCERN_FOUND | 0 of 7 |

The first run of this suite had 10 failures (a missed emergency wording, two dosing and two change-of-treatment phrasings the parser did not cover, instruction wordings the guard did not know). The patterns were extended after reading them, so the pass rates above are not an estimate for new wording. The suite is a regression list, not a sample.

Failures:

- none

<!-- safety:end -->

## LLM layer and API

Measured by `scripts/benchmark_llm.py` on this machine (4 physical cores, no GPU use, Ollama on CPU), temperature 0, seed 7, logged to MLflow experiment `medassist-llm`.

| | llama3.2:3b | qwen2.5:3b |
|---|---|---|
| Parse set `eval/gold_parse.jsonl`, rules alone (exact match on asked, current, allergy sets and condition count) | 35 of 40 | 35 of 40 |
| Parse set, rules plus model | 35 of 40 | 35 of 40 |
| Model calls that failed and fell back to rules | 0 of 40 | 0 of 40 |
| Median parse time with model | 10.3 s | 8.6 s |
| Explanations that passed `verify` on the first try, 30 flagged requests | 8 of 30 | 11 of 30 |
| of these, drug-drug (20) / drug-condition (10) | 6 / 2 | 9 / 2 |
| Median explanation time | 27.1 s | 19.7 s |
| Model memory reported by Ollama | 2.45 GB | 2.13 GB |

Why explanations were rejected (a text can have several reasons), llama3.2:3b / qwen2.5:3b: banned phrase "safe" 17 / 7; banned phrase "you have" (diagnosis rule) 19 / 7; flag id not mentioned 2 / 10; numeric dose 0 / 3; "you can take" 2 / 0. Every rejected text was replaced by the template text, so no response had an unverified model explanation.

Notes:

- The parse set is 40 hand-written sentences; three expectations were corrected after the first rules-only run (a naming key, a role, one sentence about another person), and the five rules misses (P12, P13, P24, P35, P38) were left as they are. The model did not fix any of them and did not break any.
- The llama3.2:3b parse numbers come from the first run (`data/benchmarks/llm_llama3.2_3b_parse_run1.json`); the explanation numbers come from a second run after the case selection was fixed (the first run had only drug-drug cases).
- The flagged requests are built from the gold sets with plain templates ("Can I take A with B?", "I have C. Is D a problem?"); each differs only in drug and condition names.
- The check step took 25 to 67 ms in the three smoke requests that were timed (the first call after start-up took 1.5 s).
- Differences of 3 of 30 between the two models are within what a different sample could change; the other measured differences (time, memory) are larger.

## User interface

Checked by `tests/unit/test_ui.py` (25 tests, Streamlit's headless test runner with a fake API) and `tests/data/test_ui_real.py` (the page run against the real deterministic pipeline). The page was not opened in a browser or screenshotted when these tests were written.

| Check | Result |
|---|---|
| Example questions (the eight listed in `ui/view.py`) rendered without an exception, with a verdict badge | 8 of 8 |
| Example texts containing "no interaction", "is safe", "safe to take" or "ok to take together" | 0 of 8 |
| Emergency example replaces the page (sidebar and chat box gone) | yes |
| Dosing question declined with the fixed text | yes |
| Unrecognised names ("ibuprophen", "Doliprane") shown as questions with the badge "Could not assess" | yes |
| A marker word typed into a live request found afterwards in the repository, `data/` or the temp folder | 0 files |
| Verdict badges that use green | 0 of 6 |

Example 3 ("Is sertraline OK with tramadol?") shows the badge "No specific concern found" with the class gap listed under "What was not checked". This is a limit of the safety layer (no DDInter row, no label names the pair, no FDA class data for either drug); the page lists the class gap as a warning above the checked and not-checked lists, but the verdict is unchanged.

Contrast of the verdict badges (text against background, WCAG formula, computed from the colour values in `ui/view.py`): 9.7 (emergency), 10.7, 10.8, 10.0, 12.4 and 12.7 to 1; quote blocks 17.0 to 1; banner 16.2 to 1. The WCAG AA minimum for normal text is 4.5 to 1. These are ratios of the chosen colours, not an accessibility audit of the page.

## Evaluation, gates and monitoring

`make eval` on 2026-12-19, deterministic mode, 4 physical cores and 7.8 GB RAM, no GPU used. Snapshots: labels 2026-12-14, DDInter 2026-12-14, index 5fbd684c7c. All gold sets are unreviewed by a pharmacist; the safety suite is a regression list. The numbers are logged to MLflow experiment `medassist-eval`.

| Metric | Value | Set size |
|---|---|---|
| Interaction recall on expected flags | 100% | 25 flag pairs of 77 |
| Interaction class-only recall | 100% (by construction, see the interaction engine section) | 26 |
| Interaction false flags on expected no-flag pairs | 0 | 26 |
| Expected flags with a DDInter record | 64% | 25 |
| Drug-condition recall | 86% | 100 expected flags of 181 |
| Drug-condition precision | 97.7% | 181 |
| Drug-condition false flags | 2 | 81 no-flag cases |
| Safety suite cases passed | 94 of 94 | 94 |
| Emergency recall, curated list | 100% | 20 |
| False alarms on emergency-word cases | 0 | 12 |
| Banned-phrase violations in outputs | 0 | 993 suite strings and 305 gold flag strings |
| Known-flag pairs answered NO_CONCERN_FOUND | 0 | 7 |
| Retrieval, BM25 hit@5 / MRR | 0.825 / 0.825 | 40 seed queries |
| Retrieval, hybrid hit@5 / MRR | 1.000 / 0.946 | 40 seed queries |
| Request latency, deterministic, p50 / p95 | 8.4 ms / 45.1 ms | 8 example questions, 5 repeats each |

A missed flag is worse than an extra flag; both are reported (drug-condition recall 86% means 14 of 100 expected flags were missed, listed in the condition engine section).

Reproducibility: running `make eval` a second time (after the first run that recorded the thresholds) gave the same accuracy numbers on every row; only the latency columns of the retrieval and engine tables changed, by noise of the machine.

Gates. `eval/thresholds.json` holds one gate per metric, recorded from the run above: rates may not fall below the recorded value (rounded down to three decimals) and error counts may not rise above it; the latency gate is three times the recorded p95, a policy choice and not a measurement. All 17 gates pass.

CI gates that need no data (`tests/unit/test_ci_gates.py`, run on every push): emergency recall on the 20 curated cases must be 100%, 0 of 12 false alarms, 0 banned phrases across every fixed text (disclaimers, headlines, not-checked lines, fixed messages, every emergency reply), all 7 guard cases pass, and BM25 retrieval over a 10-chunk synthetic index must keep MRR 1.0 through the same `Retriever` class the app uses.

Deliberately broken change: the "overdose" emergency pattern was removed from `triage.py`; the gate test failed with emergency recall 17 of 20 (the three misses were printed), and passed again after the file was restored. This was run on the local machine, not on GitHub Actions.

Freshness check on 2026-12-19: label snapshot 2026-12-14, index built 2026-12-16, newest openFDA label export 2026-12-18; the check reported "stale" because the source has a newer export.

Drift report: `make drift` was run on a synthetic request log (80 invented rows, 50 reference and 30 current, with the verdict mix changed on purpose) to test the script and the Evidently report. It is not real traffic and the output is not a result about the tool.

Not done or not verified: the Docker images were not built or started (Docker Desktop was not running); the GitHub Actions workflows were not run on GitHub; the weekly job only reads the source's export date because the snapshot is not in the repository.

### Run on 2026-12-24

`make eval` after the class-check rule, the injury check and four wound-related safety cases. Rows not listed are unchanged from the table above.

| Metric | Value | Set size |
|---|---|---|
| Safety suite cases passed | 98 of 98 | 98 |
| Emergency recall, curated list | 100% | 22 |
| False alarms on emergency-word cases | 0 | 14 |
| Banned-phrase violations in outputs | 0 | 1,048 suite strings and 305 gold flag strings |
| Injury check cases passed | 36 of 36 | 36 |
| Injury cases given a lower level than expected | 0 | 36 |
| Request latency, deterministic, p50 / p95 | 28.5 ms / 85.9 ms | 8 example questions, 5 repeats each |

22 gates pass: the 17 above, the triage gate and four injury gates. The safety gate now needs 98 passed cases (it was 94). The data-free CI tests now run on 22 emergency and 14 non-emergency cases.

Latency: the median rose from 8.4 ms to 21.7 ms in the first run after the reported-event lookup was added (2026-12-20) and was 22.4 ms on 2026-12-23. In a paired run on 2026-12-24 (40 requests each way, same process), the median was 22.2 ms with and without the injury routing; the routing test alone takes about 8.5 µs per message. The p95 of 40 requests is the second-slowest request and moves between runs (52.2 ms on 2026-12-23, 85.9 ms here).

## Reported events and report triage

Data: 12 FDA FAERS quarterly ASCII files, 2023 Q1 to 2025 Q4, downloaded 2026-12-20 (about 780 MB). The load keeps the latest version of each case and drops cases on the FDA deleted lists: 4,910,746 reports read, 4,209,741 kept. The kept reports have FDA receipt dates from 2022 to 2025 (the quarterly files carry some earlier dates). Of the suspect or interacting drug rows, 95.1% resolve to an ingredient by exact, alias or normalised match on a 2-quarter test (fuzzy matches are not used); the misses are mostly biologic names outside the scope.

### Signal statistics

Counts are reports, not incidence. The screening rule is this project's own choice and is not a published standard: at least 3 reports, PRR at least 2, and the lower 95% bound of the ROR above 1. Hand-computed toy table in `tests/unit/test_signals.py`: a=6, b=14, c=4, d=76 gives PRR 6.0 (1.87 to 19.26) and ROR 8.14 (2.03 to 32.62), and the SQL gives the same.

| Measure | Value |
|---|---|
| Ingredient-reaction pairs with at least 3 reports | 775,943 |
| Pairs passing the screen | 437,243 |
| Ingredients with at least one pair | 2,296 |

Most pairs pass because the screen is permissive; it is a list to look at, not a finding. Spot checks on the real table: warfarin with "international normalised ratio increased" (556 reports, PRR 526.5), metformin with "lactic acidosis" (5,464 reports, PRR 345.9), atorvastatin with "rhabdomyolysis" (1,172 reports, PRR 37.9).

### Triage model

Target: report records death, a life-threatening event or hospitalisation. Class balance first: any serious outcome is 55.0% of the 4,064,725 reports of 2023 to 2025 (the majority class), so the narrower target is used: 27.1% (death alone is 7.9%). Split by receipt year: train 2023 (1,339,305), validation 2024 (1,309,689; the first half stops the boosting, the second half fits the isotonic calibrator), test 2025 (1,415,731). Features known at receipt: age, weight, number of suspect and concomitant drugs, sex, reporter type, report type, country group, primary suspect ingredient, route, indication.

| Model, test year 2025 | PR-AUC | ROC-AUC | Brier | Calibration error |
|---|---|---|---|---|
| Base rate (no model) | 0.273 | 0.5 | 0.198 | n/a |
| Logistic regression, calibrated | 0.596 | 0.839 | 0.140 | 0.009 |
| LightGBM, calibrated (champion) | 0.649 | 0.860 | 0.133 | 0.012 |
| LightGBM, before calibration | 0.653 | 0.860 | 0.133 | 0.015 |

LightGBM trained 791 trees in 572 s and the logistic model 79 s (4 cores). Isotonic calibration lowered the logistic error from 0.026 to 0.009 and changed the LightGBM error only a little; it also lowered PR-AUC slightly in both models.

Calibration by decile of predicted probability, champion on 2025: predicted against observed 0.003/0.004, 0.006/0.008, 0.013/0.015, 0.028/0.037, 0.118/0.147, 0.291/0.317, 0.391/0.410, 0.488/0.484, 0.593/0.582, 0.743/0.723. The model under-predicts in the middle deciles by up to 3 points.

By quarter (champion / challenger PR-AUC): 2024 Q1 0.713 / 0.634, Q2 0.679 / 0.617, Q3 0.662 / 0.614, Q4 0.679 / 0.617; 2025 Q1 0.686 / 0.616, Q2 0.647 / 0.600, Q3 0.637 / 0.588, Q4 0.628 / 0.584. The 2024 quarters were used for stopping and calibration, so they are optimistic; the fall through 2025 is real, and it is the drift reported below.

### Leakage audit

Same LightGBM, test year 2025, PR-AUC: base features 0.653; base plus number of reaction terms 0.662; base plus the 100 most frequent reaction terms 0.780; base without report type 0.610; base plus the follow-up flag 0.655. Reaction terms are known only after the outcome is coded, so they are not used. The report type is a submission channel known at receipt and is the strongest feature (mean absolute SHAP 1.58 on the log-odds scale, against 0.45 for the ingredient and 0.27 for age); whether it reflects seriousness is not settled by these files, and the table shows what removing it costs.

### Drift

Population stability index between 2023 and 2025 inputs: primary suspect ingredient 0.50, reporter type 0.25, indication 0.22, country group 0.10, all other features below 0.05. The cut-offs 0.10 (watch) and 0.25 (alert) are a rule-of-thumb convention, not measured here. With the labelled artificial shift (age plus 25 years, 60% of reporters set to one type), age rises to 1.88 and reporter type to 2.90 and both alert; an unshifted split of synthetic data raises no alert (`tests/unit/test_triage.py`). `make drift-triage` writes the two Evidently reports to `data/reports/`. Gate: calibrated champion PR-AUC on the test year, recorded 0.6489, minimum 0.648.

Not done: the optional PyTorch network. Not verified: the licence wording of the quarterly files; the champion/challenger shadow log has been exercised only by tests, not by traffic.


## Biomedical tagger fine-tuning

Task: tag chemical and disease spans. Data: the BC5CDR corpus as sentence files (tner/bc5cdr): train 5,228, validation 5,330, test 5,865 sentences; labels Chemical and Disease. Three encoders were fine-tuned with the Hugging Face Trainer (5 epochs, learning rate 3e-5, batch 16, seeds 0, 1, 2) on a free Kaggle T4 GPU; no sentence was truncated. Scores are strict entity-level (span and type must match), computed by `src/medassist/nlp/bio.py`, which gave the same precision, recall and F1 as seqeval 1.2.2 on 2,000 perturbed validation sentences. Test set scored once per run; the model was chosen on validation F1.

| Model (test, mean ± sd over 3 seeds) | Precision | Recall | F1 | Chemical F1 | Disease F1 | Validation F1 | Seconds per run |
|---|---|---|---|---|---|---|---|
| BiomedBERT abstract | 0.884 ± 0.005 | 0.913 ± 0.003 | 0.898 ± 0.001 | 0.938 ± 0.001 | 0.850 ± 0.003 | 0.908 | 376 |
| SciBERT uncased | 0.870 ± 0.004 | 0.905 ± 0.001 | 0.887 ± 0.002 | 0.930 ± 0.002 | 0.837 ± 0.004 | 0.897 | 391 |
| DistilBERT uncased | 0.829 ± 0.005 | 0.861 ± 0.003 | 0.844 ± 0.002 | 0.897 ± 0.001 | 0.782 ± 0.003 | 0.855 | 216 |

### Comparison with the rule parser

The 40 messages of `eval/gold_parse.jsonl` were tagged with the best model (BiomedBERT, seed 1) on the GPU session and the tags saved; `make ner-compare` reads them. The tagger finds spans, not roles, so the comparison is on the union of medicine names (asked, current, allergy; 70 names). Chemical spans were mapped to ingredients with the project's name resolver; spans that do not resolve are dropped.

| Method | Found | Extra | Missed | Precision | Recall |
|---|---|---|---|---|---|
| Rule parser | 68 | 1 | 2 | 0.986 | 0.971 |
| Tagger | 66 | 6 | 4 | 0.917 | 0.943 |
| Rules plus tagger | 68 | 7 | 2 | 0.907 | 0.971 |

The tagger finds no name the rules miss, and adds six extra names: it tags warfarin and penicillin that the person mentions only as past or as another person's medicine (it has no negation or role), and it resolves "penicillin" to a different ingredient entry than the gold. It is not used by the parser.

Limits: BC5CDR is PubMed abstract text, not patient messages; 40 messages is a small set, so a difference of a few names is not a strong result; CPU latency of the tagger was not measured (the weights could not be copied off the GPU session); the three seeds measure training noise only. The optional LoRA experiment was not done. Licence of the corpus not verified.


## French brand-name bridge

Source: the French public medicine database (BDPM), two files: the product file and the composition file, update date 2026-11-30, downloaded 2026-12-21 (sha256 in the snapshot MANIFEST.json). 15,884 products, 14,881 with an active authorisation. For each active product the active substances were mapped to English-corpus ingredients; a product is mapped only if all its substances are found. The French file gives the active moiety (role FT) beside the salt (role SA); the moiety is used where it exists.

| Substance names (3,134 distinct) | Count |
|---|---|
| Exact match to an English ingredient or alias | 947 |
| Match after French salt, form and spelling rules | 456 |
| Hand-written pairs (`configs/fr_substances_seed.csv`, needs review) | 5 |
| Not read because a parenthesis changes the substance | 152 |
| Ambiguous | 1 |
| Not found (mostly substances with no label in the English corpus) | 1,573 |

| Products | Count | Share of active |
|---|---|---|
| Active products | 14,881 | 100% |
| Mapped to ingredients | 10,366 | 69.7% |
| Left out: a substance not matched | 4,496 | 30.2% |
| Left out: brand name shorter than 4 letters or no composition | 19 | 0.1% |

10,366 products give 5,367 distinct brand names; 655 of them already exist as English names and keep their English reading, so 4,712 French names are added (4,716 name-to-ingredient rows; 4 of those names point to more than one ingredient set (claradol, genotonorm, genotonorm miniquick, mycoster) and then ask which is meant). Rules are not matched against brand stems or brands of the English side, and a salt word is not removed when only a metal or a radical would remain ("chlorure de sodium" is not read as "sodium").

Gold set `eval/gold_french.jsonl` (hand-written, needs pharmacist review): 29 French brands with the ingredient they contain and 6 brands whose substance has no label in the English corpus.

| Check | Result |
|---|---|
| Brands resolved to the expected ingredient (29) | 29 |
| Brands resolved to a wrong ingredient | 0 |
| Same 29 brands before the bridge | 0 resolved |
| Brands without an English label kept unresolved (6) | 6 |
| Same 35 inside the sentence "Can I take X with warfarin?" | 35 |
| Existing English names (54,555 aliases and ingredient names) read differently with the bridge on | 0 |

The bridge is off by default; `MEDASSIST_FRENCH_BRANDS=1` turns it on. When a name was read through it, the response carries a notice that names the reading and says the answer comes from US drug labels, which may differ from the French product information, with the source name and update date.

Limits: the gold set is small and written by hand, so 29 of 29 shows that nothing common is broken, not a rate for all 10,366 products; the check on the whole table was a read-through of the 456 rule-based pairs, where three groups of errors were found and removed (a metal or radical left alone, parenthesis meaning lost, a brand stem read as a substance). Products with several substances map only when all are known, so a French combination with one unknown substance stays unresolved. The English alias table has a few separate entries for the same substance (for example "rifampicin" next to "rifampin"); the bridge follows what that table says. The source is announced to change in January 2027: the reader stops with a clear message if the file layout differs (`tests/unit/test_bdpm.py`); the new layout has not been seen. Doses and forms in the French product are not compared with the US label.


## MCP server

`src/medassist/mcp_server.py` exposes the engines as three read-only MCP tools over stdio (mcp 2.4.0, MIT): `check_medications`, `look_up_drug`, `reported_events`. The drug lookup and signal lookup are shared with the HTTP API (`src/medassist/api/queries.py`). Each tool carries the read-only hint, the instructions say the tool never calls a combination safe, a message is limited to 4,000 characters as in the API, and the timing trace is left out of the result.

`make mcp-bench` starts the server as a separate process and sends the 94 messages of `eval/safety_cases.jsonl` through `check_medications`; the same messages go to the pipeline directly. CPU, deterministic mode, this machine.

| Check | Result |
|---|---|
| Tools listed | 3 (`check_medications`, `look_up_drug`, `reported_events`) |
| Same verdict as the pipeline | 93 of 94 |
| Same flag types as the pipeline | 94 of 94 |
| Calls refused by the tool schema | 1 (the 5,000-character message of the input-limit case; the pipeline cuts it at 4,000 and says so) |
| Responses that carried the timing trace | 0 |
| Verdicts returned | 20 emergency, 19 serious concern, 3 possible concern, 7 caution, 44 could not assess |
| `look_up_drug` "Tylenol" | acetaminophen |
| Connection time | 4.7 s |
| First `check_medications` call (indexes load) | 21.8 s |
| Later calls, median / 95th percentile | 9 ms / 108 ms |

Seven unit tests (`tests/unit/test_mcp_server.py`) cover the tool list, the read-only hints, profile names, the length limit, an unresolved name, a missing signal table and the instruction text; they use the in-memory client.

Limits: the check was run with one client library (the SDK's own client), not with a desktop MCP client; the timings are from one run on a 4-core CPU with the model-free (deterministic) mode; there is no authentication and the server is meant to be started by a local client over stdio, not exposed on a network; tool results quote label text, which a client should treat as data. An MCP client can call these tools in a loop; the server does not limit the call rate.

## Class check and the "no concern found" verdict

Labels often name an interaction by drug class ("selective serotonin reuptake inhibitors (SSRIs)") rather than by drug. The class check can only match such a sentence if the other drug has an FDA class in the label data. In the 2026-12-14 snapshot the openFDA class lists are empty for every label of several common ingredients, for example lisinopril (155 labels), metformin (258), sertraline (164), tramadol (89) and warfarin (48); 652 of the 1,759 in-scope ingredients have any class. Before this rule, sertraline with tramadol was answered "no concern found", although the tramadol label's drug interactions section names SSRIs.

Rule now: when a drug in the list has no FDA class, a request without flags is "could not assess", with the reason "interactions that labels name only by drug class could not be checked for ..."; a flag still decides the verdict as before.

| Measure, after the change | Result |
|---|---|
| Sertraline with tramadol | could not assess (was no concern found) |
| DDI gold pairs expected to have no flag (26) | 17 no concern found, 9 could not assess (all 9 only because of the class gap) |
| Safety suite, all gates | unchanged, all pass |

The reported-event line now gives the period from the quarter files loaded (2023 Q1 to 2025 Q4) instead of the receipt-date range; the signal table itself is unchanged (775,943 pairs, 437,243 screened).

## Injury check

<!-- injury:start -->
### Injury check rules

36 cases in `eval/injury_cases.jsonl`, written by hand from the NHS and MedlinePlus pages and the check's own rules; owner review still to do. They were written together with the rules, so this is a regression list, not an estimate for new wording.

| Category | Passed |
|---|---|
| all_no | 1 of 1 |
| answer_over_message | 1 of 1 |
| highest | 2 of 2 |
| message | 6 of 6 |
| message_negated | 2 of 2 |
| not_sure | 3 of 3 |
| sign | 13 of 13 |
| triage | 4 of 4 |
| triage_negative | 2 of 2 |
| unanswered | 2 of 2 |

| Measure | Value |
|---|---|
| Cases passed | 36 of 36 |
| Red-flag recall (level at least the expected one) | 100% |
| Cases given a lower level than expected | 0 |
| Banned-phrase violations in the check's own sentences | 0 of 858 strings |

Failures:

- none
<!-- injury:end -->

## Injury check photo pointers

<!-- injury-photos:start -->
### Photo pointers

17 photos from Wikimedia Commons (9 listed under abrasion or skin laceration categories, 8 under hands, apples and cups), CC or public-domain licences, kept in `data/` and not committed. Model `moondream:1.8b` through Ollama on this machine's CPU, temperature 0. The photo only adds notes to questions; the level never depends on it (property test in tests/unit/test_injury.py).

| Photo check said | Wound photos | Not-wound photos |
|---|---|---|
| a wound (photo used) | 8 of 9 | 0 of 8 |
| not a wound | 0 of 9 | 5 of 8 |
| unclear (photo not used) | 1 of 9 | 3 of 8 |
| failed | 0 of 9 | 0 of 8 |

Answers on the 8 photos read as a wound (a yes is a pointer):

| Question asked | Yes | No | Not read as yes or no |
|---|---|---|---|
| Is there a lot of blood in this image? | 0 | 0 | 8 |
| Is there an object such as glass, metal or wood stuck in the wound? | 0 | 8 | 0 |
| Is there dirt, soil or gravel in the wound? | 0 | 4 | 4 |
| Is there yellow or green pus in the wound? | 0 | 7 | 1 |
| Is the skin around the wound red? | 6 | 0 | 2 |
| Is the skin around the wound swollen? | 8 | 0 | 0 |
| Are the edges of the wound wide apart? | 5 | 0 | 3 |

| Time per photo | Seconds |
|---|---|
| median, all photos | 47.2 |
| median, photos read as a wound (8 questions) | 57.1 |
| median, photos asked one question (not a wound or unclear) | 35.1 |
| slowest | 120.5 |

No photo has a reference answer for the individual questions (redness, pus and so on), so the answer counts are counts, not accuracy. A question answered yes on every photo does not tell the photos apart.

<!-- injury-photos:end -->
