# Data field map

Measured on the openFDA drug label snapshot 2026-12-14: 265,657 records, 265,657 distinct set_id values.

## Label fields the engines care about

| field | records with text | share |
|---|---|---|
| boxed_warning | 33,509 | 12.6% |
| contraindications | 90,664 | 34.1% |
| drug_interactions | 69,488 | 26.2% |
| warnings | 211,150 | 79.5% |
| warnings_and_cautions | 47,830 | 18.0% |
| precautions | 47,449 | 17.9% |
| pregnancy | 70,149 | 26.4% |
| nursing_mothers | 48,247 | 18.2% |
| pediatric_use | 69,880 | 26.3% |
| geriatric_use | 59,395 | 22.4% |
| use_in_specific_populations | 44,140 | 16.6% |
| adverse_reactions | 92,820 | 34.9% |
| indications_and_usage | 256,327 | 96.5% |
| dosage_and_administration | 255,767 | 96.3% |
| active_ingredient | 163,371 | 61.5% |
| spl_unclassified_section | 108,036 | 40.7% |
| spl_product_data_elements | 265,359 | 99.9% |

## The openfda block

179,104 records (67.4%) have no `openfda` block at all, so they have no generic name, brand name, RxCUI or pharmacologic class from that source. They still carry label text (see the table above), so ingredient names for them have to come from `active_ingredient` or `spl_product_data_elements`.

| openfda field | records | share of all records |
|---|---|---|
| generic_name | 86,553 | 32.6% |
| brand_name | 86,553 | 32.6% |
| substance_name | 84,879 | 32.0% |
| rxcui | 64,747 | 24.4% |
| unii | 84,871 | 31.9% |
| product_type | 86,553 | 32.6% |
| route | 85,237 | 32.1% |
| pharm_class_epc | 24,922 | 9.4% |
| pharm_class_moa | 11,392 | 4.3% |
| pharm_class_cs | 14,241 | 5.4% |
| pharm_class_pe | 11,682 | 4.4% |

## Product types

| product_type | records | share |
|---|---|---|
| (no openfda) | 179,104 | 67.4% |
| HUMAN OTC DRUG | 49,259 | 18.5% |
| HUMAN PRESCRIPTION DRUG | 37,192 | 14.0% |
| PLASMA DERIVATIVE | 87 | 0.0% |
| CELLULAR THERAPY | 15 | 0.0% |

## Old-format labels

6,076 records (2.3%) have none of boxed_warning, contraindications, warnings, warnings_and_cautions or precautions. Of these, 819 have text only in `spl_unclassified_section`.

## Text length (characters, 10th / 50th / 90th percentile, non-empty sections)

| field | p10 | p50 | p90 |
|---|---|---|---|
| contraindications | 118 | 396 | 1151 |
| drug_interactions | 460 | 2412 | 7714 |
| boxed_warning | 350 | 1262 | 3313 |
| warnings | 59 | 365 | 3350 |

## Other notes

- Every text field is a list of strings; they are joined with a blank line.
- Fields ending in `_table` hold table text and are not loaded.
- `effective_time` is YYYYMMDD in all but a handful of records (see the ingest log).
- There are no duplicate set_id values in the snapshot, so each label appears once.

## DDInter 2.0 CSV files

Five columns: `DDInterID_A`, `Drug_A`, `DDInterID_B`, `Drug_B`, `Level`. There are no mechanism or management columns in the downloadable files. The download page offers eight files, one per ATC letter (A, B, D, H, L, P, R, V). The same pair appears in either order and under both drugs' files, so pairs are de-duplicated on the unordered pair of DDInter ids.

| Level | pairs after de-duplication |
|---|---|
| Moderate | 96,675 |
| Unknown | 29,813 |
| Major | 26,914 |
| Minor | 6,833 |

## French public medicine database (BDPM), snapshot 2026-12-21

Tab-separated text, no header row, Windows-1252 encoding. Update date shown on the download page: 2026-11-30.

Product file `CIS_bdpm.txt` (15,884 rows, 12 columns): product code (8 digits), name with strength and form, form, route, authorisation status, procedure, marketing status, authorisation date (dd/mm/yyyy), safety-notice status, European number, holder, reinforced monitoring. Used: code, name, status ("Autorisation active": 14,881 rows).

Composition file `CIS_COMPO_bdpm.txt` (32,379 rows, 8 columns): product code, pharmaceutical element, substance code, substance name, strength, strength reference, role (SA active substance 26,853 rows; FT therapeutic fraction 5,526 rows), link number tying an SA row to its FT row. Used: code, substance name, role, link number. Where a link has both rows the FT row (the active moiety) is used.

Not used: presentation, generics, reimbursement and opinion files.

## Injury guidance pages, snapshot 2026-12-23

Two HTML pages, saved once per day folder with size, sha256, copy time and the date printed on the page (`MANIFEST.json`). `medassist.injury.source` keeps the visible headings (h1 to h4), paragraphs and list items, skips scripts, navigation, header, footer and forms, decodes entities and turns curly quotes, dashes and non-breaking spaces into plain characters. A quote counts as found only when it appears word for word in that text.

NHS "Cuts and grazes" (33,838 bytes, "Page last reviewed: 02 April 2026"). Used blocks, in page order: the list under "What to do if the wound is bleeding a lot" (8 items), the paragraph and list under "How to clean and dress a cut or graze" (1 paragraph, 6 items, 1 closing paragraph), the list under "Urgent advice: Ask for an urgent GP appointment or get help from NHS 111 if:" (5 items) and the list under "Immediate action required: Call 999 or go to A&E if:" (6 items, 2 following paragraphs). Not used: the opening paragraphs, the painkiller paragraph, the links to other sites and the treatment section.

MedlinePlus "Wounds and Injuries" (120,516 bytes, "Last updated March 10, 2023"). Used: one sentence of the topic summary ("You should also seek attention if ..."). Not used: the rest of the summary and every linked article.

The warning-sign table `configs/injury_signs.yaml` holds, per sign: an id, an advice level (EMERGENCY, URGENT or SEE_CLINICIAN, from the heading or sentence the sign sits under), the question asked, the quotes with their source and heading, the message phrases that count as "yes", and the photo cues that may point to it. Per source it also records `copied` (the day the quotes were last checked word for word against a saved copy, 2026-12-23) and `reviewed` (the date printed on that copy). Answers take both dates from the newest saved copy that still has every quote of that source, and fall back to these two fields when no such copy is on the machine.

| Level | Signs | Source of the level |
|---|---|---|
| EMERGENCY | 6 | NHS, "Immediate action required" |
| URGENT | 5 | NHS, "Urgent advice" |
| SEE_CLINICIAN | 2 | MedlinePlus, "You should also seek attention if" |
