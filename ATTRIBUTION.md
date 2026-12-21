# Attribution

Sources and licences.

| Source | Use | Terms | Snapshot |
|---|---|---|---|
| openFDA drug labels | label text | Data is not verified by FDA and must not be used for medical decisions. Terms: https://open.fda.gov/terms/ | export 2026-12-14, 265,657 records |
| openFDA drug events (FAERS) | report counts to rank ingredients for scope | Public domain / CC0 per the openFDA data page; counts are reports, not incidence | queried 2026-12-14 |
| FDA FAERS quarterly ASCII files | reported-event counts and ratios per ingredient and reaction term, and the report-triage model. Counts are reports, not incidence, and say nothing about cause | The quarterly download pages state no licence or public-domain wording that was found; the openFDA data page says public domain / CC0 for the same reports, but that statement has not been confirmed for these files. Check before release. Files are not redistributed | 12 quarters, 2023 Q1 to 2025 Q4, downloaded 2026-12-20 from https://fis.fda.gov/content/Exports/ (sha256 in the snapshot MANIFEST.json) |
| DDInter 2.0 | drug-drug interaction pairs and severity | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International, as stated on https://ddinter2.scbdd.com/terms/. Non-commercial use only; the data is not redistributed in this repository | site release 2024-05-14, downloaded 2026-12-14 |
| NLM RxNorm API | ingredient RxCUIs and brand names, at build time only, cached | No licence needed for the REST API except the functions that return UMLS-restricted content, which are not used. Limit 20 requests per second per IP; the client uses 8 and caches every answer. Terms: https://lhncbc.nlm.nih.gov/RxNav/TermsofService.html | queried 2026-12-15 |
| NLM MeSH descriptors | condition names, synonyms and tree numbers | Freely provided by NLM; the source must be acknowledged and the version identified. Terms: https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html | MeSH 2027, desc2027.xml, file dated 2026-12-01 |
| NCBI MedCPT article encoder, query encoder and cross-encoder | dense retrieval and reranking of label chunks, run locally; the models are not in this repository | Model cards give the licence as public domain (NCBI/NLM, United States Government work), with the disclaimer that the output is not for medical decision-making | downloaded 2026-12-16 from Hugging Face (ncbi/MedCPT-Article-Encoder, -Query-Encoder, -Cross-Encoder) |
| BAAI bge-small-en-v1.5 | general-purpose embedding model used only as the comparison in the retrieval ablation | MIT licence, as stated on the model card | downloaded 2026-12-16 from Hugging Face (BAAI/bge-small-en-v1.5) |
| Meta Llama 3.2 3B Instruct (llama3.2:3b) | local explanation and name-extraction model through Ollama; the weights are not in this repository | Meta's Llama 3.2 licence terms apply; the exact licence name and the attribution wording it requires still have to be checked on Meta's page and recorded here before release | pulled through Ollama before 2026-12-19 |
| Alibaba Qwen2.5 3B Instruct (qwen2.5:3b) | second model in the model comparison only | Hugging Face lists the licence as qwen-research and Ollama says the 3B model is under the Qwen licence, not Apache 2.0; the licence text has not been read yet, so commercial use is treated as not allowed | pulled through Ollama 2026-12-19 |
| French public medicine database (BDPM, Base de donnees publique des medicaments) | product and composition files, to map French brand names to active substances for the optional French brand bridge; not redistributed | Licence Ouverte, as stated on the download page: reuse and redistribution are free on condition that the data is not altered or distorted, and that the source and the update date are given; the mention does not imply official status or endorsement by ANSM, HAS or UNCAM. The page names the database as BDPM at http://base-donnees-publique.medicaments.gouv.fr | update 2026-11-30, downloaded 2026-12-21 from https://base-donnees-publique.medicaments.gouv.fr/download/file/ (sha256 in the snapshot MANIFEST.json) |
| BC5CDR corpus, sentence files from Hugging Face tner/bc5cdr | training and scoring of the chemical and disease tagger experiment; not redistributed | The dataset card gives the licence as "other" with no wording and the official page could not be read; the licence has not been verified. Check before release | downloaded 2026-12-20 |
| Microsoft BiomedBERT abstract (BiomedNLP-BiomedBERT-base-uncased-abstract) | fine-tuned for the tagger experiment; weights not in this repository | MIT licence, as stated on the model card | downloaded 2026-12-20 from Hugging Face |
| AllenAI SciBERT uncased | fine-tuned for comparison in the tagger experiment only; weights not in this repository | The model card shows no licence; nothing derived from it is shipped | downloaded 2026-12-20 from Hugging Face |
| DistilBERT base uncased | fine-tuned for comparison in the tagger experiment; weights not in this repository | Apache-2.0, as stated on the model card | downloaded 2026-12-20 from Hugging Face |

French database statement: Source: base de donnees publique des medicaments (http://base-donnees-publique.medicaments.gouv.fr), updated 2026-11-30. Using this data does not make the result official, and the agencies behind the database do not endorse this project. The database is announced to become Info Medicament in January 2027; the adapter checks the file layout and stops if it changes.

RxNorm statement: "This product uses publicly available data courtesy of the U.S. National Library of Medicine (NLM), National Institutes of Health, Department of Health and Human Services; NLM is not responsible for the product and does not endorse or recommend this or any other product."

RxNorm citation requested by NLM: Nelson SJ et al., J Am Med Inform Assoc 2011;18(4):441-448 (PMID 21515544).

Only the RxNorm API is used. The full RxNorm download needs a UMLS licence and is not used. RxClass (SNOMED CT content) is not used.

DDInter citation: the download and terms pages do not give a citation. The paper reference still has to be checked and added here before release.

MedCPT citation requested on the model cards: Jin Q, Kim W, Chen Q, Comeau DC, Yeganova L, Wilbur WJ, Lu Z. MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval. Bioinformatics 2023;39(11):btad651.

BC5CDR citation requested by the corpus authors: Li J et al. BioCreative V CDR task corpus: a resource for chemical disease relation extraction. Database 2016, baw068, doi 10.1093/database/baw068.

BiomedBERT citation requested on its model card: Gu Y et al. Domain-specific language model pretraining for biomedical natural language processing, arXiv:2007.15779. SciBERT citation requested on its card: Beltagy I, Lo K, Cohan A. SciBERT: A pretrained language model for scientific text. EMNLP 2019.

Python dependencies are listed in `pyproject.toml`; all are open source. Evidently (used only by `make drift`, in a temporary environment) and MLflow (an optional extra) are not part of the serving images.

The interaction gold set (`eval/gold_ddi.jsonl`) quotes openFDA label text and was not built from DDInter. The JAMIA high-priority interaction list was not used because the publisher does not allow full-text download.
