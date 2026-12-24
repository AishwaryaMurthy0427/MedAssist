# MedAssist

A locally runnable assistant for medication-safety questions about prescriptions, aware of the patient's history. It flags possible concerns and shows the label or database text behind each flag.

## Install and run

```
make setup
make test
```

Data steps (the downloads are about 2 GB and are not stored in the repository):

```
uv run python -m medassist.ingest.openfda_labels
uv run python -m medassist.ingest.ddinter
uv run python -m medassist.kb.mesh_download
make ingest
uv run python scripts/build_kb.py --rxnorm
```

After the first run, `make kb` rebuilds the ingredient tables from the cached RxNorm answers.

Retrieval index. The models are downloaded from Hugging Face into `data/models` (MedCPT article, query and cross-encoder, and bge-small-en-v1.5, about 1.4 GB). Then:

```
make index
```

The first run writes the chunks and the BM25 index and prints the folder to embed. On a machine without a GPU, embedding the 83,750 distinct chunk texts takes hours, so run `scripts/embed_remote.py` on a GPU notebook, copy `medcpt_article.npy` and `bge_small.npy` into `data/index/<version>/vectors/`, and run `make index` again. It builds the FAISS files and checks the vectors against a local re-embedding. `make ablation` runs the 40 seed queries and writes the tables into `docs/results.md`.

Request parsing. After `make index`, build the word-frequency table that separates drug names from ordinary English words:

```
make lexicon
```

It writes `data/processed/kb/word_df.parquet` from the indexed label text.

Interaction engine. After `make kb`, write the ingredient-level DDInter table, then run the engine on the gold set:

```
make ddi
uv run python scripts/run_ddi_eval.py
```

`make ddi` maps DDInter drug names to knowledge-base ingredients (exact, alias and normalised matches only) and writes `data/processed/kb/ddi_ingredient_pairs.parquet`. `eval/gold_ddi.jsonl` is written by `scripts/make_gold_ddi.py` from raw label text and is not reviewed by a pharmacist.

Condition, allergy and population checks. `eval/gold_ddc.jsonl` is written by `scripts/make_gold_ddc.py` from raw label fields. `uv run python scripts/run_ddc_eval.py` runs the engine on it and writes the tables into `docs/results.md`. The gold set is not reviewed by a pharmacist.

Safety layer. `src/medassist/safety/` holds the emergency triage, the verdict policy, the banned-phrase linter, the input guards and the standard texts. `uv run python scripts/run_safety_eval.py` runs `eval/safety_cases.jsonl` and writes the table into `docs/results.md`. Emergency numbers are in `configs/region.yaml` and have not been checked against an official page yet.

LLM layer and API. The default mode is deterministic: the rule parser reads the message and a template writes the explanation, with no model. To use a local model, install Ollama, pull a model, and set `mode: llm` and `llm_model` in `configs/app.yaml` (or `MEDASSIST_MODE` and `MEDASSIST_LLM_MODEL`). The model only adds names the rules missed and rewrites the explanation text; `src/medassist/llm/verify.py` checks that text and the template replaces it when a check fails. The verdict, flags and evidence always come from the rules. If the model cannot be reached the service starts in deterministic mode and says so in `/health`.

```
make serve
```

starts the API on http://127.0.0.1:8000 (interactive docs at `/docs`): `POST /check`, `POST /ask`, `GET /drug/{ingredient}`, `POST /feedback`, `GET /health`, `GET /version`. `uv run python scripts/benchmark_llm.py --model <name>` compares models on `eval/gold_parse.jsonl` and 30 flagged requests and logs to MLflow.

Interface. `make serve` in one terminal and `make ui` in another, then open http://127.0.0.1:8501. The page calls the API at `http://127.0.0.1:8000` (set `MEDASSIST_API` to change it). The profile and the conversation are kept in the browser session only; "Clear all" empties them and "Export profile" downloads the profile as JSON. An answer shows the verdict and one card per flag with its reason and suggested action; the quotes with their section, dates and links, the explanation, the checked and not-checked lists, the reported events and what was read from the message are in closed sections under it. Streamlit usage statistics are switched off in `.streamlit/config.toml`. The demo steps are in `docs/demo.md`.

Evaluation and gates. `make eval` runs the interaction, condition, safety and retrieval evaluations on the real data, rewrites their tables in `docs/results.md`, logs the numbers to MLflow (`data/mlflow.db`, experiment `medassist-eval`) and then checks them against `eval/thresholds.json`. `make gates` repeats the check on the last run. GitHub Actions runs the lint, the tests and the gates that need no data (`tests/unit/test_ci_gates.py`). `make freshness` compares the label snapshot with the newest openFDA export, `make drift` writes an Evidently report from the request log, and `make feedback` lists thumbs-down ratings as candidate test cases. `docker compose up --build` starts the API and the page; see `docs/deploy.md` for the data setup and the optional Ollama and MLflow services.

Reported events and report triage. `make faers-download` fetches 12 FDA FAERS quarterly files (about 780 MB) into `data/raw/faers/`. `make faers` keeps the latest version of each case, drops deleted cases, writes Parquet tables in `data/processed/faers/`, computes PRR and ROR per ingredient and reaction term with SQL (`GET /signal`, and a "reported events" line in a check that always says reports are not incidence and do not prove causation) and builds the feature table. `make triage` trains a logistic baseline and a LightGBM model on a time-based split, calibrates them, runs a leakage audit and a drift check, saves the champion and challenger in `data/models/triage/`, and logs and registers them in MLflow. `POST /triage` ranks an incoming report; it is off unless `MEDASSIST_PROFESSIONAL=1`, it is not a risk for any person, and the page for it is `app/pages/report_triage.py`. Install the extra with `uv sync --extra signals` (`--all-extras` includes it).

## What it is not

- It does not diagnose, prescribe, or tell anyone to stop, start or change a medicine.
- It does not calculate or adjust doses.
- It cannot see or examine a wound, and it never says that a wound is healing or not infected. A photo only points to questions; the answers decide the advice level.
- It is not clinically validated, approved by any regulator, or a medical device.
- It does not store personal health data by default; profile data stays in the session.
- It does not use paid APIs or paid datasets.

It is an information tool for preparing a conversation with a pharmacist or prescriber.

Injury check. `make injury-pages` saves the NHS "Cuts and grazes" page and the MedlinePlus "Wounds and Injuries" page into `data/raw/injury/<day>/`. `POST /injury` takes a description, answers (`yes`, `no` or `not_sure`) to the 13 warning-sign questions in `configs/injury_signs.yaml` and an optional photo, and returns an advice level: EMERGENCY, URGENT, SEE_CLINICIAN, SELF_CARE (only when every answer is no) or UNABLE_TO_ASSESS (questions still open). Each level comes from the heading the sign sits under on the source page, and the answer quotes that sentence with the source, the copy date and the licence statement. "Not sure" counts like yes. Emergency triage on the description runs first. `GET /injury/questions` lists the questions and the region's numbers. In the interface, a chat message about a wound shows the same check, and a photo is attached with the button in the message box. A photo sent with a message about a wound, with a message that names no medicine, or on its own goes to the injury check; with a question about medicines the answer says that the photo was not checked, and with an emergency message the photo is not sent. The "Injury check" page has the questions and the same message box for a description and a photo; what was sent goes with every later check until it is removed. The interface keeps only the resized copy of the photo that the check uses, without metadata, in the browser session. The photo is resized and re-encoded in memory, checked by `moondream:1.8b` through Ollama (`ollama pull moondream:1.8b`, about 1.7 GB; `vision_model` in `configs/app.yaml`, empty to turn photos off), and never saved or logged; the model can only add notes to questions. On a 4-core CPU a photo takes about 47 seconds (median of 17 photos). `make injury-photos` downloads a small openly licensed photo set from Wikimedia Commons and `make injury-eval` measures the photo pointers on it (about 13 minutes; `uv run python scripts/run_injury_eval.py --photos-saved` rebuilds the table from the saved answers). The NHS terms ask for a refresh every 7 days or a copy date beside the text: the answers always show the date of the newest saved copy that still has every quoted sentence, `make injury-pages` stops with a message when a quoted sentence is no longer on the page, and `make freshness` reports the age of the copy.

French brand names (optional). `make bdpm-download` fetches two small files from the French public medicine database into `data/raw/bdpm/`; `make bdpm` maps each French product's active substances to ingredients of the English label corpus and writes `data/processed/kb/bdpm_brands.parquet`; `make french-eval` scores it on `eval/gold_french.jsonl`. It is off by default; with `MEDASSIST_FRENCH_BRANDS=1` a French brand such as Doliprane is read as its ingredient, and the response says the answer comes from US drug labels, which may differ from the French product information.

MCP server (optional). `make mcp-serve` starts a Model Context Protocol server on standard input and output with four read-only tools: `check_medications` (the same check as `POST /check`, with an optional typed profile), `look_up_drug` (how a name is read, its classes, label page and interaction pairs), `reported_events` (FAERS counts with their caveat) and `check_wound` (the injury check on a description and answers, without a photo). Install the extra with `uv sync --extra mcp` (`--all-extras` includes it). A client is pointed at it with a configuration such as `{"mcpServers": {"medassist": {"command": "uv", "args": ["run", "--directory", "<path to this repository>", "python", "-m", "medassist.mcp_server"]}}}`. The first call loads the indexes and takes longer. The server never writes the text of a request anywhere. `make mcp-bench` starts it as a separate process and compares it with the pipeline on the safety suite messages.
