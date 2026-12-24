# Running and hosting MedAssist

## Local, without Docker

```
make setup
make serve        # API on http://127.0.0.1:8000
make ui           # page on http://127.0.0.1:8501
```

The data folder has to exist first (README, "Install and run"): label and DDInter downloads, `make ingest`, `make kb`, `make index`, `make ddi`, `make lexicon`. None of it is in the repository.

## Docker

```
docker compose up --build
```

starts the API (port 8000) and the page (port 8501), both bound to 127.0.0.1. The API reads the `data/` folder of the host, mounted at `/app/data`, so the data steps above must have been run on the host first; the images hold code and configuration only. The serving images install the core dependencies only (no torch, no FAISS), so they are much smaller than a full development environment.

Optional services, off by default:

- `docker compose --profile llm up` adds Ollama. Pull the model once with `docker compose exec ollama ollama pull qwen2.5:3b`, then start with `MEDASSIST_MODE=llm MEDASSIST_LLM_MODEL=qwen2.5:3b`. The Ollama image and the model are each a download of about 2 GB. The API falls back to deterministic mode, and says so at `/health`, when the model cannot be reached. With this profile running, `docker compose exec ollama ollama pull moondream:1.8b` (about 1.7 GB) turns on the photo pointers of the injury check in any mode; without it, a photo is reported as not checked and the answers alone decide the level.
- `docker compose --profile tracking up` adds an MLflow server on `data/mlflow.db`, the file `make eval` writes to.

The compose file has been validated with `docker compose config`. The images were not built or started on the machine this was written on (Docker Desktop was not running), so a first run is the test.

## Checks that run regularly

| What | Command | Where |
|---|---|---|
| Lint, tests, quality gates that need no data | `uv run pytest` | every push (GitHub Actions `ci`) |
| All evaluation tables and gates on the real data | `make eval` | on a machine that has the data |
| Gates alone, on the last `make eval` run | `make gates` | same |
| Label snapshot against the newest openFDA export | `make freshness` | by hand, and weekly in Actions (export date only) |
| Drift report on the request log | `make drift` | by hand; needs `data/logs/requests.jsonl` |
| Thumbs-down ratings as candidate test cases | `make feedback` | by hand |

The full-data gates cannot run in GitHub Actions because the data is not in the repository and is not redistributed. The `ci` gates cover what can be checked without it: emergency recall on the curated list, false alarms, banned phrases in every fixed text, input guards, and a retrieval check on a small synthetic index. Thresholds are in `eval/thresholds.json`; they were recorded from a measured run and are changed only on purpose.

`make drift` runs Evidently in a separate temporary environment because Evidently does not import with the pandas version the project uses.

## Free hosting

- Local first. Nothing leaves the machine except the weekly freshness call to api.fda.gov and, when you run the data steps, the downloads named in ATTRIBUTION.md.
- Streamlit Community Cloud can host the page from a public GitHub repository for free. It cannot hold the data folder, so it would need either a reachable API or a demo build with deterministic mode and a tiny synthetic data set. The page would then show the "service did not answer" message unless the API is up. Apps there go to sleep after a period without visitors and take a moment to wake. Nothing about this was set up or tested here.
- Do not put real health information into a hosted demo. Use made-up profiles.
- Ollama needs a local machine with roughly 2.5 GB free for the model used here; free hosting tiers do not provide that.
