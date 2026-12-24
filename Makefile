.PHONY: injury-pages injury-photos injury-eval mcp-serve mcp-bench bdpm-download bdpm french-eval faers-download faers triage drift-triage ner-compare setup lint test ci ingest kb index lexicon ddi serve ui ablation eval gates drift freshness feedback precommit-check clean

setup:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -q

ci: lint test

LABELS = $(shell ls -d data/raw/openfda_label/* 2>/dev/null | sort | tail -1)
DDINTER = $(shell ls -d data/raw/ddinter/* 2>/dev/null | sort | tail -1)

ingest:
	uv run python -m medassist.ingest.build_tables $(LABELS)
	uv run python -m medassist.ingest.load data/interim/labels/$(notdir $(LABELS)) $(DDINTER)

kb:
	uv run python scripts/build_kb.py --reuse-fallback

index:
	uv run python scripts/build_index.py

lexicon:
	uv run python scripts/build_lexicon.py

ddi:
	uv run python scripts/build_ddi.py

serve:
	uv run uvicorn medassist.api.app:app_factory --factory --host 127.0.0.1 --port 8000

ui:
	uv run streamlit run app/streamlit_app.py

ablation:
	uv run python scripts/run_ablation.py $(shell ls -t data/index | head -1)

eval:
	uv run python scripts/run_ddi_eval.py
	uv run python scripts/run_ddc_eval.py
	uv run python scripts/run_safety_eval.py
	uv run python scripts/run_injury_eval.py
	uv run python scripts/run_ablation.py $(shell ls -t data/index | head -1)
	uv run python scripts/run_eval.py
	uv run python scripts/check_gates.py

gates:
	uv run python scripts/check_gates.py

drift:
	uv run --no-project --isolated --with evidently --with "pandas<3" python scripts/drift_report.py

faers-download:
	uv run python -m medassist.ingest.faers

faers:
	uv run python scripts/build_faers.py

triage:
	uv run python scripts/train_triage.py

injury-pages:
	uv run python -m medassist.ingest.injury_pages

injury-photos:
	uv run python scripts/fetch_injury_photos.py

injury-eval:
	uv run python scripts/run_injury_eval.py --photos

mcp-serve:
	uv run python -m medassist.mcp_server

mcp-bench:
	uv run python scripts/mcp_bench.py

bdpm-download:
	uv run python -m medassist.ingest.bdpm

bdpm:
	uv run python scripts/build_bdpm.py

french-eval:
	uv run python scripts/eval_french.py

ner-compare:
	uv run python scripts/ner_compare.py

drift-triage:
	uv run --no-project --isolated --with evidently --with "pandas<3" --with pyarrow python scripts/drift_triage.py

freshness:
	uv run python scripts/check_freshness.py

feedback:
	uv run python scripts/export_feedback.py

precommit-check:
	uv run python scripts/precommit_check.py

clean:
	rm -rf .pytest_cache .ruff_cache
