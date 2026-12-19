.PHONY: setup lint test ci ingest kb index lexicon ddi serve ui ablation precommit-check clean

setup:
	uv sync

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

precommit-check:
	uv run python scripts/precommit_check.py

clean:
	rm -rf .pytest_cache .ruff_cache
