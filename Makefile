PY ?= python
export PYTHONPATH := src

.PHONY: setup data index test eval-parser eval-retrieval eval-agent eval api ui check-questions

setup:            ## install dependencies (CPU torch)
	pip install --index-url https://download.pytorch.org/whl/cpu torch
	pip install -r requirements.txt

data:             ## download (checksum-verified) and build the processed tables
	$(PY) -m glowguide.pipeline.download
	$(PY) -m glowguide.pipeline.build

index:            ## embed products, reviews and ingredient facts (~25 min on a 4-core CPU)
	$(PY) -m glowguide.retrieval.index

test:             ## unit tests (no models or data needed)
	$(PY) -m pytest -q tests

eval-parser:
	$(PY) eval/parser_eval.py

eval-retrieval:
	$(PY) eval/run_retrieval.py --split all

eval-agent:       ## full agent on every question (needs Ollama; ~1.5 h on CPU)
	$(PY) eval/run_agent.py --split all

eval: eval-parser eval-retrieval eval-agent
	$(PY) eval/make_figures.py

api:
	uvicorn glowguide.api:app --port 8000

ui:
	streamlit run app/streamlit_app.py

check-questions:  ## every gold set non-empty (needs data)
	$(PY) eval/check_questions.py
