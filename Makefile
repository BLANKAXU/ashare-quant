PY := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: install test demo ui fixtures verify-research

install:
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev,ingest]"

fixtures:
	$(PY) -m ashare_quant.cli build-fixtures

test:
	$(PY) -m pytest

demo:
	$(PY) -m ashare_quant.cli demo

ui:
	$(PY) -m streamlit run src/ashare_quant/ui/app.py --server.address 127.0.0.1 --server.port 8501

verify-research:
	$(PY) scripts/verification/run_verification.py
