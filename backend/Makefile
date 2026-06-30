PY=python
PIP=python -m pip
VENV_DIR=.venv
ACTIVATE=. $(VENV_DIR)/Scripts/activate || . $(VENV_DIR)/bin/activate

.PHONY: venv install lock lint typecheck test run api precommit fmt clean

venv:
	$(PY) -m venv $(VENV_DIR)

install: venv
	$(ACTIVATE); $(PIP) install --upgrade pip
	$(ACTIVATE); $(PIP) install -r requirements.txt
	$(ACTIVATE); $(PIP) install pre-commit

lock:
	# Optional: use pip-tools if available
	-$(ACTIVATE); $(PIP) install pip-tools && pip-compile --upgrade --resolver=backtracking -o requirements.lock requirements.txt

precommit:
	$(ACTIVATE); pre-commit install

lint:
	$(ACTIVATE); ruff check .
	$(ACTIVATE); black --check .

fmt:
	$(ACTIVATE); black .
	$(ACTIVATE); ruff check --fix .

typecheck:
	$(ACTIVATE); mypy .

test:
	$(ACTIVATE); pytest -q

run:
	$(ACTIVATE); uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000

clean:
	rm -rf __pycache__ .mypy_cache .ruff_cache .pytest_cache .coverage dist build *.egg-info

