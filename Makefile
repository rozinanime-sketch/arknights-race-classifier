.PHONY: install run api ui dev test integration lint format smoke users-list

install:
	python -m pip install -r requirements-dev.txt

run:
	python run.py

api:
	python -m app

ui:
	python ui/app.py

dev:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload --no-access-log

test:
	python -m pytest

integration:
	RUN_MODEL_INTEGRATION=1 python -m pytest -m integration -v

lint:
	python -m ruff check .

format:
	python -m ruff format .

smoke:
	python scripts/smoke_test.py --username "$${AUTH_USERNAME:-student}" --password "$${AUTH_PASSWORD:-change-me}"

users-list:
	python scripts/manage_users.py list
