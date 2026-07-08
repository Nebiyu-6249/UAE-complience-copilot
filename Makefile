.PHONY: help install corpus ingest eval test seed api frontend up down fmt clean

export PYTHONPATH := src
DATABASE_URL ?= postgresql://uae:uae@localhost:5432/uae_copilot

help:
	@echo "UAE Compliance Copilot — targets:"
	@echo "  make install    Install Python dependencies"
	@echo "  make corpus     Generate the corpus PDFs (reconstructed reference docs)"
	@echo "  make ingest     Build corpus + parse/chunk/embed into pgvector"
	@echo "  make eval       Run the evaluation harness -> eval/results/report.md"
	@echo "  make test       Run the pytest suite"
	@echo "  make seed       Seed the query log for the admin dashboard"
	@echo "  make api        Run the FastAPI server (localhost:8000)"
	@echo "  make frontend   Run the Next.js dev server (localhost:3000)"
	@echo "  make up / down  Start / stop the full stack with docker compose"

install:
	pip install -r requirements.txt

corpus:
	python scripts/build_corpus.py

ingest: corpus
	python scripts/ingest.py

eval:
	python eval/run_eval.py

test:
	pytest -q

seed:
	python scripts/seed_query_log.py

api:
	uvicorn uae_copilot.api.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	cd frontend && npm run dev

up:
	docker compose up --build -d

down:
	docker compose down

clean:
	rm -f data/index/*.joblib data/corpus/*.pdf data/corpus/manifest.json
	rm -f eval/results/results.json
