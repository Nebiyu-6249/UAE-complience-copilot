#!/usr/bin/env bash
# API container entrypoint: wait for Postgres, ensure the corpus is ingested,
# then serve. Makes a fresh `docker compose up` produce a working system.
set -euo pipefail

export PYTHONPATH=src

echo "[entrypoint] waiting for Postgres ..."
python - <<'PY'
import os, time, psycopg
url = os.environ.get("DATABASE_URL", "postgresql://uae:uae@postgres:5432/uae_copilot")
for attempt in range(60):
    try:
        psycopg.connect(url).close()
        print("[entrypoint] Postgres is up.")
        break
    except Exception as exc:
        time.sleep(1)
else:
    raise SystemExit("[entrypoint] Postgres never became available")
PY

# Ingest only if the chunk store is empty (idempotent restarts).
NEED_INGEST=$(python - <<'PY'
from uae_copilot import db
try:
    print("no" if db.count_chunks() > 0 else "yes")
except Exception:
    print("yes")
PY
)

if [ "$NEED_INGEST" = "yes" ]; then
    echo "[entrypoint] building corpus + ingesting ..."
    python scripts/build_corpus.py
    python scripts/ingest.py
    python scripts/seed_query_log.py || true
else
    echo "[entrypoint] corpus already ingested, skipping."
fi

echo "[entrypoint] starting API ..."
exec uvicorn uae_copilot.api.main:app --host 0.0.0.0 --port 8000
