# syntax=docker/dockerfile:1

# ---- Stage 1: build (dependencias + artefactos del modelo) ----
FROM python:3.14-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Solo para empezar: el modelo viaja dentro de la imagen.
# mlflow.db y mlruns guardan rutas absolutas del host; las reescribimos a /app.
WORKDIR /app
COPY mlflow.db ./mlflow.db
COPY mlruns ./mlruns
RUN python - <<'PY'
import sqlite3
con = sqlite3.connect("mlflow.db")
for table, col in [("logged_models", "artifact_location"),
                   ("model_versions", "storage_location"),
                   ("runs", "artifact_uri"),
                   ("experiments", "artifact_location")]:
    con.execute(
        f"UPDATE {table} SET {col} = '/app/mlruns/' || substr({col}, instr({col}, '/mlruns/') + 8) "
        f"WHERE {col} LIKE '%/mlruns/%'"
    )
con.commit()
con.close()
PY

# ---- Stage 2: runtime (sin compiladores, sin root) ----
FROM python:3.14-slim AS runtime

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --system --gid 10001 app \
 && useradd  --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --from=builder --chown=app:app /app/mlflow.db /app/mlflow.db
COPY --from=builder --chown=app:app /app/mlruns /app/mlruns
COPY --chown=app:app serve.py .

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).status == 200 else 1)"]

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
