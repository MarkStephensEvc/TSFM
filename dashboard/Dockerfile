# EV sales forecast dashboard: Shiny for Python, served on port 8000 for Azure Container Apps
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Non-root user
RUN useradd -ms /bin/bash appuser

# ── Python deps first, so a code change doesn't reinstall them ──────────────
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
 && python -m pip install -r requirements.txt

# ── Fail the build now if a package the app imports is missing ──────────────
RUN python -c "import shiny, shinywidgets, plotly, pandas, dotenv, azure.identity, azure.storage.blob"

# ── App code (.dockerignore keeps .env, .venv and sample data out) ──────────
COPY app.py config.py utils.py styles.css ./
RUN chown -R appuser:appuser /app
USER appuser

# Settings come from the Container App's environment variables, never a .env file:
# BLOB_ACCOUNT_URL, BLOB_CONTAINER, BLOB_PREFIX, AZURE_CLIENT_ID (the dashboard's managed identity)
EXPOSE 8000
CMD ["python", "-m", "shiny", "run", "--host", "0.0.0.0", "--port", "8000", "app.py"]
