FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY results/musique-full-dev-600.json results/musique-upgrade.json results/document-audit.json results/document-adaptive.json results/document-iterative.json results/*-reviewed-summary.json ./results/
# Optional semantic model: mount cache/minilm or install locally using python -m src.semantic.
COPY results/links/summary.json ./results/links/
COPY results/transfer/summary.json ./results/transfer/
COPY pipeline.py api.py ./

RUN useradd --create-home appuser \
    && mkdir -p /app/output/api_index \
    && chown -R appuser:appuser /app/output

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
