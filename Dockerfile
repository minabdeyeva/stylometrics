# Stylometrics API + CLI image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STYLOMETRICS_LOG_LEVEL=INFO \
    STYLOMETRICS_NLTK_DATA=/app/data/nltk_data \
    STYLOMETRICS_MAX_TEXT_CHARS=200000

WORKDIR /app

# Install the project (and its runtime dependencies), then fetch the two
# external NLP artifacts that are not part of the repository.
COPY pyproject.toml README.md RULES.md Start.py ./
COPY src ./src
COPY data/input ./data/input
RUN pip install --no-cache-dir . \
    && mkdir -p /app/data/nltk_data \
    && python -m spacy download en_core_web_sm \
    && python -c "import nltk; nltk.download('wordnet', download_dir='/app/data/nltk_data'); nltk.download('omw-1.4', download_dir='/app/data/nltk_data')" \
    && useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ping', timeout=2)"

CMD ["uvicorn", "stylometrics.api:app", "--host", "0.0.0.0", "--port", "8000"]
