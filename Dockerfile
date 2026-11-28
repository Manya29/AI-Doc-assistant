FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ANONYMIZED_TELEMETRY=False

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY docai/ docai/
COPY eval/ eval/

# Run as a normal user; /app/chroma_db is where the index volume is mounted.
RUN useradd --create-home app && mkdir -p /app/chroma_db /app/data && chown -R app /app/chroma_db
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "docai.api:app", "--host", "0.0.0.0", "--port", "8000"]
