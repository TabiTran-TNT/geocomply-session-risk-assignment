FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY scripts/ scripts/
COPY tests/ tests/
COPY models/model.joblib models/model.joblib
COPY stream_sessions.csv .

CMD ["python", "-m", "scripts.consumer"]
