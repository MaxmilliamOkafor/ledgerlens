# syntax=docker/dockerfile:1
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ledgerlens ./ledgerlens
COPY app ./app
COPY MODEL_CARD.md ./MODEL_CARD.md
EXPOSE 8000 8501
CMD ["uvicorn", "ledgerlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
