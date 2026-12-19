FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt confluent-kafka
COPY src ./src
COPY artifacts ./artifacts
ENV PYTHONPATH=/app/src
CMD ["uvicorn", "fraud.api:app", "--host", "0.0.0.0", "--port", "8000"]
