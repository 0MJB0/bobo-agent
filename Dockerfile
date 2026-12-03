FROM python:3.11-slim

# Tesseract for the OCR tool
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Public deployment: no code execution, no retriever (no embedding model / Supabase needed)
ENV PUBLIC_DEMO=true \
    USE_RETRIEVER=false \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONUNBUFFERED=1

RUN useradd --create-home bobo
USER bobo

CMD ["python", "app.py"]
