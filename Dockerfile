# Calipers: build, verify, evaluate and certify synthetic ECG measurement tasks.
#   docker build -t calipers .
#   docker run --rm calipers rebuild --set final            # reproduces tasks/final (pixel/byte identical)
#   docker run --rm -e GEMINI_API_KEY -v "$PWD/results:/app/results" calipers eval ...
# API keys enter only as environment variables. Never bake a .env into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OLLAMA_HOST=http://host.docker.internal:11434

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY calipers ./calipers
COPY tests ./tests
COPY tasks ./tasks
RUN pip install --no-deps -e .

ENTRYPOINT ["calipers"]
CMD ["--help"]
