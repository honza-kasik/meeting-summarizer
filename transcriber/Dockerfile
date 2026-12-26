FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip

COPY requirements-core.txt requirements-transcriber.txt ./
RUN pip install --no-cache-dir -r requirements-transcriber.txt

COPY transcriber/transcribe.py .

CMD ["python", "transcribe.py"]
