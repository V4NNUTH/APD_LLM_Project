# ---- Model service: TinyGPT served over HTTP ----
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# 1. Install dependencies first (this layer is cached until requirements.txt changes).
#    The CPU-only build of PyTorch is much smaller than the default GPU build.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# 2. Copy the code and the trained weights.
COPY gpt.py inference.py server.py train.py ./
COPY weights/ ./weights/

EXPOSE 8001
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001"]
