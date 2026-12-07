FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Same model file the browser version uses (downloaded at build time, not at startup)
ENV POSE_MODEL_PATH=/app/models/pose_landmarker_heavy.task
RUN mkdir -p /app/models && python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task', '/app/models/pose_landmarker_heavy.task')"

COPY app.py demo_server.py ./
COPY vercel-web ./vercel-web

ENV PORT=7860
ENV HOME=/tmp
ENV MPLCONFIGDIR=/tmp
EXPOSE 7860

CMD ["sh", "-c", "gunicorn demo_server:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 2 --timeout 120"]
