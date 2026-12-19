FROM python:3.12-slim

# ffmpeg decodes uploaded browser/compressed audio to PCM (app/audio.py).
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# CPU-only torch first: the default PyPI wheels pull multi-GB CUDA deps we
# never use (inference runs on CPU). `==2.9.1` still matches `2.9.1+cpu`,
# so the requirements install below skips reinstalling them.
RUN pip install --no-cache-dir \
    torch==2.9.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# Railway injects PORT; fall back to 8000 for local docker runs.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --ws-ping-interval 20 --ws-ping-timeout 60"]
