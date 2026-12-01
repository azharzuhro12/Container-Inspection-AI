FROM python:3.11-slim

WORKDIR /app

# System libraries required by OpenCV & FFmpeg (H.264 video encoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY configs/ ./configs/
COPY data/ ./data/
COPY src/ ./src/
COPY weights/ ./weights/
COPY app.py run_opencv.py ./

EXPOSE 8000 8501

# Default: run production FastAPI TOS/GOS REST API
# Override command for Streamlit UI: streamlit run app.py --server.port=8501 --server.address=0.0.0.0
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

