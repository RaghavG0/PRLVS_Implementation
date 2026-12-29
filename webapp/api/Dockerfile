# Stage 1: fetch BVLC GoogLeNet from the ONNX model zoo and cut it at pool5 (needs the onnx package only here)
FROM python:3.13-slim AS model
RUN pip install --no-cache-dir onnx==1.24.0
WORKDIR /build
COPY scripts/fetch_googlenet.py .
RUN python fetch_googlenet.py /build/googlenet_pool5.onnx

# Stage 2: the service
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY model/prlvs_baseline_all.npz ./model/
COPY --from=model /build/googlenet_pool5.onnx ./model/
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
EXPOSE 10000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
