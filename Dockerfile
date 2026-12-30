FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 impactsense
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY *.py *.svg snapshot.json countries.txt ./
COPY .streamlit/config.toml .streamlit/
COPY models/data_preprocessing_pipeline.py models/data_preprocessing_pipeline.pkl.gz models/lgb_damage_model.pkl models/shaking_v2.* models/
COPY training_usgs/2025.csv training_usgs/
USER impactsense
EXPOSE 8501
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python","-c","from urllib.request import urlopen; assert urlopen('http://127.0.0.1:8501/_stcore/health',timeout=4).read().strip()==b'ok'"]
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--server.fileWatcherType=none"]
