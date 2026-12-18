FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install "minio>=7.2.0" pyyaml

WORKDIR /app

COPY test_minio.py /app/test_minio.py
COPY update_model.py /app/update_model.py

CMD ["python", "/app/test_minio.py"]