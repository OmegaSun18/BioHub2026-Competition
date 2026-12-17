FROM cgr.dev/chainguard/minio:latest AS minio-bin

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY --from=minio-bin /usr/bin/minio /usr/local/bin/minio

RUN pip install "minio>=7.2.0" pyyaml

RUN groupadd -g 65532 minio \
    && useradd -u 65532 -g 65532 -m -s /bin/sh minio \
    && mkdir -p /app /data \
    && chown -R 65532:65532 /app /data

WORKDIR /app

COPY load_models.py /app/load_models.py
COPY tracker_v4_config.json /app/tracker_v4_config.json
COPY entrypoint.sh /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh \
    && chown -R 65532:65532 /app

USER 65532:65532

EXPOSE 9000 9001

ENTRYPOINT ["/app/entrypoint.sh"]