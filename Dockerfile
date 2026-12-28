# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    PORT=8080

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY prepare_vectors.py server.py docker-entrypoint.sh ./
RUN chmod +x /app/docker-entrypoint.sh && mkdir -p /app/data

# BUILD_VECTORS=1 이면 이미지 빌드 때 vectors.npy(300,000단어 float16 ≈ 172 MiB) + words.txt 를 구워 넣는다.
#   빌드 단계에서 cc.ko.300.vec.gz 를 HTTP 로 스트리밍(상위 300,000단어까지 약 250 MB만 수신)하므로
#   보통 1~2분이면 끝나고 원본 .vec.gz 는 디스크에 남지 않는다(최종 이미지 증가는 ~172 MiB).
# BUILD_VECTORS=0(기본)이면 컨테이너 첫 시작 때 엔트리포인트가 자동으로 한 번 준비한다.
ARG BUILD_VECTORS=0
ARG MAX_WORDS=300000
RUN if [ "$BUILD_VECTORS" = "1" ]; then \
      python prepare_vectors.py --max-words "$MAX_WORDS" --output /app/data/vectors.npy; \
    fi

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/health', timeout=4)"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["sh", "-c", "exec gunicorn -w 1 -b 0.0.0.0:${PORT:-8080} --timeout 60 server:app"]
