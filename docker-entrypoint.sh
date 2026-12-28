#!/bin/sh
# 히든 워드 유사도 서버 — 컨테이너 엔트리포인트.
# DATA_DIR/vectors.npy(300,000단어 ≈ 172 MiB) 와 words.txt 가 없으면 한 번만 만들어 준다.
#   (prepare_vectors.py 가 cc.ko.300.vec.gz 를 HTTP 로 스트리밍하며 상위 MAX_WORDS 단어까지
#    약 250 MB 만 받고 멈춘다 — 보통 1~2분, 임시 디스크 거의 없음)
# AUTO_DOWNLOAD=0 으로 두면 자동 생성을 끄고, /app/data 에 마운트된 vectors.npy 만 사용한다.
set -eu

DATA_DIR="${DATA_DIR:-/app/data}"
VEC_FILE="$DATA_DIR/vectors.npy"
WORDS_FILE="$DATA_DIR/words.txt"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
MAX_WORDS="${MAX_WORDS:-300000}"

if [ ! -f "$VEC_FILE" ] || [ ! -f "$WORDS_FILE" ]; then
  if [ "$AUTO_DOWNLOAD" = "1" ]; then
    if [ -f "$DATA_DIR/vectors.npz" ] && [ ! -f "$VEC_FILE" ]; then
      echo "[entrypoint] 예전 vectors.npz 형식이 있습니다 — 새 형식(vectors.npy + words.txt)으로 다시 만듭니다."
    else
      echo "[entrypoint] $VEC_FILE 또는 $WORDS_FILE 가 없습니다."
    fi
    echo "[entrypoint] 벡터를 준비합니다 — 상위 ${MAX_WORDS}단어까지 URL 스트리밍(약 250 MB 수신), 보통 1~2분."
    echo "[entrypoint] 이미 만들어 둔 vectors.npy + words.txt 가 있으면 ./data 를 마운트하고 AUTO_DOWNLOAD=0 으로 두세요."
    python /app/prepare_vectors.py --output "$VEC_FILE" --max-words "$MAX_WORDS"
  else
    echo "[entrypoint] 오류: $VEC_FILE 또는 $WORDS_FILE 가 없고 AUTO_DOWNLOAD=0 입니다." >&2
    echo "[entrypoint] ./data 에 vectors.npy + words.txt 를 마운트하거나, 먼저 'python prepare_vectors.py --output $VEC_FILE' 를 실행하세요." >&2
    exit 1
  fi
fi

echo "[entrypoint] 시작: $*"
exec "$@"
