#!/bin/sh
# 히든 워드 유사도 서버 — 컨테이너 엔트리포인트.
# DATA_DIR/vectors.npz 가 없으면 한 번만 만들어 준다.
#   (cc.ko.300.vec.gz 약 4.5 GB 다운로드 → 처리 후 원본 삭제, 임시 디스크 약 5 GB 필요)
# AUTO_DOWNLOAD=0 으로 두면 자동 다운로드를 끄고, /app/data 에 마운트된 vectors.npz 만 사용한다.
set -eu

DATA_DIR="${DATA_DIR:-/app/data}"
VEC_FILE="$DATA_DIR/vectors.npz"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
MAX_WORDS="${MAX_WORDS:-50000}"

if [ ! -f "$VEC_FILE" ]; then
  if [ "$AUTO_DOWNLOAD" = "1" ]; then
    echo "[entrypoint] $VEC_FILE 가 없습니다."
    echo "[entrypoint] 벡터를 준비합니다 — cc.ko.300.vec.gz 약 4.5 GB 다운로드, 임시 디스크 약 5 GB 필요, 보통 5~20분."
    echo "[entrypoint] 이미 받아 둔 vectors.npz 가 있으면 ./data 를 마운트하고 AUTO_DOWNLOAD=0 으로 두세요."
    python /app/prepare_vectors.py --output "$VEC_FILE" --max-words "$MAX_WORDS" --download-dir "$DATA_DIR"
  else
    echo "[entrypoint] 오류: $VEC_FILE 가 없고 AUTO_DOWNLOAD=0 입니다." >&2
    echo "[entrypoint] ./data 에 vectors.npz 를 마운트하거나, 먼저 'python prepare_vectors.py --output $VEC_FILE' 를 실행하세요." >&2
    exit 1
  fi
fi

echo "[entrypoint] 시작: $*"
exec "$@"
