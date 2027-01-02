# 🐳 히든 워드 — 한국어 단어 유사도 서버 (fastText cc.ko.300)

**히든 워드(Hidden Word)** 미니앱에서 "이 단어가 비밀 단어와 얼마나 비슷한가?" 를 0~100 점으로 계산할 수 있도록 만든, 배포 가능한 가벼운 REST API 서버입니다.

- Meta 의 공식 **fastText 한국어 크롤 벡터 `cc.ko.300`** (300차원, CC-BY-SA 3.0) 에서 **가장 흔한 한글 단어 상위 300,000개**를 HTTP 스트리밍으로 추출해 사용합니다. 명사·고유명사·**형용사**·동사 등 한글 음절로만 된 단어(`^[가-힣]{1,12}$`)는 품사를 가리지 않고 모두 담습니다.
- 벡터는 L2 정규화 후 **`float16`** (단어당 600 B = 300×2)으로 `data/vectors.npy`(**300,000단어 ≈ 172 MiB**)에 저장하고, 서버는 이를 **`mmap_mode='r'` 읽기 전용 매핑**으로 열어 RAM 에 통째로 복사하지 않습니다. 로딩 **1초 미만**, 상주(익명) 메모리 약 **100 MB** 안팎, 전체 단어 스캔(nearest/hint) 순간 최대도 약 **300 MB** 아래 — Render 무료 512 MB 에 여유가 있습니다.
- Flask + NumPy 만 쓰는 단일 파일 서버(`server.py`), gunicorn 1워커로 실행.

---

## 1. 무엇을 해 주는 서버인가

| 엔드포인트 | 용도 |
| --- | --- |
| `GET /health` | 헬스체크 — `{"ok": true, "words": 300000, "dims": 300, "dtype": "float16"}` |
| `GET /api/word/<word>` | 단어가 사전에 있는지, 빈도 순위(1부터)는 몇인지 |
| `GET /api/similarity?a=&b=` | 두 단어의 코사인 유사도와 0~100 게임 점수 (히든 워드의 핵심!) |
| `GET /api/nearest?word=&k=10` | 비밀 단어와 가장 가까운 단어 k개 (힌트·5힌트 자동 공개용) |
| `GET /api/candidates?k=5` | 비밀 단어로 쓸 수 있는 일상 단어를 빈도 상위 구간에서 무작위로 k개 |
| `GET /api/hint?secret=&min=40&max=94&exclude=` | 지정한 점수 구간 안에 실제로 들어오는 벡터 기반 힌트 단어 하나 |

### 데이터 출처와 라이선스

- **cc.ko.300** — fastText 크롤 벡터(Common Crawl + Wikipedia, 한국어, 300차원), `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ko.300.vec.gz`
- 문서: <https://fasttext.cc/docs/en/crawl-vectors.html>
- 라이선스: **CC-BY-SA 3.0** — 이 벡터에서 파생된 `data/vectors.npy` 도 같은 라이선스를 따릅니다. 배포·서비스 시 출처(Meta fastText `cc.ko.300`, CC-BY-SA 3.0)를 표기하세요.
- 이 서버가 만드는 것은 "비슷한 말" 분포 기반 유사도이며, 사전적 동의어 판별과는 다를 수 있습니다(예: 반대말이 같은 문맥에서 자주 쓰여 높게 나올 수 있음 — 게임용 보정 곡선은 아래 참고).

---

## 2. 폴더 구성

| 파일 | 설명 |
| --- | --- |
| `prepare_vectors.py` | `cc.ko.300.vec.gz` 를 HTTP 로 스트리밍(또는 `--input` 로컬 파일) → 상위 N개(기본 300,000) 한글 단어(`^[가-힣]{1,12}$`)만 골라 L2 정규화 → `data/vectors.npy`(float16 memmap) + `data/words.txt` + `data/meta.json` 저장. N개를 채우면 스트림을 닫아 앞부분만 받는다 |
| `server.py` | Flask API 서버 (엔드포인트 6개, CORS, 선택적 `API_KEY`, JSON 오류 처리) |
| `test_server.py` | 합성 미니 벡터(16차원·61단어, 형용사 8개 포함)로 전체 기능을 검증하고, 300,000×300 float16 합성 행렬로 메모리(RSS) 벤치마크까지 돌리는 자체 테스트(큰 다운로드 없음) |
| `requirements.txt` | `flask>=3.0`, `numpy>=1.26`, `gunicorn>=21.2` |
| `Dockerfile` · `docker-entrypoint.sh` | `python:3.11-slim` 컨테이너. 첫 시작 때 벡터가 없으면 자동 준비, `BUILD_VECTORS=1` 이면 빌드 때 구워 넣음 |
| `docker-compose.yml` | `./data:/app/data` 마운트, `8080:8080` 공개 |
| `render.yaml` | Render Blueprint (네이티브 Python 웹 서비스, `healthCheckPath: /health`) |
| `.dockerignore` · `.gitignore` | `data/`, `__pycache__/`, `*.vec.gz` 등 제외 |

---

## 3. 필요한 자원 (정직한 안내)

| 단계 | 디스크 | 메모리 | 시간·네트워크 |
| --- | --- | --- | --- |
| **벡터 준비** (`prepare_vectors.py`, 300,000단어) | 결과 **약 172 MiB** + words.txt 3.5 MB (임시 파일 거의 없음) | 약 100 MB 이하 (memmap 에 바로 쓰기) | 압축 데이터 **약 240 MB** 만 수신 → 보통 **수십 초~1분** (네트워크에 따라) |
| **서버 실행** | `vectors.npy` **약 172 MiB** + `words.txt` | 상주(익명) 약 **80~100 MB** · 페이지 캐시 포함 순간 최대 **약 300 MB** → 512 MB 에 여유 | 로딩 < 1초 (mmap) |
| **Docker 이미지** (`BUILD_VECTORS=0`) | 이미지 약 350 MB 안팎 + 마운트한 `data/` | 컨테이너 ~100–300 MB | 첫 시작 시 벡터 자동 준비(위와 동일) |
| **Docker 이미지** (`BUILD_VECTORS=1`) | 최종 이미지 +약 172 MiB | 동일 | 빌드 시 수십 초~1분 |

> 벡터 준비는 HTTP 스트리밍이라 `cc.ko.300.vec.gz`(4.5 GB) 파일 전체를 디스크에 저장하지 않습니다. 이미 받아 둔 `.vec` / `.vec.gz` 가 있으면 `--input` 으로 넘기면 됩니다(원본은 읽기만 하고 지우지 않음).

---

## 4. 로컬에서 실행하기

### 4-1. 방법 A — Docker Compose (가장 쉬움)

```bash
cd hidden-word-fasttext-server
docker compose up --build
```

- `./data/vectors.npy` + `words.txt` 가 없으면 컨테이너 **첫 시작 때** 엔트리포인트가 자동으로 한 번 만듭니다(로그에 진행 상황이 찍힘, 수십 초~1분).
- 벡터를 **미리** 만들어 컨테이너 시작을 빠르게 하려면:

```bash
python3 -m pip install numpy
python3 prepare_vectors.py --max-words 300000        # → ./data/vectors.npy (약 172 MiB) + words.txt
docker compose up --build
```

- 이미지 빌드 단계에서 벡터까지 구워 넣고 싶으면:

```bash
docker build --build-arg BUILD_VECTORS=1 -t hidden-word-similarity .
docker run --rm -p 8080:8080 hidden-word-similarity
```

### 4-2. 방법 B — 파이썬으로 직접

```bash
cd hidden-word-fasttext-server
python3 -m pip install -r requirements.txt

python3 prepare_vectors.py                 # URL 스트리밍 + 상위 300,000단어 → ./data/vectors.npy
# 이미 받아 둔 파일이 있으면:
# python3 prepare_vectors.py --input /path/to/cc.ko.300.vec.gz

gunicorn -w 1 -b 0.0.0.0:8080 --timeout 60 server:app
# 또는 개발용: python3 server.py
```

### 4-3. `prepare_vectors.py` 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--max-words N` | `300000` | 빈도순 상위 N개 한글 단어만 유지 (도달하면 스트림을 닫고 종료) |
| `--min-words N` | `1000` | 조건에 맞는 단어가 이보다 적으면 오류(exit 2) — 잘못된 파일 방지 |
| `--input PATH` | (없음) | 로컬 `.vec` 또는 `.vec.gz` 사용 (URL 스트리밍 대신) |
| `--url URL` | 공식 cc.ko.300 URL | 다른 fastText 벡터 URL 로 바꿀 때 |
| `--output PATH` | `<이 폴더>/data/vectors.npy` | 결과 벡터 파일 경로 (`words.txt`·`meta.json` 도 같은 폴더에 저장) |
| `--dim N` | `300` | 파일 헤더 차원과 다르면 오류. `0` 이면 헤더 값을 그대로 사용 |
| `--timeout 초` | `60` | URL 연결/읽기 타임아웃 |

출력 예시:

```
[prepare] URL 스트리밍 시작: https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ko.300.vec.gz
[prepare] 헤더: 어휘 2,000,000개, 차원 300
[prepare] 스트리밍 시작: ... (상위 300,000개 한글 단어, ^[가-힣]{1,12}$ — 명사·고유명사·형용사·동사 모두 포함)
[prepare] 완료: 300,000단어 × 300차원 · float16 · L2 정규화 · 171.7 MB → data/vectors.npy (+ words.txt)
[prepare] 확인한 줄 375,453 · 중복 0 · 불량 0 · 처리 시간 10초 · 내려받은 압축 데이터 239.5 MB
[prepare] 노름 확인(샘플): 평균 1.0000, 최소 0.9999, 최대 1.0002
[prepare] --max-words 에 도달해 스트림을 중지했습니다.
```

---

## 5. API 사용법

기본 주소는 `http://localhost:8080` (배포 후에는 `https://<내-서비스>.onrender.com` 등).

### 5-1. 헬스체크

```bash
curl -s http://localhost:8080/health
```
```json
{"ok": true, "words": 300000, "dims": 300, "dtype": "float16"}
```

### 5-2. 단어 존재·순위

```bash
curl -s "http://localhost:8080/api/word/사과"
```
```json
{"ok": true, "word": "사과", "exists": true, "rank": 412}
```
없는 단어면 `{"ok": true, "word": "없는단어", "exists": false, "rank": null}` (HTTP 200).
`rank` 는 빈도순 1부터 시작하는 순위입니다.

### 5-3. 두 단어 유사도 (핵심)

```bash
curl -s -G http://localhost:8080/api/similarity --data-urlencode "a=사과" --data-urlencode "b=바나나"
```
```json
{"ok": true, "a": "사과", "b": "바나나", "cosine": 0.5123, "score": 67, "exists": {"a": true, "b": true}}
```

- 같은 단어면 `cosine: 1.0`, `score: 100`.
- 한쪽이라도 사전에 없으면 HTTP 200 + `"cosine": null, "score": 0` + `"exists"` 와 `"missing"` 으로 알려 줍니다(오류로 처리하지 않음).
- 쿼리 파라미터가 빠지면 HTTP 400 `bad_request`.

### 5-4. 가까운 단어 k개

```bash
curl -s -G http://localhost:8080/api/nearest --data-urlencode "word=사과" --data-urlencode "k=3"
```
```json
{
  "ok": true, "word": "사과", "k": 3,
  "neighbors": [
    {"word": "배",   "cosine": 0.6731, "score": 86, "rank": 1103},
    {"word": "복숭아", "cosine": 0.6215, "score": 81, "rank": 4520},
    {"word": "포도",  "cosine": 0.5988, "score": 78, "rank": 2890}
  ]
}
```

- 자기 자신은 제외, `cosine` 내림차순(동점이면 빈도 순위 순).
- `k` 는 1~200 (기본 10). 사전에 없는 단어는 HTTP 404 `word_not_found`.

### 5-5. 비밀 단어 후보 뽑기

```bash
curl -s "http://localhost:8080/api/candidates?k=5"
```
```json
{
  "ok": true, "k": 5, "pool": 5000, "eligible": 3120,
  "words": ["자전거", "냉장고", "토끼", "무지개", "컴퓨터"],
  "items": [
    {"word": "자전거", "rank": 1204},
    {"word": "냉장고", "rank": 1830},
    {"word": "토끼",   "rank": 2144},
    {"word": "무지개", "rank": 2551},
    {"word": "컴퓨터", "rank": 3120}
  ]
}
```

- 기본은 빈도 상위 **5,000** 단어 안에서 고릅니다(`&pool=10000` 으로 조정, 1~전체단어 수).
- 조사·대명사·활용형·비속어는 간단한 휴리스틱(`EVERYDAY_STOPWORDS`, `EVERYDAY_BLOCKED_SUFFIXES`, `EVERYDAY_BLOCKED_WORDS`)으로 걸러내고, 길이 2~6글자만 후보로 씁니다. `server.py` 위쪽 목록을 고치면 바로 바뀝니다.
- `&exclude=사과,포도` 로 이미 쓴 단어를 뺄 수 있습니다. `k` 는 1~50.

### 5-6. 점수 구간 안의 힌트

```bash
curl -s -G http://localhost:8080/api/hint \
  --data-urlencode "secret=사과" \
  --data-urlencode "min=40" --data-urlencode "max=94" \
  --data-urlencode "exclude=배,복숭아"
```
```json
{
  "ok": true, "secret": "사과", "hint": "딸기",
  "cosine": 0.4832, "score": 63, "rank": 3910,
  "min": 40, "max": 94, "strategy": "random", "candidates": 214,
  "excluded": ["배", "복숭아", "사과"]
}
```

- `secret` 과 실제 벡터 유사도가 **`min`~`max` 점수 구간에 들어가는 단어**를 돌려줍니다. 비밀 단어 자신과 `exclude` 단어는 항상 제외.
- `strategy=random`(기본, 구간 안에서 무작위) · `top`(구간 안 최고점) · `middle`(구간 가운데 점수에 가장 가까움).
- 구간 안에 후보가 없으면 HTTP 404 `no_hint_in_band` 와 함께 `closest_outside_band`(구간 밖에서 가장 가까운 단어)를 알려 줍니다.

### 5-7. 게임 점수 보정 곡선 (cosine → 0~100)

fastText 한국어 단어쌍의 코사인은 대체로 -0.1~0.75 사이에 몰려 있어서, 그대로 100을 곱하면 게임이 너무 짜집니다. 그래서 `server.py` 의 `SCORE_ANCHORS` 로 단조 증가·매끄럽게 매핑합니다:

| cosine | 0.00 | 0.05 | 0.15 | 0.25 | 0.40 | 0.52 | 0.60 | 0.68 | 0.76 | 0.85 | 1.00(같은 단어) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **score** | ~10 | 14 | 28 | 40 | 55 | 68 | 78 | 87 | 94 | 98 | 100 |

- 관련 없는 단어 → **~10–30**
- 같은 주제 단어 → **~50–75**
- 매우 가까운 말(동의어·유의어) → **~80–97**
- 같은 단어 → **100**

실제 `vectors.npy` 로 몇 쌍을 재어 보고 `server.py` 의 `SCORE_ANCHORS` 숫자만 바꾸면 원하는 체감으로 조정할 수 있습니다.

### 5-8. 오류 형식과 상태 코드

모든 오류는 JSON 입니다: `{"ok": false, "error": "<코드>", "message": "<사람이 읽을 설명>"}`

| 상태 | `error` | 언제 |
| --- | --- | --- |
| 400 | `bad_request` | 필수 파라미터 누락·정수가 아님·범위 밖·`min>max` 등 |
| 401 | `unauthorized` | `API_KEY` 가 설정된 서버에 키 없이/틀린 키로 요청 (`WWW-Authenticate: Bearer`) |
| 404 | `not_found` / `word_not_found` / `no_hint_in_band` / `no_candidates` | 없는 주소, 사전에 없는 단어, 힌트 구간에 후보 없음 등 |
| 405 | `method_not_allowed` | GET 전용 주소에 다른 메서드 |
| 503 | `vectors_not_loaded` | `vectors.npy` / `words.txt` 가 없거나 아직 준비 안 됨 (메시지에 해결법 포함) |

### 5-9. API 키 보호 (선택)

`API_KEY` 환경변수를 설정하면 `/health` 를 **제외한 모든 요청**에 키가 필요합니다. 세 가지 방법 중 아무거나:

```bash
curl -H "Authorization: Bearer $API_KEY"  http://localhost:8080/api/word/사과
curl -H "X-API-Key: $API_KEY"             http://localhost:8080/api/word/사과
curl "http://localhost:8080/api/word/사과?key=$API_KEY"
```

- 비교는 `hmac.compare_digest` 로 타이밍 안전하게 합니다.
- `/health` 는 Render·uptime 헬스체크용으로 항상 열려 있습니다.
- **주의**: 브라우저(미니앱 HTML/JS)에서 직접 호출하면 키가 노출됩니다. 키는 미니앱 **백엔드(app.py)가 서버 간 호출**할 때만 쓰고, 브라우저는 백엔드 프록시를 거치게 하세요(7장 참고).

### 5-10. CORS

- `ALLOWED_ORIGINS` 기본값 `*` — 모든 출처 허용 (`Access-Control-Allow-Origin: *`).
- 특정 출처만 허용하려면 쉼표로: `ALLOWED_ORIGINS=https://hidden-word.example.com,https://pickle.example.com`
- `OPTIONS` preflight 는 인증 없이 `204` 로 응답합니다.

### 5-11. OOV 위키백과 요약 보강 (v2.2.0)

- 사전에 정확히 있는 단어(`store.index`)는 **기존 그대로** `method: "exact"`, `approx: false` — 위키백과 API 를 부르지 않고 지연 0ms 입니다.
- 30만 단어 밖의 **OOV 단어에 한해** 한국어 위키백과 요약(description + extract 앞 1~2문장)에서 사전 단어 키워드(2~6글자, 조사·어미·불용어 제거)를 뽑아 상위 10~20개의 벡터를 가중 평균합니다 (`method: "wiki"`, `approx: true`, `parts` 에 핵심 키워드 최대 5개).
- 요청 타임아웃 약 2.0초 · 전체 예산 3.5초, 실패/타임아웃/유효 토큰 부족 시 예외 없이 기존 `subword → syllable → fallback` 로 폴백합니다(fail-open).
- 성공 결과는 메모리 LRU(최대 512개), 실패·미존재는 음수 캐시(TTL 10분)에 보관해 같은 단어 재질의 시 0ms 에 응답합니다.
- `WIKI_FALLBACK` 환경변수: 기본 `"1"`(켬), `"0"`이면 비활성화. `/health` 와 `/` 응답의 `wiki_fallback` 필드로 현재 상태를 확인할 수 있습니다.

---

## 6. 배포하기

### 6-1. Render (Blueprint — `render.yaml` 포함)

1. 이 폴더를 GitHub 저장소 루트(또는 하위 폴더)에 올립니다. `render.yaml` 이 저장소 루트에 있으면 가장 쉽습니다.
2. Render 대시보드 → **New → Blueprint** → 저장소 선택 → `render.yaml` 자동 인식 → **Apply**.
3. 배포가 끝나면 `https://<서비스명>.onrender.com/health` 로 확인:
   ```bash
   curl -s https://hidden-word-similarity.onrender.com/health
   # {"ok": true, "words": 300000, "dims": 300, "dtype": "float16"}
   ```
4. 대시보드 → **Environment** 에서 `API_KEY`(선택, `sync: false`)·`ALLOWED_ORIGINS` 를 바꿀 수 있습니다. 바꾸면 자동 재배포됩니다.

**Render 자원 현실 점검**

- **무료 플랜**: RAM 512 MB, 영구 디스크 없음, 15분 미사용 시 잠들었다가 첫 요청에 깨어납니다(콜드 스타트, 몇 초). 300,000단어 벡터는 float16 172 MiB 를 mmap 으로 열고 16,384행씩만 float32 로 바꿔 계산하므로, 상주(익명) 메모리 ~80 MB · 순간 최대 ~300 MB 로 512 MB 에 여유가 있습니다.
- **빌드**: `buildCommand` 가 `data/vectors.npy` 가 없으면 `cc.ko.300.vec.gz` 를 HTTP 로 **상위 300,000단어까지(약 240 MB)만 스트리밍**해서 `vectors.npy`(약 172 MiB) + `words.txt` 를 만듭니다. 4.5 GB 전체를 받지 않으므로 보통 1~2분이면 끝나고 임시 디스크도 거의 쓰지 않습니다.
  - 더 빠르게 가려면: 로컬에서 만든 `data/vectors.npy` + `words.txt` 를 저장소에 **직접 커밋**해 두세요(약 172 MiB — GitHub 파일 크기 제한 100 MB 때문에 Git LFS 가 필요할 수 있음). `buildCommand` 가 파일이 있으면 스트리밍을 건너뜁니다(`test -f data/vectors.npy || ...`).
  - 또는 Docker 서비스로 배포하고 `BUILD_VECTORS=1` 을 쓰세요(아래).
- 잠든 뒤 깨어날 때마다 `vectors.npy`(172 MiB)를 mmap 으로 다시 여는 데 1초 미만 걸립니다. 첫 전체 스캔(nearest/hint)은 디스크에서 페이지를 읽느라 1~1.5초, 이후에는 0.15~0.2초입니다.
- 수동 설정으로도 가능: **New → Web Service** → 저장소 → Runtime `Python 3.11` → Build Command `pip install -r requirements.txt && (test -f data/vectors.npy || python prepare_vectors.py --max-words 300000 --output data/vectors.npy)` → Start Command `gunicorn -w 1 -b 0.0.0.0:$PORT --timeout 60 server:app` → Health Check Path `/health` → 환경변수 `DATA_DIR=./data`, `ALLOWED_ORIGINS=*` (+ 원하면 `API_KEY`).

### 6-2. Railway (Docker 자동 인식)

1. Railway → **New Project → Deploy from GitHub repo** → 이 폴더가 있는 저장소 선택. Railway 가 `Dockerfile` 을 자동으로 찾습니다.
2. 기본값(`BUILD_VECTORS=0`)이면 **첫 부팅 때** 컨테이너가 벡터를 준비합니다(에페메랄 디스크라 재배포마다 다시 받으므로 비추천).
   - 권장: `Dockerfile` 의 `ARG BUILD_VECTORS=0` 을 `ARG BUILD_VECTORS=1` 로 바꿔 커밋하면 **이미지 빌드 때** 벡터가 구워져 재배포 때도 다시 받지 않습니다. (빌드에 약 240 MB 스트리밍·수십 초~1분)
   - 또는 Railway **Volume** 을 `/app/data` 에 붙이고, 한 번 `python prepare_vectors.py --output /app/data/vectors.npy` 를 실행한 뒤 `AUTO_DOWNLOAD=0` 으로 두는 방법도 있습니다.
3. **Variables**: `DATA_DIR=/app/data`, `ALLOWED_ORIGINS=*`, (선택) `API_KEY`, `LOG_LEVEL=INFO`.
4. **Settings → Networking → Generate Domain** 으로 HTTPS 주소를 받습니다. 헬스체크 경로는 `/health`.
5. 요금제·무료 크레딧은 시점에 따라 달라지니 대시보드에서 확인하세요. RAM 512 MB 면 충분합니다.

### 6-3. Fly.io (Dockerfile + `fly.toml`)

```bash
cd hidden-word-fasttext-server
fly launch --no-deploy          # 앱 이름·리전 선택 → fly.toml 생성
```

`fly.toml` 에 아래를 맞춰 주세요(핵심만):

```toml
[build]
  dockerfile = "Dockerfile"

[build.args]
  BUILD_VECTORS = "1"          # 이미지 빌드 때 벡터 구워 넣기 (약 240 MB 스트리밍, 수십 초~1분)

[http_service]
  internal_port = 8080
  force_https = true
  auto_stop_machines = "stop"
  auto_start_machines = true
  min_machines_running = 0

[[http_service.checks]]
  interval = "30s"
  timeout = "5s"
  grace_period = "10s"
  method = "GET"
  path = "/health"

[[vm]]
  size = "shared-cpu-1x"
  memory = "512mb"
```

```bash
fly deploy
fly status                      # 머신 상태
curl -s https://<앱이름>.fly.dev/health
```

- `BUILD_VECTORS=1` 로 구워 두면 머신이 꺼졌다 켜져도(scale to zero) 다시 받지 않습니다. 이미지 크기는 약 350 MB + 약 172 MiB.
- 비밀 값: `fly secrets set API_KEY=... ALLOWED_ORIGINS=https://...`

---

## 7. 다음 단계 — 배포한 URL 을 **히든 워드** 미니앱에 연결하기

지금 히든 워드는 `mini-apps/hidden-word/index.html` + `app.py` 안의 **오프라인 유사도 엔진**(24개 주제·576개 단어·명시적 연결 951쌍)으로 돌아갑니다. 이 서버를 붙이면 훨씬 넓은 300,000단어 어휘(명사·고유명사·형용사 포함)와 연속적인 0~100 점수를 쓸 수 있습니다.

### 7-1. 연결 방식 두 가지

| 방식 | 언제 | 방법 |
| --- | --- | --- |
| **A. 백엔드 프록시 (권장)** | `API_KEY` 를 쓰거나, 서버 주소를 숨기고 싶을 때 | 미니앱 `app.py` 에 환경변수 `SIMILARITY_API_URL`(예: `https://hidden-word-similarity.onrender.com`) + `SIMILARITY_API_KEY` 를 두고, `app.py` 가 `urllib`/`requests` 로 이 서버를 호출해 `/api/room/guess`·`/api/room/hint` 안에서 사용. 브라우저는 기존 미니앱 API 만 호출 → 키가 절대 노출되지 않음. |
| **B. 브라우저 직접 호출** | 키 없이 공개 서버로 충분할 때 | `index.html` 의 JS 에서 `fetch(`${API_URL}/api/similarity?...`)`. 이 서버는 CORS 를 허용(`ALLOWED_ORIGINS` 에 미니앱 출처만 지정 권장)하므로 바로 됩니다. 단, 공개 서버면 누구나 호출할 수 있음. |

### 7-2. 엔드포인트 매핑 (기존 함수 → 새 API)

| 히든 워드의 기존 기능 | 새 API | 비고 |
| --- | --- | --- |
| `similarity(secret, guess)` → 0~100 | `GET /api/similarity?a=<secret>&b=<guess>` → `score` | `exists` 로 사전 미등록 단어 처리 |
| `closest_unrevealed` / 5힌트 자동 공개 | `GET /api/hint?secret=<secret>&min=40&max=94&exclude=<이미 공개된 힌트들>` | 점수 구간 안의 실제 단어 하나. `strategy=top/middle/random` |
| 비밀 단어 고르기 | `GET /api/candidates?k=5&exclude=<최근 비밀 단어들>` | 일상 단어 후보 |
| 단어 사전 확인 (`resolve_dict`) | `GET /api/word/<word>` → `exists`, `rank` | 필요하면 기존 표준국어대사전 훅과 함께 사용 |
| 가까운 단어 목록(참고·디버그) | `GET /api/nearest?word=<w>&k=10` | |

### 7-3. JS 예시 (방식 B)

```js
const SIM_API = "https://hidden-word-similarity.onrender.com"; // 배포 후 실제 주소로

async function similarityScore(secret, guess) {
  const url = `${SIM_API}/api/similarity?a=${encodeURIComponent(secret)}&b=${encodeURIComponent(guess)}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`similarity API ${res.status}`);
  const data = await res.json();      // { ok, a, b, cosine, score, exists, missing? }
  if (!data.exists.b) return { score: 0, unknown: true }; // 사전에 없는 단어
  return { score: data.score, cosine: data.cosine };
}

async function hintFromApi(secret, revealedHints = [], min = 40, max = 94) {
  const url = `${SIM_API}/api/hint?secret=${encodeURIComponent(secret)}`
            + `&min=${min}&max=${max}&exclude=${encodeURIComponent(revealedHints.join(","))}`;
  const res = await fetch(url);
  if (res.status === 404) return null;  // 그 구간엔 후보 없음 → 구간 넓히기
  const data = await res.json();        // { ok, hint, score, cosine, rank, candidates, ... }
  return data;
}
```

### 7-4. `app.py` 프록시 예시 (방식 A)

```python
import json, os, urllib.parse, urllib.request

SIM_API_URL = os.environ.get("SIMILARITY_API_URL", "").rstrip("/")
SIM_API_KEY = os.environ.get("SIMILARITY_API_KEY", "")

def sim_api_get(path, params):
    """유사도 서버 호출. 실패하면 예외 — 호출부에서 오프라인 엔진으로 폴백하면 안전."""
    if not SIM_API_URL:
        raise RuntimeError("SIMILARITY_API_URL not configured")
    url = f"{SIM_API_URL}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)
    if SIM_API_KEY:
        req.add_header("Authorization", f"Bearer {SIM_API_KEY}")
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))

def remote_similarity(a, b):
    d = sim_api_get("/api/similarity", {"a": a, "b": b})
    if not d.get("exists", {}).get("a") or not d.get("exists", {}).get("b"):
        return None
    return int(d["score"])

def remote_hint(secret, exclude, lo=40, hi=94):
    try:
        d = sim_api_get("/api/hint", {"secret": secret, "min": lo, "max": hi, "exclude": ",".join(exclude)})
        return d["hint"], int(d["score"])
    except Exception:
        return None
```

> 추천 순서: ① 서버 배포 → ② `curl .../health` 확인 → ③ 미니앱 `app.py`/`index.html` 에 위 연결 추가(서버가 죽어 있으면 기존 오프라인 엔진으로 폴백) → ④ 폰에서 실제 플레이 확인 → ⑤ 원하면 `API_KEY`+`ALLOWED_ORIGINS` 로 잠그기.

---

## 8. 테스트

```bash
cd hidden-word-fasttext-server
python3 test_server.py
```

- 큰 다운로드 없이 **합성 미니 벡터(16차원·76단어, 형용사 8개 포함)** 로 `prepare_vectors.py` → `server.py` 전체를 검증합니다(196개 검사, v2.2.0 mock 위키백과 보강 포함). 이어서 **300,000 × 300 float16 합성 파일**을 별도 자식 프로세스로 만들어 서버를 띄우고 `/health`·`similarity`·`nearest`·`hint`·`candidates` 를 호출한 뒤 최대 RSS(VmHWM)를 재는 메모리 벤치마크를 돌립니다(450 MB 미만인지 검사 — 실측 약 297 MB).
- 확인 항목: 헤더/필터/중복/12글자 경계/정규화/**형용사 8개 통과**/**float16 vs float64 코사인 오차 < 0.002**/**mmap_mode='r' 읽기**/**chunked nearest == 전체 행렬 스캔(1 ulp 이내) & API 결과 동일**/`--max-words`/`--min-words`/`--dim`, `/health`(dtype 포함), `/api/word`, `/api/similarity`(같은 단어=100, 대칭성, 범위 0~100, OOV, 400), `/api/nearest`, `/api/candidates`, `/api/hint`(구간 내, exclude, 404 안내, 전략), `API_KEY`(401/200, 3가지 전달법, `/health` 공개), CORS·출처 제한, 404/405, 벡터 없음 503, 예전 vectors.npz 만 있을 때 안내, `SCAN_CHUNK_ROWS` 환경변수, 메모리 벤치마크.
- 실제 데이터로는: `python3 prepare_vectors.py --max-words 5000` (빠른 확인용) 후 `python3 server.py` 를 띄워 아래 curl 로 눈으로 확인하세요.

```bash
python3 prepare_vectors.py --max-words 5000
python3 server.py &
curl -s http://localhost:8080/health
curl -s -G http://localhost:8080/api/similarity --data-urlencode "a=사과" --data-urlencode "b=바나나"
curl -s -G http://localhost:8080/api/nearest --data-urlencode "word=사과" --data-urlencode "k=5"
curl -s "http://localhost:8080/api/candidates?k=5"
curl -s -G http://localhost:8080/api/hint --data-urlencode "secret=사과" --data-urlencode "min=40" --data-urlencode "max=94"
```

---

## 9. 문제 해결

| 증상 | 원인·해결 |
| --- | --- |
| `/health` 가 503 `vectors_not_loaded` | `data/vectors.npy` / `words.txt` 가 없습니다(예전 `vectors.npz` 형식은 더 이상 읽지 않음). `prepare_vectors.py` 실행 또는 `./data` 마운트. 메시지에 경로와 해결법이 찍힙니다. |
| 스트리밍이 중간에 끊김 | 다시 실행하면 처음부터 다시 받습니다(앞부분 240 MB 라 금방 끝남). 사내망 등에서 막히면 `--url` 을 미러로 바꾸거나 `--input` 으로 받아 둔 파일을 주세요. |
| `--dim` 불일치 오류 | `cc.ko.300` 은 300차원입니다. 다른 벡터 파일이면 `--dim 0` 으로 헤더 값을 쓰게 하세요. |
| 메모리 부족(OOM, 512 MB 미만) | 300,000단어 기준 상주(익명) ~80 MB + mmap 페이지 캐시(~190 MB, 압박 시 회수됨) → 순간 최대 약 300 MB 입니다. 512 MB 권장. 워커는 반드시 **1개**(-w 1)로 두세요 — 워커마다 스캔 버퍼(19 MiB)와 단어 인덱스를 따로 가집니다. `SCAN_CHUNK_ROWS` 를 줄이면 순간 메모리를 더 낮출 수 있습니다(기본 16384). |
| 첫 요청이 느림 | 서버(무료 Render 등)가 잠들었다가 깨어나는 중이거나 벡터 첫 로딩(1초 미만)입니다. 몇 초 뒤 다시 호출하세요. |
| 사전에 단어가 없다고 나옴(OOV) | 상위 300,000단어 밖이거나, 한글 음절만으로 되지 않은 단어(영문·숫자·기호·띄어쓰기 포함, 13글자 이상)입니다. v2.2.0 부터는 OOV 도 위키백과 요약 보강(`method: "wiki"`) → `subword` → `syllable` → `fallback` 순으로 점수가 나옵니다. 비밀 단어는 `/api/candidates` 로 고르거나 미니앱의 검증된 명사 목록을 쓰는 것이 안전합니다. |
| CORS 오류(브라우저) | `ALLOWED_ORIGINS` 에 미니앱을 여는 출처(스킴+호스트)를 추가하세요. 기본 `*` 이면 문제 없습니다. |
| 점수가 너무 짜다/후하다 | `server.py` 의 `SCORE_ANCHORS` 표만 조정하면 됩니다(5-7 참고). |
| Docker 이미지에 벡터가 안 보임 | `.dockerignore` 에 `data/` 가 있습니다. 마운트(`-v ./data:/app/data`)하거나 `BUILD_VECTORS=1` 로 빌드하세요. |

---

## 10. 라이선스·출처 표기

- 벡터: **Meta fastText** 크롤 벡터 `cc.ko.300` — <https://fasttext.cc/docs/en/crawl-vectors.html> — **CC-BY-SA 3.0**
- 이 서버 코드(`prepare_vectors.py`, `server.py`)는 자유롭게 수정·배포할 수 있으며, `data/vectors.npy` 는 위 CC-BY-SA 3.0 을 따릅니다. 서비스 화면이나 문서에 "한국어 단어 벡터: Meta fastText cc.ko.300 (CC-BY-SA 3.0)" 문구를 남겨 주세요.
