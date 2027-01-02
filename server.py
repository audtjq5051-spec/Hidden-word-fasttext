#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""히든 워드 — 한국어 단어 유사도 API 서버 (Meta fastText cc.ko.300).

data/vectors.npy (prepare_vectors.py 가 만든 float16 L2 정규화 벡터, 최대 30만 단어)와
data/words.txt 를 읽어 단어/유사도/가까운 단어/후보/힌트 API 를 제공한다.
벡터 행렬은 RAM 에 복사하지 않고 mmap_mode='r' 로 열어 OS 페이지 캐시에 맡기고,
전체 단어 스캔(nearest/hint)은 chunk 단위로 float32 로 바꿔 계산하므로
Render 무료 플랜(512 MB)에서도 30만 단어가 여유 있게 돈다.

v2.2.0 — 사전에 없는 단어(OOV)도 항상 점수가 나온다.
  · 사전 등재 단어는 기존 float16 행을 그대로 쓴다 (approx false, method "exact").
    (정확 일치 단어는 위키백과 API 를 절대 부르지 않는다 — 지연 0ms 유지.)
  · OOV 는 resolve_word_vector() 가 필요한 행만 읽어 벡터를 만든다.
      ① (v2.2.0) 한국어 위키백과 요약(description + extract 앞 1~2문장)에서
         사전에 있는 핵심 단어 10~20개의 벡터를 가중 평균 → method "wiki" (parts 최대 5개)
         · 실패·타임아웃·유효 토큰 부족 시 예외 없이 아래 ②③④ 로 폴백(fail-open)
         · 결과는 메모리 LRU(최대 512개), 실패/미존재는 음수 캐시(TTL 10분)에 보관
      ② 사전에 있는 최대 부분문자열(2글자+) 조합 → method "subword" (parts 표시)
      ③ 2글자+ 조각이 없으면 사전에 있는 한 글자(음절) 평균 → method "syllable"
      ④ 아무 조각도 없으면 자모/문자 바이그램 기반 결정적 폴백 점수 → method "fallback"
    (①②③은 L2 정규화한 float32 벡터로 코사인 계산, ④는 cosine null + 5~20점대 일관 점수.)

환경변수:
    DATA_DIR         vectors.npy · words.txt 가 있는 폴더 (기본 ./data)
    PORT             직접 실행 시 포트 (기본 8080, gunicorn 은 -b 로 받음)
    API_KEY          설정하면 /health 를 제외한 모든 요청에 키 필요
                     (Authorization: Bearer <key> · X-API-Key: <key> · ?key=<key>)
    ALLOWED_ORIGINS  CORS 허용 출처. 기본 "*" (전체 허용) 또는 쉼표로 구분한 목록
                     예: "https://hidden-word.example.com,https://pickle.example.com"
    LOG_LEVEL        로그 수준 (기본 INFO)
    SCAN_CHUNK_ROWS  전체 단어 스캔 시 한 번에 float32 로 바꾸는 행 수 (기본 16384)
    WIKI_FALLBACK    OOV 위키백과 요약 보강 사용 여부 (기본 "1", "0"이면 비활성화)

직접 실행:
    python3 server.py
프로덕션:
    gunicorn -w 1 -b 0.0.0.0:8080 --timeout 60 server:app
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import random
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

__version__ = "2.2.0"
SERVICE_NAME = "hidden-word-similarity"
OOV_FALLBACK = True
VECTORS_FILENAME = "vectors.npy"
WORDS_FILENAME = "words.txt"
DEFAULT_SCAN_CHUNK_ROWS = 16384

logger = logging.getLogger(SERVICE_NAME)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

# ---------------------------------------------------------------------------
# 코사인 유사도 → 0..100 "게임 점수" 보정 곡선
# ---------------------------------------------------------------------------
# fastText cc.ko.300 한국어 단어쌍의 코사인은 대체로 -0.1 ~ 0.75 범위에 온다.
# 아래 앵커(cosine, score) 사이를 선형 보간해서 단조 증가하고 매끄럽게 0..100 으로 매핑한다.
#   · 관련 없는 단어  ~ 10–30
#   · 같은 주제       ~ 50–75
#   · 매우 가까운 말  ~ 80–97
#   · 같은 단어(또는 완전 동일 벡터) = 100
# 실제 데이터로 보고 싶으면 이 목록만 고치면 된다.
SCORE_ANCHORS: list[tuple[float, float]] = [
    (-0.35, 0),
    (-0.20, 0),
    (-0.05, 4),
    (0.05, 14),
    (0.15, 28),
    (0.25, 40),
    (0.40, 55),
    (0.52, 68),
    (0.60, 78),
    (0.68, 87),
    (0.76, 94),
    (0.85, 98),
    (1.00, 100),
]
_SCORE_X = np.array([p[0] for p in SCORE_ANCHORS], dtype=np.float64)
_SCORE_Y = np.array([p[1] for p in SCORE_ANCHORS], dtype=np.float64)

# ---------------------------------------------------------------------------
# /api/candidates 용 "일상 단어" 필터
# ---------------------------------------------------------------------------
# 빈도 상위 구간에는 조사·대명사·활용형이 많아서 비밀 단어 후보로 쓰기엔 부적절하다.
# 완벽한 형태소 분석 대신, 흔한 기능어 목록 + 어미 규칙으로 걸러낸다. 필요하면 자유롭게 수정.
EVERYDAY_MIN_LEN = 2
EVERYDAY_MAX_LEN = 6

EVERYDAY_STOPWORDS: set[str] = {
    # 대명사·지시어
    "나", "너", "저", "우리", "저희", "너희", "그녀", "그들", "이것", "그것", "저것",
    "여기", "거기", "저기", "누구", "무엇", "어디", "언제", "어느", "어떤", "어떻게",
    "자기", "자신", "모두", "여러분", "당신", "이곳", "그곳", "저곳", "이때", "그때",
    "저때", "이런", "그런", "저런", "무슨", "모든", "각각", "여러",
    # 접속사·부사·관형사
    "그리고", "그러나", "하지만", "그래서", "따라서", "또한", "또는", "및", "즉",
    "만약", "비록", "왜냐하면", "게다가", "그런데", "그래도", "오히려", "차라리",
    "매우", "아주", "정말", "진짜", "너무", "많이", "조금", "좀", "가장", "다시",
    "이미", "아직", "벌써", "곧", "늘", "항상", "자주", "가끔", "때때로", "함께",
    "서로", "직접", "특히", "약간", "대단히", "상당히", "비교적", "다소", "거의",
    "전혀", "결코", "반드시", "꼭", "마침", "드디어", "마침내", "즉시", "곧바로",
    "천천히", "빨리", "일찍", "늦게", "멀리", "가까이", "높이", "낮게", "크게",
    "작게", "좋게", "나쁘게", "함께", "스스로", "도대체", "과연", "설마", "아마",
    # 흔한 조사·의존명사
    "에서", "에게", "한테", "께서", "으로", "로서", "로써", "과의", "와의", "에의",
    "에는", "에도", "에만", "에서는", "에서도", "에서의", "에게는", "에게도", "에게서",
    "한테는", "한테도", "까지", "부터", "보다", "처럼", "같이", "마다", "밖에", "대로",
    "든지", "이나", "이며", "것", "수", "등", "때", "때문", "데", "줄", "뿐", "만큼",
    "적", "듯", "채", "척", "셈", "번", "명", "년", "월", "일", "시", "분", "초", "원",
    "살", "군", "양", "편", "쪽", "중", "간", "김", "리", "위해", "위한", "통해", "통한",
    "대한", "대해", "관한", "관해", "따라", "따른", "인한", "인해",
    # 흔한 용언 기본형
    "하다", "되다", "있다", "없다", "이다", "아니다", "보다", "주다", "받다", "가다",
    "오다", "알다", "모르다", "만들다", "생각하다", "말하다", "보이다", "들리다", "같다",
    "다르다", "좋다", "나쁘다", "크다", "작다", "많다", "적다", "높다", "낮다", "길다",
    "짧다", "빠르다", "느리다", "새롭다", "쉽다", "어렵다", "중요하다", "필요하다",
    "가능하다", "다양하다", "많아지다", "늘다", "줄다", "나타나다", "나타내다", "가지다",
    "가지고", "들다", "나오다", "들어가다", "나가다", "돌아가다", "돌아오다", "살다",
    "죽다", "웃다", "울다", "먹다", "마시다", "자다", "일어나다", "앉다", "서다", "걷다",
    "뛰다", "타다", "내리다", "열다", "닫다", "사다", "팔다", "쓰다", "읽다", "듣다",
    "말하다", "묻다", "대답하다", "기다리다", "찾다", "잃다", "잡다", "놓다", "넣다",
    "빼다", "바꾸다", "고르다", "정하다", "시작하다", "끝나다", "계속하다", "노력하다",
    "원하다", "바라다", "믿다", "느끼다", "기억하다", "잊다", "이해하다", "설명하다",
    "사용하다", "이용하다", "포함하다", "의미하다", "가리키다", "가르치다", "배우다",
    "공부하다", "일하다", "놀다", "쉬다", "도와주다", "고맙다", "감사하다", "미안하다",
    "죄송하다", "반갑다", "기쁘다", "슬프다", "화나다", "무섭다", "재미있다", "재미없다",
    "맛있다", "맛없다", "예쁘다", "아름답다", "멋있다", "귀엽다", "편하다", "불편하다",
    "건강하다", "행복하다", "조용하다", "시끄럽다", "밝다", "어둡다", "따뜻하다", "차갑다",
    "뜨겁다", "시원하다", "춥다", "덥다", "흐리다", "맑다", "비슷하다", "같아지다",
    # 흔한 활용형
    "한다", "된다", "있다", "없다", "했다", "됐다", "이었다", "였다", "입니다", "합니다",
    "됩니다", "있습니다", "없습니다", "아닙니다", "했습니다", "됐습니다", "이었습니다",
    "였습니다", "하는", "되는", "있는", "없는", "하여", "해서", "하면", "하지", "하기",
    "하며", "하던", "했던", "되어", "돼서", "되면", "되고", "되지", "되기", "있으면",
    "있어서", "있어도", "있지만", "없으면", "없어서", "없다면", "같은", "같고", "같아",
    "같습니다", "다른", "다르게", "다르면", "좋은", "나쁜", "많은", "적은", "큰", "작은",
    "새로운", "높은", "낮은", "긴", "짧은", "빠른", "느린", "쉬운", "어려운", "중요한",
    "필요한", "가능한", "다양한", "위한", "통한", "대한", "관한", "따른", "인한", "의한",
    "해요", "예요", "이에요", "아니에요", "네요", "군요", "지요", "잖아요", "거예요",
    "겁니다", "것이다", "수있다", "때문에", "그러므로", "그러면", "그렇지만", "그러니까",
}

EVERYDAY_BLOCKED_SUFFIXES: tuple[str, ...] = (
    "습니다", "합니다", "됩니다", "입니다", "였습니다", "했습니다", "됐습니다",
    "이었습니다", "아닙니다", "니까", "는다", "한다", "된다", "했다", "됐다",
    "이다", "하다", "되다", "있다", "없다", "같다", "보인다", "싶다", "싶어", "싶은",
    "하는", "되는", "있는", "없는", "하여", "해서", "하면", "하지", "하기", "하며",
    "했던", "되던", "있던", "없던", "해요", "예요", "이에요", "네요", "군요", "지요",
    "잖아요", "거예요", "겁니다", "때문", "위해", "위한", "통해", "통한", "대한",
    "대해", "관한", "관해", "따라", "따른", "인한", "인해", "좋은", "나쁜", "많은",
    "적은", "큰", "작은", "새로운", "다른", "같은", "어떤", "무슨", "이런", "그런",
    "저런", "모든", "여러", "으며", "이며", "거나", "면서", "지만", "는데", "다가",
)

EVERYDAY_BLOCKED_WORDS: set[str] = {
    # 게임에 쓰기 곤란한 비속어·혐오 표현(최소한만)
    "시발", "씨발", "씨빨", "시빨", "개새끼", "병신", "좆", "미친놈", "미친년", "새끼",
    "염병", "지랄", "닥쳐", "꺼져", "죽어", "패륜", "쓰레기",
}


def normalize_word(raw) -> str:
    """유니코드 NFC 정규화 + 앞뒤 공백 제거 + 연속 공백을 하나로."""
    if raw is None:
        return ""
    text = unicodedata.normalize("NFC", str(raw))
    return re.sub(r"\s+", " ", text).strip()


def cosine_to_score(cosine: float, exact: bool = False) -> int:
    """코사인(-1..1)을 0..100 게임 점수로 변환. exact=True(같은 단어)면 무조건 100."""
    if exact:
        return 100
    if cosine >= 1.0:
        return 100
    if cosine <= float(_SCORE_X[0]):
        return 0
    value = float(np.interp(float(cosine), _SCORE_X, _SCORE_Y))
    return int(np.clip(np.rint(value), 0, 100))


def cosines_to_scores(cosines: np.ndarray) -> np.ndarray:
    """코사인 배열 → int16 점수 배열(벡터화)."""
    mapped = np.interp(np.asarray(cosines, dtype=np.float64), _SCORE_X, _SCORE_Y)
    return np.clip(np.rint(mapped), 0, 100).astype(np.int16)


# ---------------------------------------------------------------------------
# OOV(사전에 없는 단어) 해석 — v2.1.0
# ---------------------------------------------------------------------------
# 추가 RAM 없이 필요한 행만 store.row_f32(i) 로 읽어 벡터를 만든다.
SUBWORD_MIN_LEN = 2
SUBWORD_WEIGHT_POWER = 2.5      # 조각 길이 가중치: len ** 2.5
SUBWORD_MAX_PARTS = 8           # 아주 긴 입력에서 조각 수 상한
OOV_FALLBACK_MIN_SCORE = 5
OOV_FALLBACK_MAX_SCORE = 90     # 서로 다른 두 단어의 폴백 점수 상한 (동일 단어는 100)
_RESOLVE_CACHE_MAX = 1024

# ---------------------------------------------------------------------------
# OOV 위키백과 요약 보강 — v2.2.0
# ---------------------------------------------------------------------------
# 정확 일치(store.index) 단어는 절대 거치지 않는다. OOV 단어에 한해서만
# 한국어 위키백과 REST 요약을 받아, 요약에 나온 사전 단어들의 벡터를 가중 평균한다.
# 네트워크 오류·타임아웃·토큰 부족은 모두 "결과 없음"으로 처리해 기존
# subword → syllable → fallback 폴백으로 자연스럽게 이어진다 (fail-open).
WIKI_FALLBACK_ENV = "WIKI_FALLBACK"
WIKI_DEFAULT_ENABLED = True
WIKI_USER_AGENT = "HiddenWordSimilarityServer/2.2 (Korean word similarity API)"
WIKI_SUMMARY_URL = "https://ko.wikipedia.org/api/rest_v1/page/summary/"
WIKI_SEARCH_URL = "https://ko.wikipedia.org/w/api.php"
WIKI_REQUEST_TIMEOUT_SECONDS = 2.0
WIKI_TOTAL_BUDGET_SECONDS = 3.5
WIKI_MAX_RESPONSE_BYTES = 262144
WIKI_CACHE_MAX = 512
WIKI_NEG_TTL_SECONDS = 600.0      # 미존재/실패 음수 캐시 10분
WIKI_POS_TTL_SECONDS = 21600.0    # 성공 결과 캐시 6시간
WIKI_MAX_SENTENCES = 2
WIKI_DESCRIPTION_WEIGHT = 2.0
WIKI_SENTENCE_WEIGHTS = (1.0, 0.65)
WIKI_COMPOUND_WEIGHT = 0.8
WIKI_TOP_TERMS = 15                # 벡터 평균에 쓰는 상위 사전 단어 수 (10~20)
WIKI_PARTS_MAX = 5                 # 응답 parts 에 표시하는 핵심 키워드 최대 수

# 위키 요약에서 흔히 나오는 기능성 단어 (EVERYDAY_STOPWORDS 보강)
WIKI_EXTRA_STOPWORDS: set[str] = {
    "위키백과", "백과사전", "문서", "항목", "출처", "각주", "링크", "분류",
    "의해", "의한", "대해", "통해", "위해", "따라", "인해", "관해", "관한",
    "것으로", "때문", "다만", "또는", "및", "등",
}

# 토큰 끝에 붙은 조사·어미(긴 것부터 시도). 사전에 없는 토큰에서 한 번만 떼어 낸다.
WIKI_SUFFIXES: tuple[str, ...] = tuple(sorted({
    # 조사·복합 조사
    "에서는", "에서도", "에서의", "에서부터", "에게는", "에게도", "에게서",
    "으로부터", "으로서", "으로써", "으로는", "으로도", "까지는", "부터는",
    "한테서", "한테는", "한테도", "보다는", "처럼은", "이라는", "이라고",
    "이라도", "이라서", "이란", "이라는", "라는", "라고", "라도", "라서",
    "이나", "든지", "에서는", "으로", "에게", "한테", "께서", "에서",
    "까지", "부터", "보다", "처럼", "같이", "마다", "밖에", "대로",
    "은", "는", "이", "가", "을", "를", "의", "에", "께", "로", "와",
    "과", "도", "만", "야", "아", "여", "라",
    # 서술어 어미
    "입니다", "습니다", "합니다", "됩니다", "였습니다", "했습니다",
    "이었습니다", "아닙니다", "이었다", "였다", "이다", "아니다", "하며",
    "하면서", "했던", "되던", "있는", "없는", "하는", "되는", "같은",
    "다른", "많은", "위한", "대한", "통한", "관한", "따른", "인한",
    "적으로", "적인", "화된", "스럽다", "답다", "지만", "면서", "는데",
    "하였다", "되었다", "되었고", "되었으며", "했고", "했으며", "했지만",
    "하여", "해서", "하면", "하지", "하기", "한다", "했다", "된다",
    "됐다", "하다", "되다", "있다", "없다", "같다", "되어", "인",
}, key=lambda s: (-len(s), s)))
# '이'·'가' 처럼 명사 끝글자와 겹치기 쉬운 조사는 토큰 자체가 사전에 없을 때만 뗀다
# (예: 고양이 는 그대로, 가수는 → 가수).
WIKI_AMBIGUOUS_SUFFIXES: frozenset[str] = frozenset({"이", "가", "야", "아", "여", "라"})


def _env_flag(name: str, default: bool) -> bool:
    """환경변수 불리언 해석. 비어 있으면 default, '0/false/no/off/n' 이면 False."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", "n"}


def wiki_http_get(url: str, timeout: float) -> tuple[int, bytes]:
    """위키백과 API GET 요청 (표준 라이브러리 urllib). (status, body bytes) 반환.

    HTTP 오류(404 등)는 상태 코드로 돌려주고, 네트워크 오류·타임아웃은 예외로 올린다.
    부르는 쪽(_wiki_json_get)이 예외를 모두 잡아 fail-open 으로 처리한다.
    """
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": WIKI_USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            body = resp.read(WIKI_MAX_RESPONSE_BYTES)
            return status, bytes(body or b"")
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""


def _split_wiki_sentences(text: str) -> list[str]:
    """위키 extract 를 문장 단위로 나눈다 (마침표·물음표·느낌표·줄바꿈 기준)."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", str(text).strip())
    return [p.strip() for p in parts if p.strip()]


def _wiki_title_matches(word: str, title: str) -> bool:
    """검색 결과 제목이 입력 단어와 같은 대상을 가리키는지 보수적으로 판단."""
    a = normalize_word(word).replace(" ", "").lower()
    b = normalize_word(title).replace(" ", "").lower()
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) >= 2 and (a in b or b in a):
        return True
    return char_bigram_dice(a, b) >= 0.6


def _wiki_json_get(fetcher, url: str, deadline: float):
    """남은 예산 안에서 GET → JSON 파싱. 실패하면 None (예외 없음)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0.15:
        return None
    timeout = min(WIKI_REQUEST_TIMEOUT_SECONDS, remaining)
    try:
        status, body = fetcher(url, timeout)
    except Exception:  # noqa: BLE001 — 타임아웃·네트워크 오류는 모두 미스로 처리
        return None
    if status != 200 or not body:
        return None
    try:
        text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else str(body)
        payload = json.loads(text)
    except Exception:  # noqa: BLE001
        return None
    return payload


def _wiki_summary_fields(payload) -> dict | None:
    """REST 요약 JSON 에서 description/extract 를 꺼낸다. 둘 다 비면 None."""
    if not isinstance(payload, dict):
        return None
    description = payload.get("description")
    extract = payload.get("extract")
    description = description.strip() if isinstance(description, str) else ""
    extract = extract.strip() if isinstance(extract, str) else ""
    if not description and not extract:
        return None
    title = payload.get("title")
    return {
        "title": title if isinstance(title, str) else "",
        "description": description,
        "extract": extract,
    }


def _wiki_fetch_evidence(fetcher, word: str, deadline: float) -> dict | None:
    """위키백과에서 word 의 요약 근거(description·extract)를 가져온다.

    1) REST 요약 /page/summary/<urlencoded word> (타임아웃 ~2초)
    2) 404·빈 요약이면 MediaWiki search 로 제목을 1회 찾고, 제목이 word 와
       충분히 비슷할 때만 그 제목의 요약을 한 번 더 조회한다.
    전체 예산(deadline)을 넘기지 않는다.
    """
    summary_url = WIKI_SUMMARY_URL + urllib.parse.quote(word, safe="")
    payload = _wiki_json_get(fetcher, summary_url, deadline)
    fields = _wiki_summary_fields(payload)
    if fields is not None:
        return fields

    # 선택적: MediaWiki search 1회
    if deadline - time.monotonic() <= 0.3:
        return None
    query = urllib.parse.urlencode({
        "action": "query",
        "list": "search",
        "srsearch": word,
        "srlimit": "1",
        "format": "json",
        "utf8": "1",
    })
    payload = _wiki_json_get(fetcher, WIKI_SEARCH_URL + "?" + query, deadline)
    if not isinstance(payload, dict):
        return None
    try:
        title = payload["query"]["search"][0]["title"]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(title, str) or not _wiki_title_matches(word, title):
        return None
    if normalize_word(title) == normalize_word(word):
        return None  # 방금 요약이 없던 같은 제목을 다시 부르지 않는다
    if deadline - time.monotonic() <= 0.2:
        return None
    payload2 = _wiki_json_get(fetcher, WIKI_SUMMARY_URL + urllib.parse.quote(title, safe=""), deadline)
    return _wiki_summary_fields(payload2)

# 한글 자모 토큰: 초성 L, 중성 V, 종성 T. 그 밖의 문자는 글자 그대로.
_HANGUL_CHO = ["L%02d" % i for i in range(19)]
_HANGUL_JUNG = ["V%02d" % i for i in range(21)]
_HANGUL_JONG = ["T%02d" % i for i in range(28)]


def _jamo_tokens(text: str) -> list[str]:
    """문자열을 한글 자모 단위 토큰 열로 분해한다 (공백은 경계 토큰)."""
    tokens: list[str] = []
    for ch in text:
        if ch.isspace():
            tokens.append("|")
            continue
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            s = code - 0xAC00
            tokens.append(_HANGUL_CHO[s // 588])
            tokens.append(_HANGUL_JUNG[(s % 588) // 28])
            jong = s % 28
            if jong:
                tokens.append(_HANGUL_JONG[jong])
        else:
            tokens.append(ch)
    return tokens


def _bigram_counts(text: str) -> dict:
    from collections import Counter

    toks = _jamo_tokens(text)
    return Counter(zip(toks, toks[1:]))


def char_bigram_dice(a: str, b: str) -> float:
    """두 문자열의 자모/문자 바이그램 Dice 유사도 (0..1)."""
    ba = _bigram_counts(a)
    bb = _bigram_counts(b)
    total = sum(ba.values()) + sum(bb.values())
    if total <= 0:
        return 0.0
    shared = sum((ba & bb).values())
    return (2.0 * shared) / float(total)


def fallback_pair_score(a: str, b: str) -> int:
    """벡터를 만들 수 없는 단어끼리(또는 한쪽만) 쓰는 결정적 폴백 점수.

    동일한 단어는 100, 완전히 무관한 단어는 5~20 범위에 온다.
    """
    if a == b:
        return 100
    sim = char_bigram_dice(a, b)
    raw = OOV_FALLBACK_MIN_SCORE + 80.0 * (sim ** 1.2)
    value = int(round(raw))
    return max(OOV_FALLBACK_MIN_SCORE, min(OOV_FALLBACK_MAX_SCORE, value))


def is_everyday_candidate(word: str) -> bool:
    """비밀 단어 후보로 쓸 만한 일상 단어인지 휴리스틱 판별."""
    if not (EVERYDAY_MIN_LEN <= len(word) <= EVERYDAY_MAX_LEN):
        return False
    if word in EVERYDAY_STOPWORDS or word in EVERYDAY_BLOCKED_WORDS:
        return False
    if word.endswith(EVERYDAY_BLOCKED_SUFFIXES):
        return False
    return True


class VectorStore:
    """data/vectors.npy(float16, mmap_mode='r')와 data/words.txt 를 연결해 둔다.

    벡터 행렬은 RAM 으로 복사하지 않는다 — np.memmap 으로 읽기 전용 매핑만 만들고
    OS 페이지 캐시가 관리하게 두어 상주(익명) 메모리를 아주 낮게 유지한다.
    한 행(차원×2바이트)만 읽는 similarity 는 행을 float32 로 캐스팅해 내적하고,
    전체 단어를 훑는 nearest/hint 는 SCAN_CHUNK_ROWS 행씩 float32 로 바꿔 계산한다.
    """

    def __init__(self, data_dir, wiki_fallback: bool | None = None, wiki_fetcher=None):
        self.data_dir = Path(data_dir)
        self.vectors: np.ndarray | None = None  # (N, dims) float16 memmap, 행마다 L2 정규화
        self.words: list[str] = []
        self.index: dict[str, int] = {}
        self.dims: int = 0
        self.dtype: str = ""
        self.scan_chunk_rows: int = max(
            1, int(os.environ.get("SCAN_CHUNK_ROWS", str(DEFAULT_SCAN_CHUNK_ROWS)))
        )
        self.load_error: str | None = None
        self.load_seconds: float | None = None
        self._lock = threading.Lock()
        self._eligible_cache: dict[int, np.ndarray] = {}
        self._resolve_cache: dict[str, dict] = {}
        self._resolve_expiry: dict[str, float] = {}
        self.wiki_fallback: bool = (
            _env_flag(WIKI_FALLBACK_ENV, WIKI_DEFAULT_ENABLED)
            if wiki_fallback is None else bool(wiki_fallback)
        )
        self.wiki_fetcher = wiki_fetcher
        self._wiki_cache: "OrderedDict[str, dict]" = OrderedDict()
        self._wiki_lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self.data_dir / VECTORS_FILENAME

    @property
    def words_path(self) -> Path:
        return self.data_dir / WORDS_FILENAME

    @property
    def ready(self) -> bool:
        return self.vectors is not None

    def ensure_loaded(self) -> bool:
        """아직 안 읽었으면 읽는다. 실패해도 예외 대신 False + load_error."""
        if self.vectors is not None:
            return True
        with self._lock:
            if self.vectors is not None:
                return True
            started = time.perf_counter()
            try:
                self._load()
                self.load_seconds = time.perf_counter() - started
                self.load_error = None
                logger.info(
                    "벡터 로드 완료: %d단어 × %d차원 · %s · mmap (%.2f초) ← %s",
                    len(self.words), self.dims, self.dtype, self.load_seconds, self.path,
                )
                return True
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                if message != self.load_error:
                    logger.error("벡터 로드 실패 (%s): %s", self.path, message)
                self.load_error = message
                return False

    def _load(self) -> None:
        path = self.path
        wpath = self.words_path
        if not path.is_file():
            alt = self.data_dir / "vectors.npz"
            alt_ok = False
            if alt.is_file():
                # 예전 빌드 명령(--output data/vectors.npz)으로 새 스크립트가 만든 파일이면
                # 내용은 같은 .npy 형식이므로 그대로 mmap 으로 읽는다.
                try:
                    probe = np.load(alt, mmap_mode="r", allow_pickle=False)
                    alt_ok = isinstance(probe, np.ndarray) and probe.ndim == 2 and probe.dtype.kind == "f"
                    del probe
                except Exception:
                    alt_ok = False
            if alt_ok:
                path = alt
            else:
                extra = (
                    " (예전 vectors.npz 파일이 있습니다 — 새 형식은 vectors.npy + words.txt 입니다. "
                    "prepare_vectors.py 로 다시 만들어 주세요)"
                    if alt.is_file()
                    else ""
                )
                raise FileNotFoundError(
                    f"{path} 파일이 없습니다. 먼저 `python prepare_vectors.py --max-words 300000` 을 실행하거나 "
                    f"data 폴더가 마운트되었는지 확인하세요.{extra}"
                )
        if not wpath.is_file():
            raise FileNotFoundError(
                f"{wpath} 파일이 없습니다. prepare_vectors.py 가 vectors.npy 와 함께 만듭니다."
            )

        # mmap_mode='r': 파일을 통째로 RAM 에 올리지 않고 읽기 전용으로 매핑
        vectors = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
            raise ValueError(f"vectors 는 2차원이어야 합니다 (shape={getattr(vectors, 'shape', None)})")
        if vectors.dtype.kind != "f":
            raise ValueError(f"vectors 는 실수(float16)여야 합니다 (dtype={vectors.dtype})")

        with open(wpath, "r", encoding="utf-8") as fh:
            words = fh.read().splitlines()
        if vectors.shape[0] != len(words):
            raise ValueError(f"vectors 행 수({vectors.shape[0]})와 words 수({len(words)})가 다릅니다")
        if vectors.shape[0] == 0:
            raise ValueError("벡터가 비어 있습니다")

        # 로드 때 전체 파일을 훑지 않도록 표본만 확인한다
        n = int(vectors.shape[0])
        sample_idx = np.unique(np.linspace(0, n - 1, num=min(n, 128)).astype(np.int64))
        sample = np.asarray(vectors[sample_idx], dtype=np.float32)
        if not np.isfinite(sample).all():
            raise ValueError("벡터에 NaN/Inf 값이 있습니다")
        norms = np.linalg.norm(sample, axis=1)
        if float(np.max(np.abs(norms - 1.0))) > 0.02:
            raise ValueError(
                "벡터 행이 L2 정규화되어 있지 않습니다 — prepare_vectors.py 로 다시 만들어 주세요"
            )

        index: dict[str, int] = {}
        for i, word in enumerate(words):
            if word not in index:
                index[word] = i

        self.vectors = vectors
        self.words = words
        self.index = index
        self.dims = int(vectors.shape[1])
        self.dtype = str(vectors.dtype)
        self._eligible_cache = {}

    def row_f32(self, idx: int) -> np.ndarray:
        """한 단어의 벡터 한 행만 float32 로 읽는다 (300차원 → 1.2 KB)."""
        return np.asarray(self.vectors[idx], dtype=np.float32)

    def scan_scores(self, idx: int, chunk_rows: int | None = None) -> np.ndarray:
        """모든 단어와 idx 단어의 내적(=코사인)을 float32 배열로 돌려준다.

        행렬을 chunk_rows 행씩만 float32 로 변환해 계산하므로 임시 메모리는
        chunk_rows × 차원 × 4바이트로 제한된다 (16,384행 × 300차원 → 약 19 MiB).
        """
        return self.scan_scores_vec(self.row_f32(idx), chunk_rows)

    def scan_scores_vec(self, q: np.ndarray, chunk_rows: int | None = None) -> np.ndarray:
        """임의의 질의 벡터 q 와 모든 단어의 내적(=코사인)을 float32 배열로 돌려준다."""
        n = len(self.words)
        chunk = int(chunk_rows if chunk_rows is not None else self.scan_chunk_rows)
        chunk = max(1, min(chunk, n))
        q = np.asarray(q, dtype=np.float32)
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            block = np.asarray(self.vectors[start:end], dtype=np.float32)
            np.matmul(block, q, out=out[start:end])
        return out

    # ------------------------------------------------------------ OOV 해석
    def _maximal_subword_parts(self, word: str) -> list[str]:
        """입력 단어의 연속 부분문자열(길이 len-1 … 2) 중 사전에 있는 조각들.

        긴 조각을 먼저 고르고, 더 긴 매칭 안에 들어가거나 이미 고른 조각과
        겹치는 짧은 조각은 뺀다 (가장 긴 것부터, 같은 길이면 앞쪽부터).
        예: 에어프라이어 → [에어, 프라이어]  (프라이·라이어는 프라이어에 포함 → 제외)
            키위주스 → [키위, 주스]        (키위·주스와 겹치는 위주는 제외)
        """
        n = len(word)
        spans: list[tuple[int, int, str]] = []
        for length in range(n - 1, SUBWORD_MIN_LEN - 1, -1):
            for start in range(0, n - length + 1):
                piece = word[start:start + length]
                if piece in self.index:
                    spans.append((start, start + length, piece))
        if not spans:
            return []
        spans.sort(key=lambda sp: (-(sp[1] - sp[0]), sp[0]))
        kept: list[tuple[int, int, str]] = []
        for start, end, piece in spans:
            if any(not (end <= ks or ke <= start) for ks, ke, _ in kept):
                continue  # 더 긴 조각에 포함되거나 겹침 → 짧은 쪽은 버린다
            kept.append((start, end, piece))
        if len(kept) > SUBWORD_MAX_PARTS:
            longest = sorted(kept, key=lambda sp: (-(sp[1] - sp[0]), sp[0]))[:SUBWORD_MAX_PARTS]
            kept = longest
        kept.sort(key=lambda sp: sp[0])
        return [piece for _, _, piece in kept]

    def _weighted_average(self, items: list[tuple[int, float]]) -> np.ndarray | None:
        """(행 인덱스, 가중치) 목록의 가중 평균 → L2 정규화 float32 벡터."""
        acc = np.zeros(self.dims, dtype=np.float32)
        total = 0.0
        for idx, weight in items:
            acc += np.float32(weight) * self.row_f32(idx)
            total += float(weight)
        if total <= 0.0:
            return None
        norm = float(np.linalg.norm(acc))
        if not np.isfinite(norm) or norm < 1e-6:
            return None
        return (acc / norm).astype(np.float32, copy=False)

    def resolve_word_vector(self, word: str) -> dict:
        """단어 하나를 벡터로 해석한다 (추가 RAM 없이 필요한 행만 mmap 에서 읽음).

        반환 딕셔너리:
          word    정규화된 단어
          method  "exact" | "wiki" | "subword" | "syllable" | "fallback"
          approx  사전 정확 벡터가 아닌 추정치인지 (method != "exact")
          resolved 벡터가 만들어졌는지 (fallback 이면 False, vector None)
          vector  float32 벡터 (approx 벡터는 L2 정규화됨) 또는 None
          parts   조합에 쓰인 사전 조각/음절/위키 키워드 목록 (exact·fallback 은 [])
        """
        w = normalize_word(word)
        if not w:
            return {"word": w, "method": "fallback", "approx": True,
                    "resolved": False, "vector": None, "parts": []}
        cached = self._resolve_cache.get(w)
        if cached is not None:
            expiry = self._resolve_expiry.get(w)
            if expiry is None or time.monotonic() < expiry:
                return cached
            self._resolve_cache.pop(w, None)
            self._resolve_expiry.pop(w, None)

        # ① 정규화 후 정확 일치 — 기존 float16 행을 그대로 쓴다 (위키백과 미호출, 0ms).
        idx = self.index.get(w)
        if idx is not None:
            res = {"word": w, "method": "exact", "approx": False, "resolved": True,
                   "vector": self.row_f32(idx), "parts": []}
            return self._remember_resolution(w, res)

        # ①-b (v2.2.0) OOV 위키백과 요약 보강 — 실패하면 아래 기존 폴백으로 이어진다.
        wiki_enabled = bool(self.wiki_fallback)
        if wiki_enabled:
            wiki = self._resolve_via_wiki(w)
            if wiki is not None:
                res = {"word": w, "method": "wiki", "approx": True, "resolved": True,
                       "vector": wiki["vector"], "parts": list(wiki["parts"])}
                return self._remember_resolution(w, res)

        # wiki 를 시도했는데 결과가 없으면 음수 TTL 동안만 폴백 해석을 캐시한다
        # (TTL 이 지나면 같은 단어를 다시 위키백과에 물어볼 수 있게).
        fallback_expiry = (time.monotonic() + WIKI_NEG_TTL_SECONDS) if wiki_enabled else None

        # ② 최대 부분문자열 조합 (길이 2+), 길이**2.5 가중 평균
        parts = self._maximal_subword_parts(w)
        if parts:
            vec = self._weighted_average(
                [(self.index[p], float(len(p) ** SUBWORD_WEIGHT_POWER)) for p in parts]
            )
            if vec is not None:
                uniq: list[str] = []
                for p in parts:
                    if p not in uniq:
                        uniq.append(p)
                res = {"word": w, "method": "subword", "approx": True, "resolved": True,
                       "vector": vec, "parts": uniq}
                return self._remember_resolution(w, res, fallback_expiry)

        # ③ 한 글자(음절) 중 사전에 있는 것들의 평균
        syllables = [ch for ch in w if not ch.isspace() and ch in self.index]
        if syllables:
            vec = self._weighted_average([(self.index[ch], 1.0) for ch in syllables])
            if vec is not None:
                uniq = []
                for ch in syllables:
                    if ch not in uniq:
                        uniq.append(ch)
                res = {"word": w, "method": "syllable", "approx": True, "resolved": True,
                       "vector": vec, "parts": uniq}
                return self._remember_resolution(w, res, fallback_expiry)

        # ④ 아무 조각도 없음 — 벡터 없이 결정적 폴백 점수만
        res = {"word": w, "method": "fallback", "approx": True,
               "resolved": False, "vector": None, "parts": []}
        return self._remember_resolution(w, res, fallback_expiry)

    # -------------------------------------------------- 위키백과 요약 보강
    def _wiki_keyword_weights(self, description: str, extract: str) -> dict[str, float]:
        """위키 요약(description + extract 앞 1~2문장)에서 사전 단어 후보와 가중치를 모은다."""
        weights: dict[str, float] = {}

        def add(candidate: str, weight: float) -> None:
            if candidate in WIKI_EXTRA_STOPWORDS:
                return
            if candidate in self.index and is_everyday_candidate(candidate):
                weights[candidate] = weights.get(candidate, 0.0) + float(weight)

        units: list[tuple[str, float]] = []
        if description:
            units.append((description, WIKI_DESCRIPTION_WEIGHT))
        sentences = _split_wiki_sentences(extract)[:WIKI_MAX_SENTENCES]
        for i, sentence in enumerate(sentences):
            base = WIKI_SENTENCE_WEIGHTS[min(i, len(WIKI_SENTENCE_WEIGHTS) - 1)]
            units.append((sentence, base))

        for text, unit_weight in units:
            # 숫자·영문에 붙은 한글 조각(예: '4인조'의 '인조')은 토큰으로 잡지 않는다.
            tokens = re.findall(r"(?<![0-9A-Za-z])[가-힣]+(?![0-9A-Za-z])", text)
            clean_tokens: list[str] = []
            for token in tokens:
                stem = None
                for suffix in WIKI_SUFFIXES:
                    if token.endswith(suffix) and len(token) - len(suffix) >= 2:
                        if token in self.index and suffix in WIKI_AMBIGUOUS_SUFFIXES:
                            break
                        stem = token[: -len(suffix)]
                        break
                if stem is not None and stem in self.index and (
                    stem not in WIKI_EXTRA_STOPWORDS and is_everyday_candidate(stem)
                ):
                    # 조사·어미를 떼어 낸 어간이 사전 단어면 어간을 쓴다 (대한민국의 → 대한민국)
                    add(stem, unit_weight)
                else:
                    if token in self.index:
                        add(token, unit_weight)
                    if stem is None and token in self.index:
                        clean_tokens.append(token)
            # 띄어 쓴 인접 토큰을 붙인 합성어도 사전에 있으면 후보로 (예: 걸 그룹 → 걸그룹)
            for left, right in zip(clean_tokens, clean_tokens[1:]):
                compound = left + right
                if 3 <= len(compound) <= 6:
                    add(compound, unit_weight * WIKI_COMPOUND_WEIGHT)
        return weights

    def _wiki_terms_to_result(self, weights: dict[str, float]) -> dict | None:
        """후보 가중치 상위 10~20개 벡터의 가중 평균 → L2 정규화 벡터 + parts(최대 5개)."""
        if not weights:
            return None
        ranked = sorted(weights.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))[:WIKI_TOP_TERMS]
        items = [(self.index[term], weight) for term, weight in ranked if term in self.index]
        if not items:
            return None
        vec = self._weighted_average(items)
        if vec is None:
            return None
        return {
            "vector": vec,
            "parts": [term for term, _ in ranked[:WIKI_PARTS_MAX]],
        }

    def _resolve_via_wiki(self, word: str) -> dict | None:
        """OOV 단어를 위키백과 요약으로 해석한다. 캐시(LRU 512 + 음수 TTL) 포함, 예외 없음."""
        now = time.monotonic()
        with self._wiki_lock:
            entry = self._wiki_cache.get(word)
            if entry is not None:
                if now < entry["expires"]:
                    self._wiki_cache.move_to_end(word)
                    return entry["result"]
                self._wiki_cache.pop(word, None)

        result: dict | None = None
        try:
            fetcher = self.wiki_fetcher or wiki_http_get
            deadline = time.monotonic() + WIKI_TOTAL_BUDGET_SECONDS
            evidence = _wiki_fetch_evidence(fetcher, word, deadline)
            if evidence is not None:
                weights = self._wiki_keyword_weights(evidence["description"], evidence["extract"])
                result = self._wiki_terms_to_result(weights)
        except Exception as exc:  # noqa: BLE001 — 어떤 오류도 fail-open
            logger.debug("위키백과 보강 실패 (%s): %s", word, exc)
            result = None

        finished = time.monotonic()
        ttl = WIKI_POS_TTL_SECONDS if result is not None else WIKI_NEG_TTL_SECONDS
        with self._wiki_lock:
            self._wiki_cache[word] = {
                "result": result,
                "expires": finished + ttl,
                "status": "hit" if result is not None else "miss",
            }
            self._wiki_cache.move_to_end(word)
            while len(self._wiki_cache) > WIKI_CACHE_MAX:
                self._wiki_cache.popitem(last=False)
        return result

    def _remember_resolution(self, word: str, res: dict, expiry: float | None = None) -> dict:
        if len(self._resolve_cache) >= _RESOLVE_CACHE_MAX:
            self._resolve_cache.clear()
            self._resolve_expiry.clear()
        self._resolve_cache[word] = res
        if expiry is None:
            self._resolve_expiry.pop(word, None)
        else:
            self._resolve_expiry[word] = expiry
        return res

    def eligible_indices(self, pool_size: int) -> np.ndarray:
        """빈도 상위 pool_size 안에서 일상 단어 필터를 통과한 인덱스 배열(캐시)."""
        pool_size = max(1, min(int(pool_size), len(self.words)))
        cached = self._eligible_cache.get(pool_size)
        if cached is not None:
            return cached
        idxs = np.array(
            [i for i in range(pool_size) if is_everyday_candidate(self.words[i])],
            dtype=np.int64,
        )
        self._eligible_cache[pool_size] = idxs
        return idxs


def resolve_word_vector(store: "VectorStore", word: str) -> dict:
    """모듈 수준 헬퍼: store.resolve_word_vector(word) 위임."""
    return store.resolve_word_vector(word)


def _supplied_key_ok(req, api_key: str) -> bool:
    supplied = None
    auth = req.headers.get("Authorization", "")
    if auth:
        parts = auth.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            supplied = parts[1].strip()
    if not supplied:
        supplied = req.headers.get("X-API-Key")
    if not supplied:
        supplied = req.args.get("key")
    if not supplied:
        return False
    return hmac.compare_digest(str(supplied).encode("utf-8"), api_key.encode("utf-8"))


def create_app(
    data_dir=None,
    api_key=None,
    allowed_origins=None,
    load_now: bool = True,
    wiki_fallback=None,
    wiki_fetcher=None,
) -> Flask:
    """Flask 앱 생성. 인자를 주지 않으면 환경변수(DATA_DIR / API_KEY / ALLOWED_ORIGINS / WIKI_FALLBACK)를 읽는다."""
    data_dir_value = data_dir if data_dir is not None else os.environ.get("DATA_DIR", "./data")
    api_key_raw = api_key if api_key is not None else os.environ.get("API_KEY", "")
    api_key_value = (api_key_raw or "").strip()
    origins_raw = allowed_origins if allowed_origins is not None else os.environ.get("ALLOWED_ORIGINS", "*")
    origins_raw = (origins_raw or "*").strip()
    origin_items = [item.strip().rstrip("/") for item in origins_raw.split(",") if item.strip()]
    allow_any_origin = "*" in origin_items or not origin_items
    allowed_set = {item for item in origin_items if item != "*"}

    store = VectorStore(data_dir_value, wiki_fallback=wiki_fallback, wiki_fetcher=wiki_fetcher)
    if load_now:
        store.ensure_loaded()

    rng = random.SystemRandom()

    app = Flask(__name__)
    app.json.ensure_ascii = False  # 한글을 \uXXXX 로 이스케이프하지 않음
    app.config["STORE"] = store
    app.config["API_KEY"] = api_key_value
    app.config["ALLOWED_ORIGINS"] = origins_raw
    app.config["WIKI_FALLBACK"] = bool(store.wiki_fallback)

    # ------------------------------------------------------------------ helpers
    def json_error(status: int, code: str, message: str, **extra):
        payload = {"ok": False, "error": code, "message": message}
        payload.update(extra)
        resp = jsonify(payload)
        resp.status_code = status
        if status == 401:
            resp.headers["WWW-Authenticate"] = "Bearer"
        return resp

    def require_vectors():
        if not store.ready and not store.ensure_loaded():
            return json_error(
                503,
                "vectors_not_loaded",
                store.load_error or "벡터가 아직 로드되지 않았습니다. prepare_vectors.py 를 먼저 실행하세요.",
            )
        return None

    def parse_int_arg(name: str, default: int, minimum: int, maximum: int):
        raw = request.args.get(name)
        if raw is None or raw.strip() == "":
            value = default
        else:
            try:
                value = int(raw.strip())
            except ValueError:
                return None, json_error(400, "bad_request", f"쿼리 파라미터 '{name}' 은(는) 정수여야 합니다: {raw!r}")
        if value < minimum or value > maximum:
            return None, json_error(400, "bad_request", f"쿼리 파라미터 '{name}' 은(는) {minimum} ~ {maximum} 사이여야 합니다.")
        return value, None

    # ------------------------------------------------------------ auth / CORS
    @app.before_request
    def _before_request():
        if request.method == "OPTIONS":
            return ("", 204)  # CORS preflight 는 인증 없이 통과
        if request.path == "/health":
            return None  # Render/uptime 헬스체크는 항상 열어 둔다
        if api_key_value and not _supplied_key_ok(request, api_key_value):
            return json_error(
                401,
                "unauthorized",
                "API 키가 필요합니다. 'Authorization: Bearer <key>' 헤더, 'X-API-Key' 헤더, "
                "또는 ?key=<key> 쿼리 파라미터로 보내세요.",
            )
        return None

    @app.after_request
    def _after_request(resp):
        origin = request.headers.get("Origin")
        allow_value = None
        if allow_any_origin:
            allow_value = "*"
        elif origin and origin.rstrip("/") in allowed_set:
            allow_value = origin
            resp.headers.add("Vary", "Origin")
        if allow_value:
            resp.headers["Access-Control-Allow-Origin"] = allow_value
            resp.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
            resp.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, X-API-Key"
            resp.headers["Access-Control-Max-Age"] = "86400"
        return resp

    # ----------------------------------------------------------- error handlers
    @app.errorhandler(404)
    def _handle_404(_exc):
        return json_error(404, "not_found", f"없는 주소입니다: {request.method} {request.path}")

    @app.errorhandler(405)
    def _handle_405(_exc):
        return json_error(405, "method_not_allowed", f"허용되지 않는 메서드입니다: {request.method} {request.path}")

    @app.errorhandler(500)
    def _handle_500(_exc):
        logger.exception("처리되지 않은 서버 오류")
        return json_error(500, "internal_error", "서버 내부 오류가 났습니다.")

    # ---------------------------------------------------------------- endpoints
    @app.get("/")
    def index():
        return jsonify(
            {
                "ok": True,
                "service": SERVICE_NAME,
                "version": __version__,
                "oov_fallback": OOV_FALLBACK,
                "wiki_fallback": bool(store.wiki_fallback),
                "oov_methods": (["wiki"] if store.wiki_fallback else []) + ["subword", "syllable", "fallback"],
                "endpoints": [
                    "GET /health",
                    "GET /api/word/<word>",
                    "GET /api/similarity?a=<w1>&b=<w2>",
                    "GET /api/nearest?word=<w>&k=10",
                    "GET /api/candidates?k=5&pool=5000",
                    "GET /api/hint?secret=<w>&min=40&max=94&exclude=w1,w2",
                ],
            }
        )

    @app.get("/health")
    def health():
        if not store.ready and not store.ensure_loaded():
            return json_error(503, "vectors_not_loaded", store.load_error or "vectors not loaded")
        return jsonify(
            {
                "ok": True,
                "words": len(store.words),
                "dims": store.dims,
                "dtype": store.dtype,
                "version": __version__,
                "oov_fallback": OOV_FALLBACK,
                "wiki_fallback": bool(store.wiki_fallback),
            }
        )

    @app.get("/api/word/<path:word>")
    def api_word(word: str):
        err = require_vectors()
        if err is not None:
            return err
        w = normalize_word(word)
        if not w:
            return json_error(400, "bad_request", "단어가 비어 있습니다.")
        idx = store.index.get(w)
        return jsonify(
            {
                "ok": True,
                "word": w,
                "exists": idx is not None,
                "rank": (idx + 1) if idx is not None else None,
            }
        )

    @app.get("/api/similarity")
    def api_similarity():
        err = require_vectors()
        if err is not None:
            return err
        a = normalize_word(request.args.get("a"))
        b = normalize_word(request.args.get("b"))
        if not a or not b:
            return json_error(
                400, "bad_request",
                "쿼리 파라미터 'a' 와 'b' 가 필요합니다. 예: /api/similarity?a=사과&b=배",
            )
        ia = store.index.get(a)
        ib = store.index.get(b)
        exists_a = ia is not None
        exists_b = ib is not None
        ra = store.resolve_word_vector(a)
        rb = store.resolve_word_vector(b)
        missing = []
        if not exists_a:
            missing.append(a)
        if not exists_b and b not in missing:
            missing.append(b)
        payload = {
            "ok": True,
            "version": __version__,
            "a": a,
            "b": b,
            "cosine": None,
            "score": 0,
            "exists": {"a": exists_a, "b": exists_b},
            "approx": bool(ra["approx"] or rb["approx"]),
            "resolved": {"a": bool(ra["resolved"]), "b": bool(rb["resolved"])},
            "resolve_method": {"a": ra["method"], "b": rb["method"]},
            "parts": {"a": list(ra["parts"]), "b": list(rb["parts"])},
            "missing": missing,
        }
        va = ra["vector"]
        vb = rb["vector"]
        if va is not None and vb is not None:
            if a == b:
                cosine = 1.0
                score = 100
            elif ra["method"] == "exact" and rb["method"] == "exact":
                # 사전 단어끼리: 기존 v2.0.0 과 완전히 같은 계산 (행 두 개만 float32 로 읽어 내적)
                cosine = float(np.dot(va, vb))
                cosine = max(-1.0, min(1.0, cosine))
                score = cosine_to_score(cosine)
            else:
                # 한쪽 이상이 OOV 추정 벡터(subword/syllable) — 모두 단위 벡터
                cosine = float(np.dot(va, vb))
                cosine = max(-1.0, min(1.0, cosine))
                score = cosine_to_score(cosine)
            payload["cosine"] = round(cosine, 4)
            payload["score"] = int(score)
        else:
            # 둘 중 하나라도 벡터를 못 만들면(④ fallback) 결정적 문자열 기반 점수
            payload["cosine"] = None
            payload["score"] = int(fallback_pair_score(a, b))
        return jsonify(payload)

    @app.get("/api/nearest")
    def api_nearest():
        err = require_vectors()
        if err is not None:
            return err
        w = normalize_word(request.args.get("word"))
        if not w:
            return json_error(400, "bad_request", "쿼리 파라미터 'word' 가 필요합니다.")
        k, kerr = parse_int_arg("k", 10, 1, 200)
        if kerr is not None:
            return kerr
        idx = store.index.get(w)
        res = store.resolve_word_vector(w)
        if idx is None and not res["resolved"]:
            return json_error(
                404, "word_not_found",
                f"'{w}' 는 사전에 없고 조각으로도 벡터를 만들 수 없습니다.", word=w,
            )
        n = len(store.words)
        approx = bool(res["approx"])
        if n <= 1:
            return jsonify({"ok": True, "word": w, "k": 0, "neighbors": [],
                            "approx": approx, "resolve_method": res["method"],
                            "parts": list(res["parts"])})

        # 전체 단어와의 코사인을 chunk 단위 float32 계산으로 구한다 (메모리 절약)
        if idx is not None:
            sims = store.scan_scores(idx)
            sims[idx] = -np.inf
            take = min(k, n - 1)
        else:
            sims = store.scan_scores_vec(res["vector"])
            take = min(k, n)
        # 점수 내림차순, 동점이면 빈도 순위(idx) 오름차순으로 결정적 정렬
        order = np.lexsort((np.arange(n), -sims))[:take]
        neighbors = []
        for j in order:
            j = int(j)
            cos = max(-1.0, min(1.0, float(sims[j])))
            neighbors.append(
                {
                    "word": store.words[j],
                    "cosine": round(cos, 4),
                    "score": cosine_to_score(cos),
                    "rank": j + 1,
                }
            )
        return jsonify({
            "ok": True, "word": w, "k": take, "neighbors": neighbors,
            "approx": approx, "resolve_method": res["method"], "parts": list(res["parts"]),
        })

    @app.get("/api/candidates")
    def api_candidates():
        err = require_vectors()
        if err is not None:
            return err
        n = len(store.words)
        k, kerr = parse_int_arg("k", 5, 1, 50)
        if kerr is not None:
            return kerr
        pool_size, perr = parse_int_arg("pool", min(5000, n), 1, n)
        if perr is not None:
            return perr
        excluded = {
            normalize_word(item)
            for item in request.args.get("exclude", "").split(",")
            if normalize_word(item)
        }
        eligible = store.eligible_indices(pool_size)
        candidates = [int(i) for i in eligible if store.words[int(i)] not in excluded]
        if not candidates:
            return json_error(
                404, "no_candidates",
                "요청한 풀에서 제외 조건을 빼면 남는 후보 단어가 없습니다. pool 을 키우거나 exclude 를 줄여 보세요.",
            )
        take = min(k, len(candidates))
        chosen = sorted(rng.sample(candidates, take))
        return jsonify(
            {
                "ok": True,
                "k": take,
                "pool": pool_size,
                "eligible": int(eligible.size),
                "words": [store.words[i] for i in chosen],
                "items": [{"word": store.words[i], "rank": i + 1} for i in chosen],
            }
        )

    @app.get("/api/hint")
    def api_hint():
        err = require_vectors()
        if err is not None:
            return err
        w = normalize_word(request.args.get("secret"))
        if not w:
            return json_error(400, "bad_request", "쿼리 파라미터 'secret' 이 필요합니다.")
        lo, lerr = parse_int_arg("min", 40, 0, 100)
        if lerr is not None:
            return lerr
        hi, herr = parse_int_arg("max", 94, 0, 100)
        if herr is not None:
            return herr
        if lo > hi:
            return json_error(400, "bad_request", "쿼리 파라미터 'min' 은 'max' 보다 작거나 같아야 합니다.")
        strategy = (request.args.get("strategy") or "random").strip().lower()
        if strategy not in ("random", "top", "middle"):
            return json_error(400, "bad_request", "'strategy' 는 random, top, middle 중 하나여야 합니다.")

        idx = store.index.get(w)
        res = store.resolve_word_vector(w)
        if idx is None and not res["resolved"]:
            return json_error(
                404, "word_not_found",
                f"'{w}' 는 사전에 없고 조각으로도 벡터를 만들 수 없습니다.", word=w,
            )
        approx = bool(res["approx"])

        exclude = {
            normalize_word(item)
            for item in request.args.get("exclude", "").split(",")
            if normalize_word(item)
        }
        exclude.add(w)

        n = len(store.words)
        if idx is not None:
            sims = store.scan_scores(idx)
        else:
            sims = store.scan_scores_vec(res["vector"])
        scores = cosines_to_scores(sims.astype(np.float64))
        valid = np.ones(n, dtype=bool)
        if idx is not None:
            valid[idx] = False
        for ex in exclude:
            j = store.index.get(ex)
            if j is not None:
                valid[j] = False

        mask = valid & (scores >= lo) & (scores <= hi)
        cand = np.flatnonzero(mask)
        if cand.size == 0:
            best = None
            v_idx = np.flatnonzero(valid)
            if v_idx.size:
                v_scores = scores[v_idx]
                options = []
                below = v_idx[v_scores < lo]
                if below.size:
                    options.append(int(below[np.argmax(scores[below])]))
                above = v_idx[v_scores > hi]
                if above.size:
                    options.append(int(above[np.argmin(scores[above])]))
                if options:
                    j = min(
                        options,
                        key=lambda q: (min(abs(int(scores[q]) - lo), abs(int(scores[q]) - hi)), q),
                    )
                    best = {
                        "word": store.words[j],
                        "cosine": round(float(sims[j]), 4),
                        "score": int(scores[j]),
                        "rank": j + 1,
                    }
            payload = {
                "ok": False,
                "error": "no_hint_in_band",
                "message": (
                    f"점수 {lo}~{hi} 구간에 쓸 수 있는 힌트 단어가 없습니다. "
                    f"구간을 넓혀 보세요(예: min={max(0, lo - 10)}, max={min(100, hi + 10)})."
                ),
                "secret": w,
                "min": lo,
                "max": hi,
                "candidates": 0,
                "approx": approx,
            }
            if best is not None:
                payload["closest_outside_band"] = best
            resp = jsonify(payload)
            resp.status_code = 404
            return resp

        if strategy == "top":
            j = int(max(cand.tolist(), key=lambda q: (int(scores[q]), -q)))
        elif strategy == "middle":
            target = (lo + hi) / 2.0
            j = int(min(cand.tolist(), key=lambda q: (abs(float(scores[q]) - target), -int(scores[q]), q)))
        else:
            j = int(cand[rng.randrange(int(cand.size))])

        cos = max(-1.0, min(1.0, float(sims[j])))
        return jsonify(
            {
                "ok": True,
                "secret": w,
                "hint": store.words[j],
                "cosine": round(cos, 4),
                "score": int(scores[j]),
                "rank": j + 1,
                "min": lo,
                "max": hi,
                "strategy": strategy,
                "candidates": int(cand.size),
                "excluded": sorted(exclude),
                "approx": approx,
                "resolve_method": res["method"],
                "parts": list(res["parts"]),
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=False)
