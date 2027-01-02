#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hidden-word-fasttext-server 자체 테스트.

큰 cc.ko.300.vec.gz (4.5 GB) 를 받지 않고, 합성된 아주 작은 한국어 벡터 파일을 만들어
  1) prepare_vectors.py 로 vectors.npy(float16) + words.txt + meta.json 을 만들고
  2) server.py 의 모든 엔드포인트/인증/CORS/오류 처리를 검증하고
  3) 300,000 × 300 float16 합성 행렬로 메모리(RSS) 벤치마크를 돌린다.

실행:
    python3 test_server.py
성공 시 종료 코드 0, 실패 시 1.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unicodedata
import urllib.parse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREPARE = HERE / "prepare_vectors.py"
SERVER = HERE / "server.py"

DIM = 16
SEED = 20261228

FRUIT = ["사과", "포도", "바나나", "복숭아", "딸기", "수박", "참외", "감귤"]
ANIMAL = ["호랑이", "사자", "고양이", "강아지", "토끼", "여우", "늑대", "다람쥐"]
VEHICLE = ["자동차", "버스", "기차", "비행기", "자전거", "트럭", "오토바이", "지하철"]
NATURE = ["구름", "바람", "하늘", "바다", "강물", "별빛", "무지개", "숲속"]
# 한국어 형용사도 힌트·답안으로 채점되도록 사전에 반드시 남아야 한다 (명사·고유명사와 함께)
ADJECTIVES = ["뜨거운", "차가운", "달콤한", "무거운", "작은", "예쁜", "맛있는", "시원한"]
SINGLES = ["산", "강", "비", "눈"]  # 한 글자 → candidates 에서 제외돼야 함
TIGHT = ["휴대폰", "핸드폰", "아버지", "아빠", "어머니", "엄마"]  # 매우 가까운 말
UNRELATED = ["의자", "책상", "컴퓨터", "냉장고", "시계", "가방", "신발", "우산", "안경", "칫솔"]
VALID_12 = "가나다라마바사아자차카타"  # 정확히 12글자 → 통과
INVALID_13 = "가나다라마바사아자차카타파"  # 13글자 → 제외
GARBAGE = ["hello", "abc123", "12345", "가나다1", "사과!", "ㄱㄴㄷ", "測試"]
# OOV 부분문자열(subword) 조합 테스트용 조각들 — NATURE 쪽과 같은 주제 축(3)을 공유한다.
# '에어프라이어' → 에어 + 프라이어 로 풀리고, '프라이' 는 '프라이어' 안에 들어가 제외된다.
SUBWORD = ["에어", "프라이", "프라이어", "튀김", "키위", "주스", "위주"]
NATURE_LIKE = NATURE + SUBWORD
# v2.2.0 위키백과 요약 보강 테스트용 사전 단어 — 모두 같은 주제 축(6)을 공유한다.
# ('뉴진스' 같은 OOV 단어의 위키 요약에 이 단어들이 나오면 벡터가 이 축으로 모여야 한다.)
WIKI_DICT = ["아이돌", "걸그룹", "그룹", "대한민국", "가수", "음악", "노래", "여성"]

VALID_WORDS = FRUIT + ANIMAL + VEHICLE + NATURE + ADJECTIVES + SINGLES + TIGHT + UNRELATED + [VALID_12] + SUBWORD + WIKI_DICT
assert len(VALID_WORDS) == len(set(VALID_WORDS)), "테스트 단어 중복"

# 300,000 × 300 float16 메모리 벤치마크 설정
BENCH_N = 300000
BENCH_DIM = 300
BENCH_MEM_LIMIT_MB = 450.0


class Checker:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self, condition: bool, message: str) -> None:
        self.count += 1
        if not condition:
            raise AssertionError(message)
        print(f"  ✓ {message}")


def build_synthetic_vec_lines() -> tuple[list[str], dict[str, np.ndarray]]:
    """합성 .vec 줄들과, float16 저장 전 원본(float64 정규화) 참조 벡터를 돌려준다."""
    rng = np.random.default_rng(SEED)
    lines: list[str] = []
    ref: dict[str, np.ndarray] = {}

    def topic_vec(axis: int, noise_scale: float, noise_dims) -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float64)
        vec[axis] = 1.0
        dims = list(noise_dims)
        vec[dims] += rng.normal(0.0, noise_scale, size=len(dims))
        return vec

    def random_vec() -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float64)
        vec[6:] = rng.normal(0.0, 1.0, size=DIM - 6)
        return vec

    def add(word: str, vec: np.ndarray) -> None:
        nums = [float(f"{x:.6f}") for x in vec]
        lines.append(word + " " + " ".join(f"{x:.6f}" for x in nums))
        if word not in ref:  # 중복 단어는 첫 줄만 사전에 남는다
            arr = np.array(nums, dtype=np.float64)
            nrm = float(np.linalg.norm(arr))
            if nrm > 0.0:
                ref[word] = arr / nrm

    for w in FRUIT:
        add(w, topic_vec(0, 0.35, range(4, DIM)))
    for w in ANIMAL:
        add(w, topic_vec(1, 0.35, range(4, DIM)))
    for w in VEHICLE:
        add(w, topic_vec(2, 0.35, range(4, DIM)))
    for w in NATURE:
        add(w, topic_vec(3, 0.35, range(4, DIM)))
    for w in ADJECTIVES:
        add(w, topic_vec(5, 0.35, range(6, DIM)))
    for w in SINGLES:
        add(w, random_vec())
    for w in TIGHT:
        add(w, topic_vec(4, 0.15, range(5, DIM)))
    for w in UNRELATED:
        add(w, random_vec())
    add(VALID_12, random_vec())
    for w in SUBWORD:
        add(w, topic_vec(3, 0.30, range(4, DIM)))
    for w in WIKI_DICT:
        add(w, topic_vec(6, 0.15, range(7, DIM)))
    for token in GARBAGE + [INVALID_13]:
        add(token, random_vec())
    add("사과", random_vec())  # 중복 → 무시돼야 함
    return lines, ref


def write_vec_file(path: Path, lines: list[str], gzipped: bool) -> None:
    total_lines = len(lines) + 1
    payload = (f"{total_lines} {DIM}\n" + "\n".join(lines) + "\n").encode("utf-8")
    if gzipped:
        with gzip.open(path, "wb") as fh:
            fh.write(payload)
    else:
        path.write_bytes(payload)


def run_prepare(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PREPARE), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


# 300,000 × 300 float16 메모리 벤치마크용 자식 스크립트들
#   1) 자료 만들기: 프로세스의 RSS 측정에 쓰기 메모리가 섞이지 않도록 별도 프로세스로 생성
#   2) 벤치마크: 새 프로세스에서 server 를 import(프로덕션 기본 설정)하고 엔드포인트를 호출한 뒤 VmHWM 출력
BENCH_BUILD_SCRIPT = r'''
import os, sys
import numpy as np

out_dir, n, dim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(7)
vec_path = os.path.join(out_dir, "vectors.npy")
mm = np.lib.format.open_memmap(vec_path, mode="w+", dtype=np.float16, shape=(n, dim))
block = 20000
for start in range(0, n, block):
    end = min(start + block, n)
    x = rng.standard_normal((end - start, dim), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mm[start:end] = x.astype(np.float16)
mm.flush()
del mm
syl = [chr(0xAC00 + i) for i in range(6000)]
words = []
for i in range(n):
    words.append(syl[i % 100] + syl[100 + (i // 100) % 100] + syl[200 + i // 10000])
with open(os.path.join(out_dir, "words.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(words) + "\n")
print("built", n, dim)
'''

BENCH_MEASURE_SCRIPT = r'''
import json, os, sys, time

server_dir, data_dir = sys.argv[1], sys.argv[2]
os.environ["DATA_DIR"] = data_dir
os.environ.pop("API_KEY", None)
os.environ["ALLOWED_ORIGINS"] = "*"
os.environ.pop("SCAN_CHUNK_ROWS", None)
os.environ.pop("WIKI_FALLBACK", None)
sys.path.insert(0, server_dir)
t0 = time.perf_counter()
import server
server.wiki_http_get = lambda url, timeout: (404, b"")  # 벤치마크는 오프라인 고정
load_s = time.perf_counter() - t0
store = server.app.config["STORE"]
words = store.words
client = server.app.test_client()

def call(path, **qs):
    t = time.perf_counter()
    r = client.get(path, query_string=qs)
    return r.status_code, json.loads(r.get_data(as_text=True)), (time.perf_counter() - t) * 1000

st_h, health, ms_h = call("/health")
st_s, sim, ms_s = call("/api/similarity", a=words[0], b=words[7])
st_o, sim_o, ms_o = call("/api/similarity", a=words[0] + "퀴", b=words[2])
oov = {"status": st_o, "approx": sim_o.get("approx"), "method": (sim_o.get("resolve_method") or {}).get("a"), "score": sim_o.get("score")}
st_n, near, ms_n = call("/api/nearest", word=words[12345], k=10)
st_hi, hint, ms_hi = call("/api/hint", secret=words[12345], min=10, max=60)
st_c, cand, ms_c = call("/api/candidates", k=5)
mem = {}
for line in open("/proc/self/status"):
    if line.startswith(("VmHWM", "VmRSS", "RssAnon", "RssFile")):
        k, v = line.split(":", 1)
        mem[k] = round(int(v.split()[0]) / 1024.0, 1)
out = {
    "health": health,
    "sim_status": st_s, "sim_cosine": sim.get("cosine"), "sim_score": sim.get("score"),
    "oov": oov,
    "near_status": st_n, "near_count": len(near.get("neighbors", [])),
    "hint_status": st_hi, "hint": hint.get("hint"), "hint_score": hint.get("score"),
    "cand_status": st_c, "cand_k": cand.get("k"),
    "load_seconds": round(load_s, 3),
    "ms": {"health": round(ms_h, 1), "similarity": round(ms_s, 1), "nearest": round(ms_n, 1), "hint": round(ms_hi, 1), "candidates": round(ms_c, 1)},
    "mem_mb": mem,
    "vectors_type": type(store.vectors).__name__,
    "dtype": store.dtype,
}
print(json.dumps(out, ensure_ascii=False))
'''


def main() -> int:
    check = Checker()
    tmp = Path(tempfile.mkdtemp(prefix="hw-vec-test-"))
    try:
        print(f"[1/6] 합성 벡터 파일 생성 (dim={DIM}, 단어 {len(VALID_WORDS)}개) → {tmp}")
        lines, ref64 = build_synthetic_vec_lines()
        vec_gz = tmp / "mini.vec.gz"
        vec_plain = tmp / "mini.vec"
        write_vec_file(vec_gz, lines, gzipped=True)
        write_vec_file(vec_plain, lines, gzipped=False)
        data_dir = tmp / "data"
        out_npy = data_dir / "vectors.npy"

        print("[2/6] prepare_vectors.py 검증")
        res = run_prepare(
            "--input", str(vec_gz), "--output", str(out_npy),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "20",
        )
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
        check(res.returncode == 0, "gz 입력으로 prepare_vectors.py 성공 (exit 0)")
        check(out_npy.is_file(), "vectors.npy 생성됨")
        check((data_dir / "words.txt").is_file(), "words.txt 생성됨")
        check((data_dir / "meta.json").is_file(), "meta.json 생성됨")
        check(not list(data_dir.glob("*.tmp")) and not list(data_dir.glob("*.shrink")), "임시 파일이 남지 않음")
        check("완료" in res.stdout, "진행/완료 로그 출력")

        # 헤더·필터·중복·정규화·dtype 검증
        vectors16 = np.load(out_npy, mmap_mode="r", allow_pickle=False)
        check(isinstance(vectors16, np.memmap) and vectors16.mode == "r", "vectors.npy 는 mmap_mode='r' 로 읽힘")
        check(vectors16.dtype == np.float16, "vectors dtype == float16")
        check(vectors16.shape == (len(VALID_WORDS), DIM), f"shape == ({len(VALID_WORDS)}, {DIM}) (실제 {vectors16.shape})")
        words_text = (data_dir / "words.txt").read_text(encoding="utf-8")
        words = words_text.splitlines()
        check(words == VALID_WORDS, f"헤더·쓰레기·13글자·중복이 빠지고 유효 단어 {len(VALID_WORDS)}개가 순서대로 유지")
        check(words_text.endswith("\n") and "\r" not in words_text, "words.txt 는 한 줄에 한 단어(\n), 끝에 개행")
        meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        check(
            meta.get("format") == "npy-f16-v1" and meta.get("words") == len(VALID_WORDS)
            and meta.get("dims") == DIM and meta.get("dtype") == "float16",
            f"meta.json 내용 {meta}",
        )
        check(INVALID_13 not in words, "13글자 단어 제외")
        check(VALID_12 in words, "12글자 단어 유지")
        check(all(g not in words for g in GARBAGE), "ASCII·숫자·혼합·기호·비한글 제외")
        check(words.count("사과") == 1, "중복 단어는 한 번만")
        # 한국어 형용사가 명사·고유명사와 함께 필터를 통과해야 한다
        check(all(adj in words for adj in ADJECTIVES), f"형용사 8개 모두 사전에 유지: {ADJECTIVES}")
        check(all(w in words for w in FRUIT + ANIMAL + VEHICLE + NATURE), "명사·고유명사도 그대로 유지")
        norms = np.linalg.norm(np.asarray(vectors16, dtype=np.float32), axis=1)
        check(float(np.max(np.abs(norms - 1.0))) < 5e-3, f"L2 정규화 확인 (노름 오차 최대 {float(np.max(np.abs(norms - 1.0))):.5f})")
        # float16 저장 오차: 저장 전 float64 정규화 벡터와 코사인 차이 < 0.002
        worst = 0.0
        for a in VALID_WORDS[:24]:
            for b in VALID_WORDS[:24]:
                if a == b:
                    continue
                c64 = float(np.dot(ref64[a], ref64[b]))
                c16 = float(np.dot(np.asarray(vectors16[words.index(a)], dtype=np.float32), np.asarray(vectors16[words.index(b)], dtype=np.float32)))
                worst = max(worst, abs(c64 - c16))
        check(worst < 0.002, f"float16 코사인 vs float64 기준 최대 차이 {worst:.5f} < 0.002")

        # 로컬 일반 .vec 파일 입력도 같은 결과
        out_plain = tmp / "plain" / "vectors.npy"
        res_plain = run_prepare(
            "--input", str(vec_plain), "--output", str(out_plain),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "20",
        )
        check(res_plain.returncode == 0 and out_plain.is_file(), "비압축 .vec 입력도 처리")
        with open(tmp / "plain" / "words.txt", encoding="utf-8") as fh:
            check(fh.read().splitlines() == VALID_WORDS, "비압축 입력 결과 동일")

        # --max-words 조기 종료
        out_cut = tmp / "cut" / "vectors.npy"
        res_cut = run_prepare(
            "--input", str(vec_gz), "--output", str(out_cut),
            "--dim", str(DIM), "--max-words", "10", "--min-words", "5",
        )
        check(res_cut.returncode == 0, "--max-words 10 성공")
        cut_vecs = np.load(out_cut, mmap_mode="r", allow_pickle=False)
        cut_words = (tmp / "cut" / "words.txt").read_text(encoding="utf-8").splitlines()
        check(cut_vecs.shape == (10, DIM) and len(cut_words) == 10, "--max-words 10 이면 정확히 10단어(행렬도 10행으로 줄어듦)")
        check(cut_words == FRUIT[:8] + ANIMAL[:2], "상위 10단어 = 빈도순 처음 10개")
        del cut_vecs

        # 오류 처리: --min-words 미달, --dim 불일치
        res_min = run_prepare(
            "--input", str(vec_gz), "--output", str(tmp / "fail1" / "vectors.npy"),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "500",
        )
        check(
            res_min.returncode == 2 and not (tmp / "fail1" / "vectors.npy").exists()
            and not list((tmp / "fail1").glob("*")),
            "--min-words 미달 시 exit 2 + 산출물·임시파일 미생성",
        )
        res_dim = run_prepare(
            "--input", str(vec_gz), "--output", str(tmp / "fail2" / "vectors.npy"),
            "--dim", "300", "--max-words", "200", "--min-words", "20",
        )
        check(res_dim.returncode == 2 and "차원" in res_dim.stderr, "--dim 불일치 시 exit 2 + 안내")

        print("[3/6] server.py 로드 (DATA_DIR 환경변수 경유)")
        os.environ["DATA_DIR"] = str(data_dir)
        os.environ.pop("API_KEY", None)
        os.environ["ALLOWED_ORIGINS"] = "*"
        os.environ.pop("WIKI_FALLBACK", None)  # 기본값(켜짐) 확인용
        spec = importlib.util.spec_from_file_location("hidden_word_server", SERVER)
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        # 기존 OOV 테스트들은 실제 네트워크 없이 돌도록 기본 fetcher 를 404 mock 으로 바꿔 둔다.
        real_wiki_http_get = server.wiki_http_get
        wiki_calls: list[str] = []
        def _default_wiki_404(url, timeout):
            wiki_calls.append(url)
            return 404, b""
        server.wiki_http_get = _default_wiki_404
        check(server.app.config["API_KEY"] == "", "모듈 앱: API_KEY 미설정(열린 상태)")
        client = server.app.test_client()
        store = server.app.config["STORE"]
        check(isinstance(store.vectors, np.memmap) and store.vectors.mode == "r", "서버: vectors.npy 를 mmap_mode='r' memmap 으로 보관")
        check(store.dtype == "float16" and store.vectors.dtype == np.float16, "서버: 저장 dtype float16 유지(메모리로 float32 복사하지 않음)")
        check(store.vectors.shape == (len(VALID_WORDS), DIM), "서버: 벡터 shape 확인")

        # 독립 검증용 numpy 데이터 (같은 정규화)
        V = vectors16.astype(np.float32)
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        Vraw = np.asarray(vectors16, dtype=np.float32)  # float16 값을 그대로 float32 로 (서버 계산과 같은 입력)
        widx = {w: i for i, w in enumerate(words)}

        def true_cos(a: str, b: str) -> float:
            return float(np.dot(V[widx[a]], V[widx[b]]))

        def jget(resp):
            return json.loads(resp.get_data(as_text=True))

        print("[4/6] 엔드포인트 검증")
        # /health
        r = client.get("/health")
        body = jget(r)
        check(
            r.status_code == 200
            and body == {"ok": True, "words": len(VALID_WORDS), "dims": DIM, "dtype": "float16",
                         "version": "2.2.0", "oov_fallback": True, "wiki_fallback": True},
            f"/health 응답 {body}")
        check(server.__version__ == "2.2.0", "server.__version__ == 2.2.0")
        check(r.headers.get("Access-Control-Allow-Origin") == "*", "기본 CORS: Access-Control-Allow-Origin: *")
        check("application/json" in r.headers.get("Content-Type", ""), "/health JSON Content-Type")

        # OPTIONS preflight
        r = client.options("/api/similarity", headers={"Origin": "https://x.example", "Access-Control-Request-Method": "GET"})
        check(r.status_code == 204, "OPTIONS preflight → 204")
        check(r.headers.get("Access-Control-Allow-Origin") == "*", "OPTIONS 응답에 CORS 헤더")
        check("GET" in r.headers.get("Access-Control-Allow-Methods", ""), "Allow-Methods 에 GET 포함")

        # 루트 / 오류
        r = client.get("/")
        root_body = jget(r)
        check(r.status_code == 200 and root_body.get("service") == "hidden-word-similarity", "GET / 서비스 정보")
        check(root_body.get("version") == "2.2.0" and root_body.get("oov_fallback") is True and root_body.get("wiki_fallback") is True, f"GET / version 2.2.0 + oov_fallback/wiki_fallback true: {root_body.get('version')}/{root_body.get('oov_fallback')}/{root_body.get('wiki_fallback')}")
        r = client.get("/api/does-not-exist")
        body = jget(r)
        check(r.status_code == 404 and body.get("ok") is False and body.get("error") == "not_found", "없는 주소 → 404 JSON")
        r = client.post("/api/similarity")
        body = jget(r)
        check(r.status_code == 405 and body.get("ok") is False and body.get("error") == "method_not_allowed", "POST → 405 JSON")

        # /api/word
        r = client.get("/api/word/" + "사과")
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["word"] == "사과" and body["exists"] is True and body["rank"] == 1, f"/api/word/사과 → {body}")
        r = client.get("/api/word/" + "포도")
        check(jget(r)["rank"] == 2, "/api/word/포도 rank == 2 (1-based)")
        r = client.get("/api/word/" + "없는단어")
        body = jget(r)
        check(r.status_code == 200 and body["exists"] is False and body["rank"] is None, f"OOV /api/word → exists false, rank null")
        nfd = unicodedata.normalize("NFD", "사과")
        r = client.get("/api/word/" + nfd)
        body = jget(r)
        check(body["exists"] is True and body["word"] == "사과", "NFD 로 보낸 한글도 NFC 로 정규화해 조회")

        # /api/similarity
        r = client.get("/api/similarity", query_string={"a": "사과", "b": "사과"})
        body = jget(r)
        check(r.status_code == 200 and body["cosine"] == 1.0 and body["score"] == 100 and body["exists"] == {"a": True, "b": True}, "같은 단어 → cosine 1.0, score 100")
        check("사과" in r.get_data(as_text=True), "JSON 한글이 이스케이프되지 않음")
        r1 = jget(client.get("/api/similarity", query_string={"a": "사과", "b": "포도"}))
        r2 = jget(client.get("/api/similarity", query_string={"a": "포도", "b": "사과"}))
        check(r1["cosine"] == r2["cosine"] and r1["score"] == r2["score"], "대칭성: sim(a,b) == sim(b,a)")
        check(abs(r1["cosine"] - round(true_cos("사과", "포도"), 4)) < 1e-3, "cosine 이 실제 벡터 내적으로 계산됨")
        check(r1["score"] == server.cosine_to_score(r1["cosine"]), "score 가 보정 곡선과 일치")
        # v2.1.0 정확 일치 회귀 없음: 사전 단어쌍은 approx false · exact · parts [] 그대로
        check(
            r1["approx"] is False and r1["resolved"] == {"a": True, "b": True}
            and r1["resolve_method"] == {"a": "exact", "b": "exact"}
            and r1["parts"] == {"a": [], "b": []},
            f"사전 단어쌍(사과·포도)은 approx false, exact, parts [] 회귀 없음: {r1}")

        # 보정 곡선 구간 점검(합성 데이터: 같은 주제/매우 가까움/무관)
        fruit_pair = jget(client.get("/api/similarity", query_string={"a": "사과", "b": "바나나"}))
        tight_pair = jget(client.get("/api/similarity", query_string={"a": "휴대폰", "b": "핸드폰"}))
        unrelated_pair = jget(client.get("/api/similarity", query_string={"a": "사과", "b": "의자"}))
        print(f"      · 같은 주제(사과·바나나): cosine {fruit_pair['cosine']:.4f} → score {fruit_pair['score']}")
        print(f"      · 매우 가까움(휴대폰·핸드폰): cosine {tight_pair['cosine']:.4f} → score {tight_pair['score']}")
        print(f"      · 무관(사과·의자): cosine {unrelated_pair['cosine']:.4f} → score {unrelated_pair['score']}")
        check(45 <= fruit_pair["score"] <= 80, "같은 주제 단어쌍 점수 45~80")
        check(tight_pair["score"] >= 80, "매우 가까운 단어쌍 점수 80 이상")
        check(unrelated_pair["score"] <= 35, "무관한 단어쌍 점수 35 이하")

        # 모든 단어쌍: 범위 0..100, cosine -1..1
        oob = 0
        for a in words[:20]:
            for b in words[:20]:
                d = jget(client.get("/api/similarity", query_string={"a": a, "b": b}))
                if not (-1.0 <= d["cosine"] <= 1.0 and isinstance(d["score"], int) and 0 <= d["score"] <= 100):
                    oob += 1
        check(oob == 0, "단어쌍 400개 모두 cosine ∈ [-1,1], score ∈ [0,100] 정수")

        # OOV (v2.1.0): 사전에 없어도 항상 200 + 점수. exists 는 원사전 등재 여부 그대로.
        r = client.get("/api/similarity", query_string={"a": "사과", "b": "없는단어"})
        body = jget(r)
        check(
            r.status_code == 200 and body["ok"] is True and body["cosine"] is None
            and 5 <= body["score"] <= 20 and body["exists"] == {"a": True, "b": False}
            and body["missing"] == ["없는단어"],
            f"OOV(조각 없음) 유사도 → 200, cosine null, 폴백 5~20점, exists/missing 표시 {body}",
        )
        check(
            body["approx"] is True and body["resolved"] == {"a": True, "b": False}
            and body["resolve_method"] == {"a": "exact", "b": "fallback"}
            and body["parts"] == {"a": [], "b": []},
            f"OOV 응답에 approx/resolved/resolve_method/parts 포함: {body}",
        )
        r = client.get("/api/similarity", query_string={"a": "없는단어", "b": "뷁훓쀍"})
        body = jget(r)
        check(
            body["exists"] == {"a": False, "b": False} and 5 <= body["score"] <= 20
            and body["resolve_method"] == {"a": "fallback", "b": "fallback"},
            f"둘 다 OOV(폴백) 도 200 + exists false + 5~20점: {body['score']}",
        )

        # ── OOV 부분문자열(subword) 조합: 에어프라이어 → 에어 + 프라이어 ──
        r = client.get("/api/similarity", query_string={"a": "에어프라이어", "b": "튀김"})
        oov_sub = jget(r)
        check(
            r.status_code == 200 and oov_sub["exists"] == {"a": False, "b": True}
            and oov_sub["missing"] == ["에어프라이어"] and oov_sub["approx"] is True
            and oov_sub["resolved"] == {"a": True, "b": True}
            and oov_sub["resolve_method"] == {"a": "subword", "b": "exact"},
            f"OOV 합성어 에어프라이어 → subword 로 해석, approx true: {oov_sub}",
        )
        check(
            oov_sub["parts"] == {"a": ["에어", "프라이어"], "b": []},
            f"최대 부분문자열만 사용: ['에어','프라이어'] (프라이·라이어는 프라이어 안에 들어가 제외): {oov_sub['parts']}",
        )
        # 수동 계산한 길이 가중(len**2.5) 평균 벡터와 코사인이 일치하는지
        w_air, w_fry = 2 ** 2.5, 4 ** 2.5
        manual_vec = (w_air * Vraw[widx["에어"]] + w_fry * Vraw[widx["프라이어"]]) / (w_air + w_fry)
        manual_vec = manual_vec / np.linalg.norm(manual_vec)
        manual_cos = float(np.dot(manual_vec, Vraw[widx["튀김"]]))
        check(
            abs(oov_sub["cosine"] - round(max(-1.0, min(1.0, manual_cos)), 4)) < 1e-3
            and oov_sub["score"] == server.cosine_to_score(oov_sub["cosine"]),
            f"subword 코사인({oov_sub['cosine']}) = 수동 가중평균 벡터 내적({manual_cos:.4f}), 점수 보정 일치",
        )
        oov_unrelated = jget(client.get("/api/similarity", query_string={"a": "에어프라이어", "b": "의자"}))
        check(
            oov_sub["score"] >= 30 and oov_sub["score"] > oov_unrelated["score"],
            f"에어프라이어↔튀김 (같은 주제 조각) 점수 {oov_sub['score']} ≥ 30, 무관(의자) {oov_unrelated['score']} 보다 높음",
        )
        # 서로 겹치는 조각 중 짧거나 겹치는 쪽은 버리고 가장 긴 조각들만: 키위주스 → [키위, 주스] (위주 제외)
        r = client.get("/api/similarity", query_string={"a": "키위주스", "b": "키위"})
        oov_ov = jget(r)
        check(
            oov_ov["approx"] is True and oov_ov["resolve_method"]["a"] == "subword"
            and oov_ov["parts"]["a"] == ["키위", "주스"] and "위주" not in oov_ov["parts"]["a"]
            and oov_ov["score"] >= 40,
            f"겹치는 조각을 뺀 부분문자열 조합(키위주스 → [키위, 주스]): 점수 {oov_ov['score']} {oov_ov['parts']}",
        )
        # 같은 OOV 단어끼리 → 100점
        r = client.get("/api/similarity", query_string={"a": "에어프라이어", "b": "에어프라이어"})
        same_oov = jget(r)
        check(
            same_oov["score"] == 100 and same_oov["cosine"] == 1.0 and same_oov["approx"] is True
            and same_oov["exists"] == {"a": False, "b": False}
            and same_oov["resolve_method"] == {"a": "subword", "b": "subword"}
            and same_oov["parts"]["a"] == ["에어", "프라이어"],
            f"동일 OOV 단어(에어프라이어↔에어프라이어) → 100점, approx true: {same_oov}",
        )
        # 부분문자열이 서로 다른 OOV: '산비' → 음절(산+비) 평균
        r = client.get("/api/similarity", query_string={"a": "산비", "b": "산"})
        oov_syl = jget(r)
        manual_syl = Vraw[widx["산"]] + Vraw[widx["비"]]
        manual_syl = manual_syl / np.linalg.norm(manual_syl)
        manual_syl_cos = float(np.dot(manual_syl, Vraw[widx["산"]]))
        check(
            r.status_code == 200 and oov_syl["approx"] is True and oov_syl["resolved"] == {"a": True, "b": True}
            and oov_syl["resolve_method"] == {"a": "syllable", "b": "exact"}
            and oov_syl["parts"] == {"a": ["산", "비"], "b": []} and oov_syl["exists"]["a"] is False,
            f"2글자+ 조각이 없는 OOV(산비) → 음절 폴백: {oov_syl}",
        )
        check(
            abs(oov_syl["cosine"] - round(max(-1.0, min(1.0, manual_syl_cos)), 4)) < 1e-3
            and oov_syl["score"] == server.cosine_to_score(oov_syl["cosine"]),
            f"음절 평균 코사인({oov_syl['cosine']}) = 수동 계산({manual_syl_cos:.4f})",
        )
        # 완전 외계어: 뷁훓쀍 — 어떤 입력에도 오류 없이 200 + 결정적 5~20점
        r = client.get("/api/similarity", query_string={"a": "뷁훓쀍", "b": "사과"})
        alien = jget(r)
        r2 = client.get("/api/similarity", query_string={"a": "뷁훓쀍", "b": "사과"})
        check(
            r.status_code == 200 and alien["ok"] is True and alien["approx"] is True
            and alien["cosine"] is None and 5 <= alien["score"] <= 20
            and alien["exists"] == {"a": False, "b": True}
            and alien["resolved"] == {"a": False, "b": True}
            and alien["resolve_method"] == {"a": "fallback", "b": "exact"}
            and alien["parts"] == {"a": [], "b": []},
            f"외계어 뷁훓쀍↔사과 → 200, cosine null, 5~20점, fallback: {alien}",
        )
        check(jget(r2)["score"] == alien["score"], "외계어 폴백 점수는 결정적(반복해도 같은 점수)")
        r = client.get("/api/similarity", query_string={"a": "뷁훓쀍", "b": "뷁훓쀍"})
        alien_same = jget(r)
        check(
            alien_same["score"] == 100 and alien_same["approx"] is True
            and alien_same["resolve_method"] == {"a": "fallback", "b": "fallback"}
            and alien_same["resolved"] == {"a": False, "b": False},
            f"동일 외계어 뷁훓쀍↔뷁훓쀍 → 100점: {alien_same}",
        )
        r = client.get("/api/similarity", query_string={"a": "뷁훓쀍", "b": "쮑뿕"})
        alien2 = jget(r)
        check(5 <= alien2["score"] <= 20 and alien2["cosine"] is None, f"서로 다른 외계어도 5~20점: {alien2['score']}")
        r = client.get("/api/similarity", query_string={"a": "산비", "b": "뷁훓쀍"})
        mixed = jget(r)
        check(
            mixed["cosine"] is None and 5 <= mixed["score"] <= 20
            and mixed["resolved"] == {"a": True, "b": False}
            and mixed["resolve_method"] == {"a": "syllable", "b": "fallback"},
            f"한쪽만 벡터(산비) · 한쪽 폴백(뷁훓쀍) → 폴백 점수: {mixed}",
        )
        # 헬퍼 직접 호출
        check(store.resolve_word_vector("사과")["method"] == "exact" and store.resolve_word_vector("사과")["approx"] is False, "resolve_word_vector('사과') → exact")
        check(server.resolve_word_vector(store, "에어프라이어")["method"] == "subword", "모듈 헬퍼 resolve_word_vector(store, word) 동작")
        check(store.resolve_word_vector("에어프라이어") is store.resolve_word_vector("에어프라이어"), "OOV 해석은 캐시되어 같은 객체를 돌려줌")
        check(server.fallback_pair_score("사과", "사과") == 100 and 5 <= server.fallback_pair_score("뷁훓쀍", "사과") <= 20, "fallback_pair_score: 동일 100 · 무관 5~20")
        r = client.get("/api/similarity", query_string={"a": "사과"})
        body = jget(r)
        check(r.status_code == 400 and body["ok"] is False and body["error"] == "bad_request", "b 누락 → 400 bad_request")

        # ── v2.2.0: OOV 위키백과 요약 보강 (가짜 HTTP 응답) ──
        print("      · 위키백과 보강(v2.2.0) mock 검증")
        check(
            server.WIKI_REQUEST_TIMEOUT_SECONDS <= 2.0 and server.WIKI_TOTAL_BUDGET_SECONDS <= 3.5
            and server.WIKI_CACHE_MAX == 512 and 600 <= server.WIKI_NEG_TTL_SECONDS <= 3600,
            f"위키 설정: 요청 타임아웃 {server.WIKI_REQUEST_TIMEOUT_SECONDS}s · 총 예산 {server.WIKI_TOTAL_BUDGET_SECONDS}s · 캐시 {server.WIKI_CACHE_MAX} · 음수 TTL {server.WIKI_NEG_TTL_SECONDS:.0f}s",
        )
        # 1) 정확 일치 단어는 위키백과를 절대 부르지 않는다
        wiki_calls.clear()
        exact_pair = jget(client.get("/api/similarity", query_string={"a": "사과", "b": "포도"}))
        check(
            len(wiki_calls) == 0 and exact_pair["resolve_method"] == {"a": "exact", "b": "exact"}
            and exact_pair["approx"] is False and exact_pair["parts"] == {"a": [], "b": []},
            "정확 일치(사과·포도)는 위키백과 API 미호출 · exact/approx false 유지",
        )
        # 2) mock 위키백과 응답
        WIKI_PAGES = {
            "뉴진스": {
                "title": "뉴진스",
                "description": "대한민국의 4인조 걸 그룹",
                "extract": "뉴진스는 대한민국의 걸그룹이다. 아이돌 그룹으로 활동하며 음악을 한다.",
            },
        }
        wiki_fetch_log: list[tuple[str, float]] = []

        def fake_wiki_fetch(url, timeout):
            wiki_fetch_log.append((url, timeout))
            if url.startswith(server.WIKI_SUMMARY_URL):
                title = urllib.parse.unquote(url[len(server.WIKI_SUMMARY_URL):])
                page = WIKI_PAGES.get(title)
                if page is not None:
                    return 200, json.dumps(page, ensure_ascii=False).encode("utf-8")
                return 404, b""
            if url.startswith(server.WIKI_SEARCH_URL):
                return 200, json.dumps({"query": {"search": []}}, ensure_ascii=False).encode("utf-8")
            return 404, b""

        app_wiki = server.create_app(data_dir=str(data_dir), wiki_fallback=True, wiki_fetcher=fake_wiki_fetch)
        wclient = app_wiki.test_client()
        wstore = app_wiki.config["STORE"]
        wh = jget(wclient.get("/health"))
        wr = jget(wclient.get("/"))
        check(
            wh.get("version") == "2.2.0" and wh.get("oov_fallback") is True and wh.get("wiki_fallback") is True
            and wr.get("wiki_fallback") is True and "wiki" in wr.get("oov_methods", []),
            f"위키 앱 /health·/ 표시: {wh} / {wr.get('oov_methods')}",
        )
        # v2.1.0 과 같은 비활성 앱에서의 기준 점수
        app_old = server.create_app(data_dir=str(data_dir), wiki_fallback=False)
        old_pair = jget(app_old.test_client().get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"}))
        check(
            old_pair["resolve_method"] == {"a": "fallback", "b": "exact"} and old_pair["score"] <= 20,
            f"위키 비활성(구 v2.1.0): 뉴진스↔아이돌 fallback 점수 {old_pair['score']}",
        )
        # 3) 위키 요약으로 뉴진스 ↔ 아이돌 점수 상승
        r = wclient.get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"})
        new_pair = jget(r)
        check(
            r.status_code == 200 and new_pair["resolve_method"] == {"a": "wiki", "b": "exact"}
            and new_pair["exists"] == {"a": False, "b": True} and new_pair["missing"] == ["뉴진스"]
            and new_pair["approx"] is True and new_pair["resolved"] == {"a": True, "b": True},
            f"OOV 뉴진스 → method wiki, approx true, exists/missing 그대로: {new_pair['resolve_method']}",
        )
        check(
            new_pair["score"] >= 80 and new_pair["score"] > old_pair["score"] + 40,
            f"뉴진스↔아이돌 점수 상승: v2.1.0 {old_pair['score']} → v2.2.0 {new_pair['score']} (cosine {new_pair['cosine']})",
        )
        check(
            new_pair["cosine"] is not None and new_pair["score"] == server.cosine_to_score(new_pair["cosine"]),
            f"wiki 점수 보정 곡선 일치: cosine {new_pair['cosine']} → {new_pair['score']}",
        )
        wp = new_pair["parts"]["a"]
        check(
            1 <= len(wp) <= 5 and wp[0] in ("대한민국", "그룹", "걸그룹")
            and "걸그룹" in wp and "아이돌" in wp and new_pair["parts"]["b"] == []
            and all(p in words for p in wp),
            f"wiki parts는 실제 조합 키워드 최대 5개: {wp}",
        )
        check(
            len(wiki_fetch_log) >= 1
            and wiki_fetch_log[0][0] == server.WIKI_SUMMARY_URL + urllib.parse.quote("뉴진스", safe="")
            and "%EB%89%B4%EC%A7%84%EC%8A%A4" in wiki_fetch_log[0][0]
            and 0 < wiki_fetch_log[0][1] <= 2.0,
            f"위키 요약 URL urlencoded · 타임아웃 ≤ 2.0s: {wiki_fetch_log[0]}",
        )
        # 4) 캐시 적중 — 같은 단어 재질의는 위키 API 재호출 없음
        calls_after_first = len(wiki_fetch_log)
        again = jget(wclient.get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"}))
        check(
            len(wiki_fetch_log) == calls_after_first and again["score"] == new_pair["score"]
            and again["resolve_method"]["a"] == "wiki" and again["parts"]["a"] == wp,
            f"같은 단어 재질의 → 캐시 적중(위키 API {calls_after_first}회 그대로, 점수 {again['score']})",
        )
        wentry = wstore._wiki_cache.get("뉴진스")
        check(
            wentry is not None and wentry["status"] == "hit" and wentry["expires"] - time.monotonic() > 5000,
            "위키 성공 캐시 항목 저장(LRU)",
        )
        near_wiki = jget(wclient.get("/api/nearest", query_string={"word": "뉴진스", "k": 3}))
        check(
            near_wiki["ok"] is True and near_wiki["approx"] is True and near_wiki["resolve_method"] == "wiki"
            and near_wiki["parts"] == wp and near_wiki["neighbors"][0]["word"] in WIKI_DICT,
            f"OOV 뉴진스 nearest → wiki 벡터로 이운 계산: {near_wiki['neighbors'][0]['word']} {near_wiki['neighbors'][0]['score']}",
        )
        # 5) 404 → 기존 subword 폴백 + 음수 캐시 TTL
        wiki_fetch_log.clear()
        r404 = jget(wclient.get("/api/similarity", query_string={"a": "에어프라이어", "b": "튀김"}))
        check(
            r404["resolve_method"] == {"a": "subword", "b": "exact"}
            and r404["parts"]["a"] == ["에어", "프라이어"] and r404["approx"] is True
            and r404["score"] == oov_sub["score"],
            f"위키 404 → subword 폴백(점수 v2.1.0과 동일 {r404['score']}): {r404['resolve_method']}",
        )
        neg = wstore._wiki_cache.get("에어프라이어")
        check(
            neg is not None and neg["status"] == "miss"
            and 0 < neg["expires"] - time.monotonic() <= server.WIKI_NEG_TTL_SECONDS + 1,
            f"위키 404 음수 캐시 TTL 저장: {neg['expires'] - time.monotonic():.0f}s 남음",
        )
        calls_404 = len(wiki_fetch_log)
        r404_again = jget(wclient.get("/api/similarity", query_string={"a": "에어프라이어", "b": "튀김"}))
        check(
            len(wiki_fetch_log) == calls_404 and r404_again["score"] == r404["score"],
            "404 음수 캐시 재질의 → 위키 재호출 없음",
        )
        # 6) 타임아웃 예외 → subword 폴백 (fail-open)
        timeout_calls: list[str] = []

        def timeout_fetch(url, timeout):
            timeout_calls.append(url)
            raise TimeoutError("mock wiki timeout")

        app_timeout = server.create_app(data_dir=str(data_dir), wiki_fallback=True, wiki_fetcher=timeout_fetch)
        tpair = jget(app_timeout.test_client().get("/api/similarity", query_string={"a": "키위주스", "b": "키위"}))
        check(
            tpair["resolve_method"] == {"a": "subword", "b": "exact"}
            and tpair["parts"]["a"] == ["키위", "주스"] and tpair["approx"] is True
            and len(timeout_calls) >= 1,
            f"위키 타임아웃 예외 → 예외 없이 subword 폴백: {tpair['resolve_method']} {tpair['score']}점",
        )
        # 7) 404 → MediaWiki search 1회 → 제목 유사도 일치 시만 요약 재조회
        search_log: list[str] = []

        def search_fetch(url, timeout):
            search_log.append(url)
            if url.startswith(server.WIKI_SUMMARY_URL):
                title = urllib.parse.unquote(url[len(server.WIKI_SUMMARY_URL):])
                if title == "뉴진스":
                    return 404, b""
                if title == "뉴진스 (아이돌)":
                    page = {"title": "뉴진스 (아이돌)", "description": "대한민국의 걸 그룹",
                            "extract": "뉴진스는 대한민국의 걸그룹이다."}
                    return 200, json.dumps(page, ensure_ascii=False).encode("utf-8")
            if url.startswith(server.WIKI_SEARCH_URL):
                return 200, json.dumps({"query": {"search": [{"title": "뉴진스 (아이돌)"}]}}, ensure_ascii=False).encode("utf-8")
            return 404, b""

        app_search = server.create_app(data_dir=str(data_dir), wiki_fallback=True, wiki_fetcher=search_fetch)
        spair = jget(app_search.test_client().get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"}))
        check(
            spair["resolve_method"]["a"] == "wiki" and spair["score"] >= 80
            and any("srsearch=" in u and "list=search" in u for u in search_log)
            and any(urllib.parse.quote("뉴진스 (아이돌)", safe="") in u for u in search_log),
            f"요약 404 → search 1회 → 제목 일치 시 요약 재조회: {spair['score']}점",
        )

        def search_mismatch(url, timeout):
            if url.startswith(server.WIKI_SEARCH_URL):
                return 200, json.dumps({"query": {"search": [{"title": "뉴욕"}]}}, ensure_ascii=False).encode("utf-8")
            return 404, b""

        app_mis = server.create_app(data_dir=str(data_dir), wiki_fallback=True, wiki_fetcher=search_mismatch)
        mres = jget(app_mis.test_client().get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"}))
        check(
            mres["resolve_method"]["a"] == "fallback" and mres["score"] <= 20,
            f"검색 제목이 단어와 전혀 다르면 무시하고 기존 폴백 유지: {mres['resolve_method']} {mres['score']}점",
        )
        # 8) WIKI_FALLBACK=0 → 미호출 · 비활성 표시, 기본값은 켜짐
        no_calls: list[str] = []

        def never_fetch(url, timeout):
            no_calls.append(url)
            raise AssertionError("WIKI_FALLBACK=0 인데 위키를 호출함")

        os.environ["WIKI_FALLBACK"] = "0"
        try:
            app_off = server.create_app(data_dir=str(data_dir), wiki_fetcher=never_fetch)
            off_client = app_off.test_client()
            off_health = jget(off_client.get("/health"))
            off_root = jget(off_client.get("/"))
            off_pair = jget(off_client.get("/api/similarity", query_string={"a": "뉴진스", "b": "아이돌"}))
            check(
                app_off.config["WIKI_FALLBACK"] is False and off_health.get("wiki_fallback") is False
                and off_root.get("wiki_fallback") is False,
                "WIKI_FALLBACK=0 → /health·/ wiki_fallback false",
            )
            check(
                off_pair["resolve_method"] == {"a": "fallback", "b": "exact"} and len(no_calls) == 0,
                "WIKI_FALLBACK=0 이면 위키 API 미호출 · 기존 폴백 경로",
            )
        finally:
            os.environ.pop("WIKI_FALLBACK", None)
        app_default = server.create_app(data_dir=str(data_dir), load_now=False)
        check(app_default.config["WIKI_FALLBACK"] is True, "WIKI_FALLBACK 미설정 시 기본 켜짐(1)")
        # 9) LRU 캐시 최대 512개
        app_lru = server.create_app(data_dir=str(data_dir), wiki_fallback=True, wiki_fetcher=lambda url, timeout: (404, b""))
        lru_store = app_lru.config["STORE"]
        for i in range(server.WIKI_CACHE_MAX + 5):
            lru_store._resolve_via_wiki(f"없는위키단어{i}")
        check(
            len(lru_store._wiki_cache) == server.WIKI_CACHE_MAX
            and "없는위키단어0" not in lru_store._wiki_cache
            and f"없는위키단어{server.WIKI_CACHE_MAX + 4}" in lru_store._wiki_cache,
            f"위키 캐시 LRU 최대 {server.WIKI_CACHE_MAX}개 유지(가장 오래된 항목 제거)",
        )
        # 10) 위키 HTTP 요청: User-Agent 기능 기반 · 타임아웃 전달 · urlencoded
        captured_ua: dict = {}

        class _FakeWikiResponse:
            status = 200
            def __init__(self, payload):
                self._payload = payload
            def read(self, n=-1):
                return self._payload
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        def fake_urlopen(req, timeout=None):
            captured_ua["url"] = req.full_url
            headers_lower = {str(k).lower(): v for k, v in req.header_items()}
            captured_ua["ua"] = headers_lower.get("user-agent")
            captured_ua["timeout"] = timeout
            payload = {"title": "뉴진스", "description": "대한민국의 걸그룹", "extract": "뉴진스는 걸그룹이다."}
            return _FakeWikiResponse(json.dumps(payload, ensure_ascii=False).encode("utf-8"))

        real_urlopen = server.urllib.request.urlopen
        server.urllib.request.urlopen = fake_urlopen
        try:
            wstatus, wbody = real_wiki_http_get(server.WIKI_SUMMARY_URL + urllib.parse.quote("뉴진스", safe=""), 1.5)
        finally:
            server.urllib.request.urlopen = real_urlopen
        check(
            wstatus == 200 and wbody
            and captured_ua.get("ua") == server.WIKI_USER_AGENT
            and captured_ua.get("ua", "").startswith("HiddenWordSimilarityServer/2.2")
            and "pickle" not in captured_ua.get("ua", "").lower()
            and captured_ua.get("timeout") == 1.5,
            f"위키 HTTP User-Agent/타임아웃: {captured_ua.get('ua')} · timeout {captured_ua.get('timeout')}s",
        )
        check(
            captured_ua.get("url", "").endswith(urllib.parse.quote("뉴진스", safe=""))
            and "%EB%89%B4%EC%A7%84%EC%8A%A4" in captured_ua.get("url", ""),
            f"위키 요약 URL 한글 urlencoded: {captured_ua.get('url')}",
        )
        # 위키 앱의 뒤따르는 기존 테스트를 위해 기본 mock 으로 복귀(이미 전역 패치 상태)
        check(server.wiki_http_get is _default_wiki_404, "기존 OOV 테스트용 기본 404 mock 유지")

        # /api/nearest
        r = client.get("/api/nearest", query_string={"word": "사과", "k": 3})
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["word"] == "사과" and body["k"] == 3 and len(body["neighbors"]) == 3, "/api/nearest k=3 → 이웃 3개")
        neigh = body["neighbors"]
        check(all(set(n.keys()) == {"word", "cosine", "score", "rank"} for n in neigh), "이웃 항목 키: word, cosine, score, rank")
        check(all(n["word"] != "사과" for n in neigh), "이웃에 자기 자신 없음")
        check(all(n["word"] in FRUIT for n in neigh), "사과의 이웃은 모두 과일 그룹")
        check(neigh[0]["cosine"] >= neigh[-1]["cosine"], "이웃은 cosine 내림차순")
        # 독립 계산과 1등 일치
        sims = [(float(np.dot(V[widx["사과"]], V[i])), i) for i in range(len(words)) if i != widx["사과"]]
        best_cos, best_i = max(sims)
        check(neigh[0]["word"] == words[best_i] and abs(neigh[0]["cosine"] - round(best_cos, 4)) < 1e-3, "nearest 1등이 실제 최근접 이웃과 일치")
        check(all(neigh[j]["score"] >= neigh[j + 1]["score"] for j in range(len(neigh) - 1)), "이웃 score 도 내림차순")
        r = client.get("/api/nearest", query_string={"word": "없는단어"})
        body = jget(r)
        check(r.status_code == 404 and body["error"] == "word_not_found", "벡터를 못 만드는 OOV nearest → 404 word_not_found")
        # v2.1.0: 조각으로 벡터를 만드는 OOV 는 nearest 도 계산
        r = client.get("/api/nearest", query_string={"word": "에어프라이어", "k": 3})
        near_oov = jget(r)
        check(
            r.status_code == 200 and near_oov["ok"] is True and near_oov["approx"] is True
            and near_oov["resolve_method"] == "subword" and near_oov["parts"] == ["에어", "프라이어"]
            and near_oov["k"] == 3 and len(near_oov["neighbors"]) == 3,
            f"OOV 에어프라이어 nearest → 200, approx true, 이운 3개: {near_oov}",
        )
        check(
            near_oov["neighbors"][0]["word"] == "프라이어" and near_oov["neighbors"][0]["score"] >= 95,
            f"에어프라이어 최근접 이운은 조각 프라이어(>=95%%): {near_oov['neighbors'][0]}",
        )
        check(
            all(set(n.keys()) == {"word", "cosine", "score", "rank"} for n in near_oov["neighbors"]),
            "OOV nearest 이운 항목 키도 word, cosine, score, rank 그대로",
        )
        r = client.get("/api/nearest", query_string={"word": "산비", "k": 2})
        near_syl = jget(r)
        check(
            r.status_code == 200 and near_syl["approx"] is True and near_syl["resolve_method"] == "syllable"
            and near_syl["parts"] == ["산", "비"] and len(near_syl["neighbors"]) == 2,
            f"음절 OOV 산비 nearest → 200, approx true: {near_syl}",
        )
        r = client.get("/api/nearest", query_string={"word": "뷁훓쀍", "k": 3})
        check(r.status_code == 404 and jget(r)["error"] == "word_not_found", "외계어 nearest → 404 word_not_found")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": 3})
        body = jget(r)
        check(body.get("approx") is False and body.get("resolve_method") == "exact" and body.get("parts") == [], "사전 단어 nearest 는 approx false · exact 유지")
        r = client.get("/api/nearest")
        check(r.status_code == 400, "nearest word 누락 → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": "0"})
        check(r.status_code == 400, "nearest k=0 → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": "abc"})
        check(r.status_code == 400, "nearest k=abc → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": 3, "key": "x"})
        check(r.status_code == 200, "열린 서버에서는 key 파라미터 무시")

        # 청크 스캔 정확도: chunk 크기를 바꿔도 전체 행렬 스캔 결과가 같아야 한다
        apple_idx = widx["사과"]
        full_scores = store.scan_scores(apple_idx, chunk_rows=len(words))
        max_chunk_diff = 0.0
        for chunk_rows in (1, 2, 3, 7, 16, len(words)):
            part = store.scan_scores(apple_idx, chunk_rows=chunk_rows)
            max_chunk_diff = max(max_chunk_diff, float(np.max(np.abs(part - full_scores))))
        check(max_chunk_diff < 1e-5, f"chunked nearest 스캔 == 전체 행렬 스캔 (최대 차이 {max_chunk_diff:.2e} < 1e-5)")
        check(max_chunk_diff < 1e-6, f"chunk 크기 1·2·3·7·16·전체 모두 float32 1 ulp 이내로 동일 ({max_chunk_diff:.2e})")
        ref_scores = Vraw @ Vraw[apple_idx]
        check(float(np.max(np.abs(full_scores - ref_scores))) < 1e-5, f"scan_scores 가 float32 참조 행렬곱(Vraw @ Vraw[i])과 일치 (최대 차이 {float(np.max(np.abs(full_scores - ref_scores))):.2e})")

        # API nearest 결과도 chunk 크기와 무관하게 동일(단어·cosine·score·rank)
        base_nearest = jget(client.get("/api/nearest", query_string={"word": "사과", "k": 5}))
        old_chunk = store.scan_chunk_rows
        same_api_chunks = True
        try:
            for chunk_rows in (1, 3, 7):
                store.scan_chunk_rows = chunk_rows
                got = jget(client.get("/api/nearest", query_string={"word": "사과", "k": 5}))
                if got["neighbors"] != base_nearest["neighbors"]:
                    same_api_chunks = False
        finally:
            store.scan_chunk_rows = old_chunk
        check(same_api_chunks, "nearest API 결과가 chunk 크기(1·3·7)와 무관하게 동일")

        # 형용사도 힌트·유사도 채점 대상으로 그대로 쓰인다 (한국어 형용사 8개)
        adj_pair = jget(client.get("/api/similarity", query_string={"a": "뜨거운", "b": "차가운"}))
        check(adj_pair["exists"] == {"a": True, "b": True} and adj_pair["cosine"] is not None, f"형용사 쌍 채점 가능: 뜨거운↔차가운 {adj_pair['cosine']} → {adj_pair['score']}")
        adj_nearest = jget(client.get("/api/nearest", query_string={"word": "뜨거운", "k": 3}))
        check(adj_nearest.get("ok") is True and all(n["word"] in ADJECTIVES for n in adj_nearest["neighbors"]), "형용사 nearest 이웃도 형용사 그룹에서 나옴")

        # /api/candidates
        eligible_expected = [w for w in VALID_WORDS if server.is_everyday_candidate(w)]
        E = len(eligible_expected)
        kmax = min(E, 50)
        r = client.get("/api/candidates", query_string={"k": kmax})
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["k"] == kmax and len(body["words"]) == kmax, f"candidates k={kmax} → 일상 단어 {kmax}개")
        check(len(set(body["words"])) == kmax and set(body["words"]).issubset(eligible_expected), "candidates 중복 없음 · 모두 기대한 일상 단어 집합 안")
        check(all(server.is_everyday_candidate(w) for w in body["words"]), "candidates 모두 일상 단어 필터 통과(2~6글자)")
        check(all(w not in SINGLES for w in body["words"]), "한 글자 단어는 candidates 에서 제외")
        check(VALID_12 not in body["words"], "12글자 단어는 candidates 에서 제외")
        check(all(item["word"] == body["words"][i] and item["rank"] == body["items"][i]["rank"] for i, item in enumerate(body["items"])), "items 와 words 순서 일치")
        r = client.get("/api/candidates", query_string={"k": 5})
        body = jget(r)
        check(r.status_code == 200 and len(body["words"]) == 5 and 0 < body["k"] == 5, "candidates 기본 k=5")
        check(len(jget(client.get("/api/candidates", query_string={"k": 5}))["words"]) == 5, "candidates 반복 호출 가능")
        r = client.get("/api/candidates", query_string={"k": 10, "pool": 10})
        body = jget(r)
        first10 = set(VALID_WORDS[:10])
        check(r.status_code == 200 and body["pool"] == 10 and set(body["words"]).issubset(first10) and len(body["words"]) == 10, "pool=10 → 빈도 상위 10단어 안에서만")
        r = client.get("/api/candidates", query_string={"k": 50, "exclude": "사과,포도,바나나"})
        body = jget(r)
        check(all(w not in {"사과", "포도", "바나나"} for w in body["words"]) and len(body["words"]) == min(50, E - 3), "exclude 단어 제외")
        r = client.get("/api/candidates", query_string={"k": 0})
        check(r.status_code == 400, "candidates k=0 → 400")
        r = client.get("/api/candidates", query_string={"k": 5, "pool": 9999})
        check(r.status_code == 400, "candidates pool>전체 → 400")

        # /api/hint (60~80 구간은 합성 데이터에서 과일 그룹만 들어간다)
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 60, "max": 80})
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["secret"] == "사과", "hint 기본 호출 성공")
        check("hint" in body and body["hint"] != "사과", "hint 단어가 비밀 단어와 다름")
        check(60 <= body["score"] <= 80, f"hint 점수({body['score']})가 요청 구간 60~80 안")
        check(body["hint"] in FRUIT, "hint 단어는 사과와 같은 과일 그룹")
        check(abs(body["cosine"] - round(true_cos("사과", body["hint"]), 4)) < 1e-3, "hint cosine 이 실제 벡터 계산과 일치")
        check(body["score"] == server.cosine_to_score(body["cosine"]), "hint score 가 cos 에서 나온 보정 값")
        check(body["rank"] == widx[body["hint"]] + 1, "hint rank 1-based")
        check("사과" in body["excluded"], "excluded 에 secret 포함")
        # 여러 번 호출해도 항상 구간 안
        ok_band = True
        for _ in range(15):
            d = jget(client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80}))
            if not (d["ok"] and 40 <= d["score"] <= 80 and d["hint"] != "사과"):
                ok_band = False
        check(ok_band, "hint 15회 반복 모두 구간 안 유지")
        # exclude 로 하나만 남기기 (사과와 감귤 외 모든 단어를 제외)
        others = [w for w in FRUIT if w != "사과"]
        keep_word = others[-1]
        exclude_but = [w for w in VALID_WORDS if w not in ("사과", keep_word)]
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "exclude": ",".join(exclude_but)})
        body = jget(r)
        check(r.status_code == 200 and body["hint"] == keep_word and body["candidates"] == 1, f"exclude 후 남은 단 하나가 hint ({keep_word})")
        # 구간 밖 단어 하나만 남기고 전부 제외 → 404 + closest_outside_band
        outside_word = next(
            w for w in VALID_WORDS
            if w != "사과" and not (40 <= jget(client.get("/api/similarity", query_string={"a": "사과", "b": w}))["score"] <= 80)
        )
        exclude_but_outside = [w for w in VALID_WORDS if w not in ("사과", outside_word)]
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "exclude": ",".join(exclude_but_outside)})
        body = jget(r)
        check(r.status_code == 404 and body["ok"] is False and body["error"] == "no_hint_in_band" and body["candidates"] == 0, "구간 후보 전부 제외 → 404 no_hint_in_band")
        check(
            body.get("closest_outside_band", {}).get("word") == outside_word
            and 0 <= body["closest_outside_band"]["score"] <= 100,
            f"404 응답에 closest_outside_band 안내 포함 ({outside_word})",
        )
        # 불가능한 구간
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 99, "max": 100})
        body = jget(r)
        check(r.status_code == 404 and body["error"] == "no_hint_in_band", "후보 없는 구간(99~100) → 404")
        # strategy=top / middle / 잘못된 값
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "strategy": "top"})
        body = jget(r)
        check(r.status_code == 200 and body["strategy"] == "top" and 40 <= body["score"] <= 80, "strategy=top → 구간 최고점")
        band_scores = [
            jget(client.get("/api/similarity", query_string={"a": "사과", "b": w}))["score"]
            for w in VALID_WORDS if w != "사과"
        ]
        band_scores = [s for s in band_scores if 40 <= s <= 80]
        check(len(band_scores) > 0 and body["score"] == max(band_scores), f"strategy=top 점수가 구간 안 실제 최고점과 일치 ({body['score']} = {max(band_scores)})")
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "strategy": "middle"})
        body_mid = jget(r)
        check(r.status_code == 200 and body_mid["strategy"] == "middle" and 40 <= body_mid["score"] <= 80, "strategy=middle 동작")
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "strategy": "weird"})
        check(r.status_code == 400, "strategy 잘못된 값 → 400")
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 80, "max": 40})
        check(r.status_code == 400, "min > max → 400")
        r = client.get("/api/hint")
        check(r.status_code == 400, "secret 누락 → 400")
        r = client.get("/api/hint", query_string={"secret": "없는단어"})
        body = jget(r)
        check(r.status_code == 404 and body["error"] == "word_not_found", "벡터를 못 만드는 OOV secret → 404")
        # v2.1.0: 조각으로 벡터를 만드는 OOV secret → hint 도 계산 (approx true)
        r = client.get("/api/hint", query_string={"secret": "에어프라이어", "min": 40, "max": 94})
        hint_oov = jget(r)
        check(
            r.status_code == 200 and hint_oov["ok"] is True and hint_oov["approx"] is True
            and hint_oov["resolve_method"] == "subword" and hint_oov["parts"] == ["에어", "프라이어"]
            and hint_oov["secret"] == "에어프라이어" and hint_oov["hint"] in words
            and hint_oov["hint"] != "에어프라이어" and 40 <= hint_oov["score"] <= 94,
            f"OOV 에어프라이어 hint → 200, approx true, 구간 안 점수: {hint_oov}",
        )
        manual_hint_cos = float(np.dot(manual_vec, Vraw[widx[hint_oov["hint"]]]))
        check(
            abs(hint_oov["cosine"] - round(max(-1.0, min(1.0, manual_hint_cos)), 4)) < 1e-3
            and hint_oov["score"] == server.cosine_to_score(hint_oov["cosine"]),
            f"OOV hint 코사인({hint_oov['cosine']}) = subword 벡터 수동 계산({manual_hint_cos:.4f}), 점수 보정 일치",
        )
        r = client.get("/api/hint", query_string={"secret": "산비", "min": 20, "max": 98})
        hint_syl = jget(r)
        check(
            r.status_code == 200 and hint_syl["ok"] is True and hint_syl["approx"] is True
            and hint_syl["resolve_method"] == "syllable" and 20 <= hint_syl["score"] <= 98,
            f"음절 OOV 산비 hint → 200, approx true: {hint_syl.get('hint')} {hint_syl.get('score')}",
        )
        r = client.get("/api/hint", query_string={"secret": "뷁훓쀍"})
        check(r.status_code == 404 and jget(r)["error"] == "word_not_found", "외계어 secret hint → 404")
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80})
        check(jget(r).get("approx") is False and jget(r).get("resolve_method") == "exact", "사전 단어 hint 는 approx false · exact 유지")

        print("[5/6] API_KEY · ALLOWED_ORIGINS · 데이터 없음 검증")
        # 5a. API_KEY + 출처 제한
        app_locked = server.create_app(
            data_dir=str(data_dir),
            api_key="s3cr3t-key",
            allowed_origins="https://allowed.example, https://second.example",
        )
        locked = app_locked.test_client()
        check(app_locked.config["API_KEY"] == "s3cr3t-key", "create_app(api_key=...) 적용")
        r = locked.get("/health")
        check(r.status_code == 200, "API_KEY 설정 시에도 /health 는 열려 있음")
        r = locked.get("/api/similarity", query_string={"a": "사과", "b": "포도"})
        body = jget(r)
        check(r.status_code == 401 and body["ok"] is False and body["error"] == "unauthorized", "키 없이 API 호출 → 401 unauthorized")
        check(r.headers.get("WWW-Authenticate") == "Bearer", "401 에 WWW-Authenticate: Bearer")
        r = locked.get("/api/similarity", query_string={"a": "사과", "b": "포도"}, headers={"Authorization": "Bearer wrong-key"})
        check(r.status_code == 401, "틀린 Bearer 키 → 401")
        r = locked.get("/api/similarity", query_string={"a": "사과", "b": "포도"}, headers={"Authorization": "Bearer s3cr3t-key"})
        check(r.status_code == 200 and jget(r)["ok"] is True, "Authorization: Bearer 올바른 키 → 200")
        r = locked.get("/api/similarity", query_string={"a": "사과", "b": "포도"}, headers={"X-API-Key": "s3cr3t-key"})
        check(r.status_code == 200, "X-API-Key 헤더 → 200")
        r = locked.get("/api/similarity", query_string={"a": "사과", "b": "포도", "key": "s3cr3t-key"})
        check(r.status_code == 200, "?key= 쿼리 → 200")
        r = locked.get("/", headers={"Origin": "https://allowed.example"})
        check(r.headers.get("Access-Control-Allow-Origin") == "https://allowed.example", "허용 출처 Origin 그대로 응답")
        r = locked.get("/health", headers={"Origin": "https://evil.example"})
        check(r.headers.get("Access-Control-Allow-Origin") is None, "허용되지 않은 출처에는 CORS 헤더 없음")
        r = locked.options("/api/similarity", headers={"Origin": "https://allowed.example", "Access-Control-Request-Method": "GET"})
        check(r.status_code == 204 and r.headers.get("Access-Control-Allow-Origin") == "https://allowed.example", "잠긴 서버 OPTIONS preflight → 204 + 허용 출처")
        r = locked.options("/api/similarity", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
        check(r.status_code == 204 and r.headers.get("Access-Control-Allow-Origin") is None, "잘못된 출처 preflight → 204 이지만 CORS 헤더 없음")
        r = locked.get("/health", headers={"Origin": "https://evil.example"})
        check(r.headers.get("Vary") is None or "Origin" not in r.headers.get("Vary", ""), "허용되지 않은 출처에는 Vary: Origin 없음")

        # 5b. 환경변수로 만든 앱
        os.environ["API_KEY"] = "env-key-123"
        os.environ["ALLOWED_ORIGINS"] = "https://env.example"
        try:
            app_env = server.create_app()
            env_client = app_env.test_client()
            check(jget(env_client.get("/api/word/사과"))["error"] == "unauthorized", "환경변수 API_KEY 적용")
            r = env_client.get("/api/word/사과", headers={"Authorization": "Bearer env-key-123", "Origin": "https://env.example"})
            check(r.status_code == 200 and r.headers.get("Access-Control-Allow-Origin") == "https://env.example", "환경변수 키·출처 적용")
        finally:
            os.environ.pop("API_KEY", None)
            os.environ["ALLOWED_ORIGINS"] = "*"

        # 5c. 벡터 파일이 없을 때
        app_empty = server.create_app(data_dir=str(tmp / "no-such-dir"), load_now=True)
        empty_client = app_empty.test_client()
        r = empty_client.get("/health")
        body = jget(r)
        check(r.status_code == 503 and body["ok"] is False and body["error"] == "vectors_not_loaded", "벡터 없음 → /health 503 vectors_not_loaded")
        check("prepare_vectors.py" in body["message"], "503 메시지에 prepare_vectors.py 안내 포함")
        r = empty_client.get("/api/similarity", query_string={"a": "사과", "b": "포도"})
        check(r.status_code == 503 and jget(r)["error"] == "vectors_not_loaded", "벡터 없음 → API 503")

        # 5d. SCAN_CHUNK_ROWS 환경변수
        os.environ["SCAN_CHUNK_ROWS"] = "3"
        try:
            app_chunk = server.create_app(data_dir=str(data_dir))
            check(app_chunk.config["STORE"].scan_chunk_rows == 3, "SCAN_CHUNK_ROWS 환경변수가 scan_chunk_rows 에 반영")
            got = jget(app_chunk.test_client().get("/api/nearest", query_string={"word": "사과", "k": 5}))
            check(got["neighbors"] == base_nearest["neighbors"], "SCAN_CHUNK_ROWS=3 app 도 nearest 결과 동일")
        finally:
            os.environ.pop("SCAN_CHUNK_ROWS", None)

        # 5e. 예전 형식: 압축 npz 만 있으면 503 + 새 형식 안내, .npz 이름의 npy 내용은 호환 로드
        legacy_dir = tmp / "legacy"
        legacy_dir.mkdir()
        with open(legacy_dir / "vectors.npz", "wb") as fh:
            np.savez_compressed(fh, vectors=np.asarray(vectors16, dtype=np.float16), words=np.array(words))
        app_legacy = server.create_app(data_dir=str(legacy_dir), load_now=True)
        r = app_legacy.test_client().get("/health")
        body = jget(r)
        check(r.status_code == 503 and "vectors.npy" in body.get("message", ""), "예전 vectors.npz 만 있으면 503 + vectors.npy 안내")

        compat_dir = tmp / "compat"
        compat_dir.mkdir()
        shutil.copyfile(out_npy, compat_dir / "vectors.npz")
        shutil.copyfile(data_dir / "words.txt", compat_dir / "words.txt")
        app_compat = server.create_app(data_dir=str(compat_dir), load_now=True)
        r = app_compat.test_client().get("/health")
        body = jget(r)
        check(r.status_code == 200 and body["words"] == len(VALID_WORDS) and body["dtype"] == "float16", "vectors.npz 이름의 npy 형식 파일(예전 빌드 명령)도 호환 로드")

        print("[6/6] 300,000 × 300 float16 메모리 벤치마크 (자식 프로세스 · 프로덕션 기본 설정)")
        bench_dir = Path(tempfile.mkdtemp(prefix=".hw-bench-", dir=str(HERE)))
        try:
            b = subprocess.run(
                [sys.executable, "-c", BENCH_BUILD_SCRIPT, str(bench_dir), str(BENCH_N), str(BENCH_DIM)],
                capture_output=True, text=True, timeout=300,
            )
            if b.returncode != 0:
                print(b.stdout)
                print(b.stderr, file=sys.stderr)
            check(b.returncode == 0, f"합성 {BENCH_N:,} × {BENCH_DIM} float16 벡터 파일 + 300,000단어 목록 생성")
            m = subprocess.run(
                [sys.executable, "-c", BENCH_MEASURE_SCRIPT, str(HERE), str(bench_dir)],
                capture_output=True, text=True, timeout=300,
            )
            if m.returncode != 0:
                print(m.stdout)
                print(m.stderr, file=sys.stderr)
            check(m.returncode == 0, "벤치마크 서버 프로세스 정상 종료")
            info = json.loads(m.stdout.strip().splitlines()[-1])
            mem_mb = info["mem_mb"]
            peak = float(mem_mb.get("VmHWM", 99999.0))
            print(f"      · /health {info['health']} ({info['vectors_type']})")
            print(f"      · 로드 {info['load_seconds']:.2f}s | 응답 ms {info['ms']}")
            print(
                f"      · 최대 RSS(VmHWM) {peak:.1f} MB | VmRSS {mem_mb.get('VmRSS')} MB "
                f"(RssAnon {mem_mb.get('RssAnon')} / RssFile {mem_mb.get('RssFile')})"
            )
            check(info["health"].get("words") == BENCH_N and info["health"].get("dims") == BENCH_DIM and info["health"].get("dtype") == "float16", "벤치마크 /health: 300,000단어 · 300차원 · float16")
            check(info["health"].get("version") == "2.2.0" and info["health"].get("oov_fallback") is True and info["health"].get("wiki_fallback") is True, "벤치마크 /health: version 2.2.0 · oov_fallback/wiki_fallback true")
            check(info["oov"]["status"] == 200 and info["oov"]["approx"] is True and 0 <= info["oov"]["score"] <= 100, f"벤치마크 OOV similarity 200 + approx: {info['oov']}")
            check(info["vectors_type"] == "memmap" and info["dtype"] == "float16", "벤치마크 서버도 float16 vectors.npy 를 memmap 으로 보관")
            check(info["sim_status"] == 200 and info["sim_cosine"] is not None, "벤치마크 similarity 200")
            check(info["near_status"] == 200 and info["near_count"] == 10, "벤치마크 nearest k=10 → 이웃 10개")
            check(info["hint_status"] == 200 and bool(info["hint"]), f"벤치마크 hint 200 ({info['hint_score']}%)")
            check(info["cand_status"] == 200 and info["cand_k"] == 5, "벤치마크 candidates k=5")
            check(peak < BENCH_MEM_LIMIT_MB, f"최대 RSS {peak:.1f} MB < {BENCH_MEM_LIMIT_MB:.0f} MB (Render 무료 512 MB 에 여유)")
        finally:
            shutil.rmtree(bench_dir, ignore_errors=True)

        print(f"\n모든 테스트 통과 ✅ ({check.count}개 검사)")
        return 0
    except AssertionError as exc:
        print(f"\n테스트 실패 ❌: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    except Exception:  # noqa: BLE001
        print("\n테스트 중 예외 발생 ❌", file=sys.stderr)
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
