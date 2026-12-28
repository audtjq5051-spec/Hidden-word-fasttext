#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hidden-word-fasttext-server 자체 테스트.

큰 cc.ko.300.vec.gz (4.5 GB) 를 받지 않고, 합성된 아주 작은 한국어 벡터 파일을 만들어
  1) prepare_vectors.py 로 vectors.npz 를 만들고
  2) server.py 의 모든 엔드포인트/인증/CORS/오류 처리를 검증한다.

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
import traceback
import unicodedata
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
SINGLES = ["산", "강", "비", "눈"]  # 한 글자 → candidates 에서 제외돼야 함
TIGHT = ["휴대폰", "핸드폰", "아버지", "아빠", "어머니", "엄마"]  # 매우 가까운 말
UNRELATED = ["의자", "책상", "컴퓨터", "냉장고", "시계", "가방", "신발", "우산", "안경", "칫솔"]
VALID_12 = "가나다라마바사아자차카타"  # 정확히 12글자 → 통과
INVALID_13 = "가나다라마바사아자차카타파"  # 13글자 → 제외
GARBAGE = ["hello", "abc123", "12345", "가나다1", "사과!", "ㄱㄴㄷ", "測試"]

VALID_WORDS = FRUIT + ANIMAL + VEHICLE + NATURE + SINGLES + TIGHT + UNRELATED + [VALID_12]
assert len(VALID_WORDS) == len(set(VALID_WORDS)), "테스트 단어 중복"


class Checker:
    def __init__(self) -> None:
        self.count = 0

    def __call__(self, condition: bool, message: str) -> None:
        self.count += 1
        if not condition:
            raise AssertionError(message)
        print(f"  ✓ {message}")


def build_synthetic_vec_lines() -> list[str]:
    rng = np.random.default_rng(SEED)
    lines: list[str] = []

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
        lines.append(word + " " + " ".join(f"{x:.6f}" for x in vec))

    for w in FRUIT:
        add(w, topic_vec(0, 0.35, range(4, DIM)))
    for w in ANIMAL:
        add(w, topic_vec(1, 0.35, range(4, DIM)))
    for w in VEHICLE:
        add(w, topic_vec(2, 0.35, range(4, DIM)))
    for w in NATURE:
        add(w, topic_vec(3, 0.35, range(4, DIM)))
    for w in SINGLES:
        add(w, random_vec())
    for w in TIGHT:
        add(w, topic_vec(4, 0.15, range(5, DIM)))
    for w in UNRELATED:
        add(w, random_vec())
    add(VALID_12, random_vec())
    for token in GARBAGE + [INVALID_13]:
        add(token, random_vec())
    add("사과", random_vec())  # 중복 → 무시돼야 함
    return lines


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


def main() -> int:
    check = Checker()
    tmp = Path(tempfile.mkdtemp(prefix="hw-vec-test-"))
    try:
        print(f"[1/5] 합성 벡터 파일 생성 (dim={DIM}, 단어 {len(VALID_WORDS)}개) → {tmp}")
        lines = build_synthetic_vec_lines()
        vec_gz = tmp / "mini.vec.gz"
        vec_plain = tmp / "mini.vec"
        write_vec_file(vec_gz, lines, gzipped=True)
        write_vec_file(vec_plain, lines, gzipped=False)
        data_dir = tmp / "data"
        out_npz = data_dir / "vectors.npz"

        print("[2/5] prepare_vectors.py 검증")
        res = run_prepare(
            "--input", str(vec_gz), "--output", str(out_npz),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "20",
        )
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
        check(res.returncode == 0, "gz 입력으로 prepare_vectors.py 성공 (exit 0)")
        check(out_npz.is_file(), "vectors.npz 생성됨")
        check("완료" in res.stdout, "진행/완료 로그 출력")

        # 헤더·필터·중복·정규화·dtype 검증
        with np.load(out_npz, allow_pickle=False) as npz:
            check(sorted(npz.files) == ["vectors", "words"], "npz 키는 vectors, words 뿐")
            vectors16 = npz["vectors"]
            words_arr = npz["words"]
        words = [str(w) for w in words_arr.tolist()]
        check(vectors16.dtype == np.float16, "vectors dtype == float16")
        check(vectors16.shape == (len(VALID_WORDS), DIM), f"shape == ({len(VALID_WORDS)}, {DIM}) (실제 {vectors16.shape})")
        check(words == VALID_WORDS, "헤더·쓰레기·13글자·중복이 빠지고 유효 단어 53개가 순서대로 유지")
        check(INVALID_13 not in words, "13글자 단어 제외")
        check(VALID_12 in words, "12글자 단어 유지")
        check(all(g not in words for g in GARBAGE), "ASCII·숫자·혼합·기호·비한글 제외")
        check(words.count("사과") == 1, "중복 단어는 한 번만")
        norms = np.linalg.norm(vectors16.astype(np.float32), axis=1)
        check(float(np.max(np.abs(norms - 1.0))) < 5e-3, f"L2 정규화 확인 (노름 오차 최대 {float(np.max(np.abs(norms - 1.0))):.5f})")

        # 로컬 일반 .vec 파일 입력도 같은 결과
        out_plain = tmp / "plain" / "vectors.npz"
        res_plain = run_prepare(
            "--input", str(vec_plain), "--output", str(out_plain),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "20",
        )
        check(res_plain.returncode == 0 and out_plain.is_file(), "비압축 .vec 입력도 처리")
        with np.load(out_plain, allow_pickle=False) as npz:
            check([str(w) for w in npz["words"].tolist()] == VALID_WORDS, "비압축 입력 결과 동일")

        # --max-words 조기 종료
        out_cut = tmp / "cut" / "vectors.npz"
        res_cut = run_prepare(
            "--input", str(vec_gz), "--output", str(out_cut),
            "--dim", str(DIM), "--max-words", "10", "--min-words", "5",
        )
        with np.load(out_cut, allow_pickle=False) as npz:
            check(res_cut.returncode == 0 and len(npz["words"]) == 10, "--max-words 10 이면 정확히 10단어")
            check([str(w) for w in npz["words"].tolist()] == FRUIT[:8] + ANIMAL[:2], "상위 10단어 = 빈도순 처음 10개")

        # 오류 처리: --min-words 미달, --dim 불일치
        res_min = run_prepare(
            "--input", str(vec_gz), "--output", str(tmp / "fail1.npz"),
            "--dim", str(DIM), "--max-words", "200", "--min-words", "500",
        )
        check(res_min.returncode == 2 and not (tmp / "fail1.npz").exists(), "--min-words 미달 시 exit 2 + 파일 미생성")
        res_dim = run_prepare(
            "--input", str(vec_gz), "--output", str(tmp / "fail2.npz"),
            "--dim", "300", "--max-words", "200", "--min-words", "20",
        )
        check(res_dim.returncode == 2 and "차원" in res_dim.stderr, "--dim 불일치 시 exit 2 + 안내")

        print("[3/5] server.py 로드 (DATA_DIR 환경변수 경유)")
        os.environ["DATA_DIR"] = str(data_dir)
        os.environ.pop("API_KEY", None)
        os.environ["ALLOWED_ORIGINS"] = "*"
        spec = importlib.util.spec_from_file_location("hidden_word_server", SERVER)
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        check(server.app.config["API_KEY"] == "", "모듈 앱: API_KEY 미설정(열린 상태)")
        client = server.app.test_client()

        # 독립 검증용 numpy 데이터 (같은 정규화)
        V = vectors16.astype(np.float32)
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        widx = {w: i for i, w in enumerate(words)}

        def true_cos(a: str, b: str) -> float:
            return float(np.dot(V[widx[a]], V[widx[b]]))

        def jget(resp):
            return json.loads(resp.get_data(as_text=True))

        print("[4/5] 엔드포인트 검증")
        # /health
        r = client.get("/health")
        body = jget(r)
        check(r.status_code == 200 and body == {"ok": True, "words": len(VALID_WORDS), "dims": DIM}, f"/health 응답 {body}")
        check(r.headers.get("Access-Control-Allow-Origin") == "*", "기본 CORS: Access-Control-Allow-Origin: *")
        check("application/json" in r.headers.get("Content-Type", ""), "/health JSON Content-Type")

        # OPTIONS preflight
        r = client.options("/api/similarity", headers={"Origin": "https://x.example", "Access-Control-Request-Method": "GET"})
        check(r.status_code == 204, "OPTIONS preflight → 204")
        check(r.headers.get("Access-Control-Allow-Origin") == "*", "OPTIONS 응답에 CORS 헤더")
        check("GET" in r.headers.get("Access-Control-Allow-Methods", ""), "Allow-Methods 에 GET 포함")

        # 루트 / 오류
        r = client.get("/")
        check(r.status_code == 200 and jget(r).get("service") == "hidden-word-similarity", "GET / 서비스 정보")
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

        # OOV
        r = client.get("/api/similarity", query_string={"a": "사과", "b": "없는단어"})
        body = jget(r)
        check(
            r.status_code == 200 and body["ok"] is True and body["cosine"] is None and body["score"] == 0
            and body["exists"] == {"a": True, "b": False} and body["missing"] == ["없는단어"],
            f"OOV 유사도 → 200, cosine null, score 0, exists/missing 표시 {body}",
        )
        r = client.get("/api/similarity", query_string={"a": "없는단어", "b": "또없는단어"})
        body = jget(r)
        check(body["exists"] == {"a": False, "b": False} and body["score"] == 0, "둘 다 OOV 도 200 + exists false")
        r = client.get("/api/similarity", query_string={"a": "사과"})
        body = jget(r)
        check(r.status_code == 400 and body["ok"] is False and body["error"] == "bad_request", "b 누락 → 400 bad_request")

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
        check(r.status_code == 404 and body["error"] == "word_not_found", "OOV nearest → 404 word_not_found")
        r = client.get("/api/nearest")
        check(r.status_code == 400, "nearest word 누락 → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": "0"})
        check(r.status_code == 400, "nearest k=0 → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": "abc"})
        check(r.status_code == 400, "nearest k=abc → 400")
        r = client.get("/api/nearest", query_string={"word": "사과", "k": 3, "key": "x"})
        check(r.status_code == 200, "열린 서버에서는 key 파라미터 무시")

        # /api/candidates
        r = client.get("/api/candidates", query_string={"k": 48})
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["k"] == 48 and len(body["words"]) == 48, "candidates k=48 → 일상 단어 48개")
        check(len(set(body["words"])) == 48, "candidates 중복 없음")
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
        r = client.get("/api/candidates", query_string={"k": 48, "exclude": "사과,포도,바나나"})
        body = jget(r)
        check(all(w not in {"사과", "포도", "바나나"} for w in body["words"]) and len(body["words"]) == 45, "exclude 단어 제외")
        r = client.get("/api/candidates", query_string={"k": 0})
        check(r.status_code == 400, "candidates k=0 → 400")
        r = client.get("/api/candidates", query_string={"k": 5, "pool": 9999})
        check(r.status_code == 400, "candidates pool>전체 → 400")

        # /api/hint
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80})
        body = jget(r)
        check(r.status_code == 200 and body["ok"] and body["secret"] == "사과", "hint 기본 호출 성공")
        check("hint" in body and body["hint"] != "사과", "hint 단어가 비밀 단어와 다름")
        check(40 <= body["score"] <= 80, f"hint 점수({body['score']})가 요청 구간 40~80 안")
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
        # exclude 로 하나만 남기기
        others = [w for w in FRUIT if w != "사과"]
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "exclude": ",".join(others[:-1])})
        body = jget(r)
        check(r.status_code == 200 and body["hint"] == others[-1] and body["candidates"] == 1, f"exclude 후 남은 단 하나가 hint ({others[-1]})")
        # 전부 제외 → 404 + closest_outside_band
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "exclude": ",".join(others)})
        body = jget(r)
        check(r.status_code == 404 and body["ok"] is False and body["error"] == "no_hint_in_band" and body["candidates"] == 0, "구간 후보 전부 제외 → 404 no_hint_in_band")
        check("closest_outside_band" in body and 0 <= body["closest_outside_band"]["score"] <= 100, "404 응답에 closest_outside_band 안내 포함")
        # 불가능한 구간
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 99, "max": 100})
        body = jget(r)
        check(r.status_code == 404 and body["error"] == "no_hint_in_band", "후보 없는 구간(99~100) → 404")
        # strategy=top / middle / 잘못된 값
        r = client.get("/api/hint", query_string={"secret": "사과", "min": 40, "max": 80, "strategy": "top"})
        body = jget(r)
        check(r.status_code == 200 and body["strategy"] == "top" and 40 <= body["score"] <= 80, "strategy=top → 구간 최고점")
        band_scores = [server.cosine_to_score(true_cos("사과", w)) for w in others]
        band_scores = [s for s in band_scores if 40 <= s <= 80]
        check(len(band_scores) > 0 and body["score"] == max(band_scores), "strategy=top 점수가 구간 안 실제 최고점과 일치")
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
        check(r.status_code == 404 and body["error"] == "word_not_found", "OOV secret → 404")

        print("[5/5] API_KEY · ALLOWED_ORIGINS · 데이터 없음 검증")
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
