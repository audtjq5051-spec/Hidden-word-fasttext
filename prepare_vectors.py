#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""히든 워드 유사도 서버용 벡터 준비 스크립트.

Meta 의 공식 fastText 한국어 크롤 벡터(cc.ko.300.vec.gz, CC-BY-SA 3.0,
https://fasttext.cc/docs/en/crawl-vectors.html)를 한 줄씩 스트리밍으로 읽어
가장 흔한 깨끗한 한글 단어 상위 N개(regex ^[가-힣]{1,12}$)만 골라,
각 300차원 벡터를 L2 정규화한 뒤 float16 으로 data/vectors.npz 에 저장한다.
결과 파일은 약 30 MB.

사용 예:
    python3 prepare_vectors.py                      # 다운로드 + 기본 50,000 단어
    python3 prepare_vectors.py --input cc.ko.300.vec.gz
    python3 prepare_vectors.py --max-words 30000 --output data/vectors.npz

다운로드 파일은 약 4.5 GB 이며 처리 후 자동 삭제된다(--keep-download 로 보관).
스트리밍 처리라 메모리 사용량은 낮다(최대 ~100 MB 수준). 준비 단계에서만
임시 디스크 공간 약 5 GB 가 필요하다.
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ko.300.vec.gz"
DEFAULT_DIM = 300
DEFAULT_MAX_WORDS = 50000
DEFAULT_MIN_WORDS = 1000
WORD_RE = re.compile(r"[가-힣]{1,12}")
GZIP_MAGIC = b"\x1f\x8b"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "data" / "vectors.npz"
PROGRESS_INTERVAL_SEC = 3.0


def _fmt_duration(seconds: float) -> str:
    seconds = int(max(0.0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}시간 {m}분 {s}초"
    if m:
        return f"{m}분 {s}초"
    return f"{s}초"


def _fmt_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0 or unit == "TB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} B"
        num /= 1024.0
    return f"{num:.1f} TB"


def download_file(url: str, dest_path: Path, resume: bool = True) -> Path:
    """URL 을 dest_path 로 내려받는다. .part 파일로 이어받기를 지원한다."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    existing = part_path.stat().st_size if (resume and part_path.exists()) else 0

    headers = {"User-Agent": "hidden-word-vectors/1.0 (prepare_vectors.py)"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            # 이미 끝까지 받은 .part 파일
            os.replace(part_path, dest_path)
            print(f"[download] 이미 완료된 파일을 사용합니다: {dest_path} ({_fmt_bytes(dest_path.stat().st_size)})")
            return dest_path
        raise RuntimeError(f"다운로드 실패 (HTTP {exc.code}): {url}") from exc

    status = getattr(resp, "status", 200)
    if existing > 0 and status == 206:
        mode = "ab"
        have = existing
        print(f"[download] 이어받기: 이미 {_fmt_bytes(have)} 받음 → {url}")
    else:
        mode = "wb"
        have = 0
        if existing > 0:
            print("[download] 서버가 이어받기를 지원하지 않아 처음부터 다시 받습니다.")
        print(f"[download] 시작: {url}")

    total = 0
    content_length = resp.headers.get("Content-Length")
    if content_length and content_length.isdigit():
        total = have + int(content_length)

    chunk_size = 1 << 20  # 1 MiB
    started = time.monotonic()
    last_print = 0.0
    done = have
    with open(part_path, mode) as fh:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now - last_print >= 2.0:
                last_print = now
                elapsed = max(now - started, 1e-6)
                speed = (done - have) / elapsed
                if total > 0:
                    pct = done * 100.0 / total
                    eta = (total - done) / max(speed, 1.0)
                    print(
                        f"\r[download] {_fmt_bytes(done)} / {_fmt_bytes(total)} "
                        f"({pct:5.1f}%) | {_fmt_bytes(speed)}/s | 남은 시간 ~{_fmt_duration(eta)}   ",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\r[download] {_fmt_bytes(done)} | {_fmt_bytes(speed)}/s   ",
                        end="",
                        flush=True,
                    )
    resp.close()
    if sys.stdout.isatty():
        print()
    else:
        print()

    if total > 0 and part_path.stat().st_size < total:
        raise RuntimeError(
            f"다운로드가 중간에 끊겼습니다 ({_fmt_bytes(part_path.stat().st_size)} / {_fmt_bytes(total)}). "
            "다시 실행하면 이어받습니다."
        )
    os.replace(part_path, dest_path)
    print(f"[download] 완료: {dest_path} ({_fmt_bytes(dest_path.stat().st_size)}, {_fmt_duration(time.monotonic() - started)})")
    return dest_path


def open_vec_stream(path: Path):
    """gzip 매직 바이트를 보고 .gz / 일반 파일을 알맞게 연다."""
    with open(path, "rb") as probe:
        magic = probe.read(2)
    if magic == GZIP_MAGIC:
        return gzip.open(path, "rb")
    return open(path, "rb")


def read_header(stream) -> tuple[int, int] | None:
    """fastText .vec 헤더 첫 줄 '개수 차원' 을 읽는다. 헤더가 없으면 None."""
    first = stream.readline()
    if not first:
        raise RuntimeError("벡터 파일이 비어 있습니다.")
    parts = first.split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    # 헤더가 없으면 처음으로 되돌린다
    try:
        stream.seek(0)
    except Exception:
        pass
    return None


def build_vectors(
    stream,
    dim: int,
    max_words: int,
    min_words: int,
    header_vocab: int | None = None,
) -> tuple[np.ndarray, list[str], dict]:
    """스트림에서 한글 단어 상위 max_words 개를 읽어 (vectors float16, words, stats) 반환."""
    out = np.empty((max_words, dim), dtype=np.float16)
    words: list[str] = []
    seen: set[str] = set()
    scanned = 0
    bad_lines = 0
    duplicates = 0
    started = time.monotonic()
    last_print = 0.0

    for raw in stream:
        scanned += 1
        nl = raw.find(b"\n")
        if nl != -1:
            raw = raw[:nl]
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        if not raw:
            continue
        sp = raw.find(b" ")
        if sp <= 0:
            continue
        tok = raw[:sp]
        # 한글 음절(U+AC00~U+D7A3)의 UTF-8 첫 바이트는 EA~ED → 빠른 사전 필터
        b0 = tok[0]
        if b0 < 0xEA or b0 > 0xED:
            continue
        try:
            word = tok.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if WORD_RE.fullmatch(word) is None:
            continue
        if word in seen:
            duplicates += 1
            continue
        vals = np.fromstring(raw[sp + 1 :], dtype=np.float32, sep=" ")
        if vals.size != dim:
            bad_lines += 1
            continue
        norm = float(np.linalg.norm(vals))
        if not np.isfinite(norm) or norm <= 0.0:
            bad_lines += 1
            continue
        vals /= norm
        out[len(words)] = vals.astype(np.float16)
        words.append(word)
        seen.add(word)
        if len(words) >= max_words:
            break

        now = time.monotonic()
        if now - last_print >= PROGRESS_INTERVAL_SEC:
            last_print = now
            elapsed = now - started
            rate = scanned / max(elapsed, 1e-6)
            print(
                f"\r[prepare] {scanned:,}줄 확인 | 유지 {len(words):,}/{max_words:,}단어 | "
                f"{_fmt_duration(elapsed)} 경과 | {rate:,.0f}줄/s   ",
                end="",
                flush=True,
            )

    if sys.stdout.isatty() or last_print > 0.0:
        print()

    stats = {
        "scanned": scanned,
        "duplicates": duplicates,
        "bad_lines": bad_lines,
        "header_vocab": header_vocab,
        "elapsed": time.monotonic() - started,
    }
    return out[: len(words)], words, stats


def save_npz(output: Path, vectors: np.ndarray, words: list[str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output.with_name(output.name + ".tmp")
    words_arr = np.array(words)
    with open(tmp_path, "wb") as fh:
        np.savez_compressed(fh, vectors=vectors, words=words_arr)
    os.replace(tmp_path, output)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Meta fastText cc.ko.300 에서 상위 N개 한글 단어 벡터를 추출해 data/vectors.npz 로 저장합니다.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=None, help="이미 내려받은 로컬 .vec 또는 .vec.gz 파일 경로 (있으면 다운로드 생략)")
    parser.add_argument("--url", default=DEFAULT_URL, help="다운로드 URL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="출력 .npz 파일 경로")
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS, help="유지할 최대 단어 수 (빈도순 상위)")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help="이보다 적으면 오류로 종료 (단어 수)")
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM, help="기대 벡터 차원 (0 이면 파일 헤더 값 사용)")
    parser.add_argument("--download-dir", type=Path, default=None, help="다운로드 파일을 둘 디렉터리 (기본: 출력 파일과 같은 폴더)")
    parser.add_argument("--keep-download", action="store_true", help="처리 후 내려받은 .vec.gz 파일을 삭제하지 않음")
    args = parser.parse_args(argv)

    if args.max_words < 1:
        parser.error("--max-words 는 1 이상이어야 합니다.")
    if args.min_words < 1:
        parser.error("--min-words 는 1 이상이어야 합니다.")
    if args.min_words > args.max_words:
        parser.error("--min-words 는 --max-words 보다 클 수 없습니다.")

    output: Path = args.output.expanduser()
    downloaded: Path | None = None

    try:
        if args.input is not None:
            source = args.input.expanduser()
            if not source.is_file():
                print(f"[오류] --input 파일이 없습니다: {source}", file=sys.stderr)
                return 2
            print(f"[prepare] 로컬 파일 사용: {source} ({_fmt_bytes(source.stat().st_size)})")
        else:
            download_dir = args.download_dir.expanduser() if args.download_dir else output.parent
            download_dir.mkdir(parents=True, exist_ok=True)
            source = download_dir / "cc.ko.300.vec.gz"
            if source.exists() and source.stat().st_size > 0:
                print(f"[prepare] 이미 받아 둔 파일 사용: {source} ({_fmt_bytes(source.stat().st_size)})")
            else:
                print(f"[prepare] 다운로드 약 4.5 GB · 임시 디스크 약 5 GB 필요 · 처리 후 파일 삭제")
                download_file(args.url, source)
                downloaded = source

        started = time.monotonic()
        stream = open_vec_stream(source)
        try:
            header = read_header(stream)
            if header is not None:
                header_vocab, file_dim = header
                print(f"[prepare] 헤더: 어휘 {header_vocab:,}개, 차원 {file_dim}")
                if args.dim and args.dim != file_dim:
                    print(
                        f"[오류] 파일 차원({file_dim})이 --dim({args.dim})과 다릅니다. "
                        f"--dim {file_dim} 으로 다시 실행하세요.",
                        file=sys.stderr,
                    )
                    return 2
                dim = file_dim
            else:
                header_vocab = None
                dim = args.dim if args.dim else DEFAULT_DIM
                print(f"[prepare] 헤더 없음 → 차원 {dim} 으로 가정")

            print(f"[prepare] 스트리밍 시작: {source.name} (상위 {args.max_words:,}개 한글 단어, ^[가-힣]{{1,12}}$)")
            vectors, words, stats = build_vectors(stream, dim, args.max_words, args.min_words, header_vocab)
        finally:
            stream.close()

        if len(words) < args.min_words:
            print(
                f"[오류] 조건에 맞는 한글 단어가 {len(words):,}개뿐입니다 (--min-words {args.min_words:,}). "
                "한국어 벡터 파일이 맞는지 확인하거나 --min-words 를 낮추세요.",
                file=sys.stderr,
            )
            return 2

        save_npz(output, vectors, words)
        size_mb = output.stat().st_size / (1024 * 1024)
        elapsed = time.monotonic() - started
        norms = np.linalg.norm(vectors[: min(1000, len(words))].astype(np.float32), axis=1)
        print(
            f"[prepare] 완료: {len(words):,}단어 × {dim}차원 · float16 · L2 정규화 · "
            f"{size_mb:.1f} MB → {output}"
        )
        print(
            f"[prepare] 확인한 줄 {stats['scanned']:,} · 중복 {stats['duplicates']:,} · 불량 {stats['bad_lines']:,} · "
            f"처리 시간 {_fmt_duration(elapsed)}"
        )
        if len(words):
            print(f"[prepare] 노름 확인(샘플): 평균 {norms.mean():.4f}, 최소 {norms.min():.4f}, 최대 {norms.max():.4f}")
            print(f"[prepare] 상위 10단어: {', '.join(words[:10])}")
        if len(words) >= args.max_words:
            print("[prepare] --max-words 에 도달해 스캔을 조기 종료했습니다.")

        if downloaded is not None and not args.keep_download:
            try:
                source.unlink()
                print(f"[prepare] 내려받은 원본 삭제: {source}")
            except OSError as exc:
                print(f"[prepare] 원본 삭제 실패(무시): {exc}")
        elif downloaded is not None:
            print(f"[prepare] 원본 보관(--keep-download): {source}")
        return 0

    except KeyboardInterrupt:
        print("\n[중단] 사용자에 의해 중단되었습니다. 다시 실행하면 이어받습니다.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI 오류는 깔끔하게 출력
        print(f"[오류] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
