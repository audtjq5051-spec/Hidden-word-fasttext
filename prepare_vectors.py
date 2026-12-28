#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""히든 워드 유사도 서버용 벡터 준비 스크립트.

Meta 의 공식 fastText 한국어 크롤 벡터(cc.ko.300.vec.gz, CC-BY-SA 3.0,
https://fasttext.cc/docs/en/crawl-vectors.html)를 HTTP 로 스트리밍하며
한 줄씩 읽어, 가장 흔한 깨끗한 한글 단어 상위 N개(regex ^[가-힣]{1,12}$)만 골라
각 300차원 벡터를 L2 정규화한 뒤 float16 으로 저장한다.
명사·고유명사·형용사·동사 등 한글 음절로만 된 단어는 품사를 가리지 않고 모두 담는다.

결과물 (기본: 이 스크립트 옆 data/ 폴더):
    vectors.npy   (N, 300) float16 C-order — 행마다 L2 정규화 (300,000단어 ≈ 172 MiB)
    words.txt     한 줄에 한 단어 (빈도 순)
    meta.json     {format, words, dims, dtype, max_words, source}

N개를 채운 순간 스트림을 닫고 끝내므로, 300,000단어면 압축 파일 전체(4.5 GB)가 아니라
앞부분 약 250 MB 만 내려받는다(보통 수십 초). 이미 받아 둔 파일이 있으면 --input.
행렬은 memmap 파일에 바로 쓰므로 준비 단계 메모리도 낮다.

사용 예:
    python3 prepare_vectors.py                        # URL 스트리밍 + 기본 300,000단어
    python3 prepare_vectors.py --input cc.ko.300.vec.gz
    python3 prepare_vectors.py --max-words 50000 --output data/vectors.npy
"""

from __future__ import annotations

import argparse
import gzip
import json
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
DEFAULT_MAX_WORDS = 300000
DEFAULT_MIN_WORDS = 1000
WORD_RE = re.compile(r"[가-힣]{1,12}")
GZIP_MAGIC = b"\x1f\x8b"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "data" / "vectors.npy"
WORDS_FILENAME = "words.txt"
META_FILENAME = "meta.json"
FORMAT_ID = "npy-f16-v1"
PROGRESS_INTERVAL_SEC = 3.0
SHRINK_CHUNK_ROWS = 50000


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


class _CountingStream:
    """내부 스트림에서 읽은 원본(압축) 바이트 수를 세는 래퍼."""

    def __init__(self, inner):
        self._inner = inner
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        data = self._inner.read(n)
        if data:
            self.bytes_read += len(data)
        return data

    def close(self) -> None:
        try:
            self._inner.close()
        except Exception:
            pass


class _PrefixStream:
    """미리 읽어 본 접두 바이트를 앞에 다시 붙여 주는 읽기 전용 스트림."""

    def __init__(self, prefix: bytes, inner):
        self._prefix = prefix
        self._inner = inner

    def read(self, n: int = -1) -> bytes:
        if self._prefix:
            if n is None or n < 0:
                data = self._prefix + self._inner.read()
                self._prefix = b""
                return data
            if n <= len(self._prefix):
                out = self._prefix[:n]
                self._prefix = self._prefix[n:]
                return out
            out = self._prefix + self._inner.read(n - len(self._prefix))
            self._prefix = b""
            return out
        return self._inner.read(n)

    def close(self) -> None:
        try:
            self._inner.close()
        except Exception:
            pass


def open_vec_stream(path: Path):
    """로컬 파일을 gzip 매직 바이트에 맞춰 .gz / 일반 파일로 연다."""
    with open(path, "rb") as probe:
        magic = probe.read(2)
    if magic == GZIP_MAGIC:
        return gzip.open(path, "rb")
    return open(path, "rb")


def open_url_stream(url: str, timeout: float = 60.0):
    """URL 을 내려받는 동안 gzip 이면 풀어서 줄 단위로 읽을 수 있는 스트림을 돌려준다.

    파일 전체를 디스크에 저장하지 않고 순서대로 읽기만 하므로, 상위 N개를 채우면
    바로 닫아 앞부분만 받고 끝낼 수 있다. 반환: (줄 스트림, 원본 바이트 카운터)
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "hidden-word-vectors/2.0 (prepare_vectors.py)"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"다운로드 실패 (HTTP {exc.code}): {url}") from exc
    counter = _CountingStream(resp)
    first = counter.read(2)
    if not first:
        counter.close()
        raise RuntimeError(f"벡터 응답이 비어 있습니다: {url}")
    if first == GZIP_MAGIC:
        return gzip.GzipFile(fileobj=_PrefixStream(first, counter), mode="rb"), counter
    return _PrefixStream(first, counter), counter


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


def _shrink_npy(path: Path, rows: int) -> None:
    """max_words 행으로 잡아 둔 .npy 를 실제 단어 수 rows 행으로 줄여 다시 쓴다."""
    src = np.load(path, mmap_mode="r")
    total_rows = int(src.shape[0])
    if total_rows == rows:
        return
    ncols = int(src.shape[1])
    dtype = src.dtype
    tmp = path.with_name(path.name + ".shrink")
    if rows == 0:
        del src
        with open(tmp, "wb") as fh:
            np.save(fh, np.empty((0, ncols), dtype=dtype))
        os.replace(tmp, path)
        return
    dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=(rows, ncols))
    try:
        for start in range(0, rows, SHRINK_CHUNK_ROWS):
            end = min(start + SHRINK_CHUNK_ROWS, rows)
            dst[start:end] = src[start:end]
        dst.flush()
    finally:
        del dst
        del src
    os.replace(tmp, path)


def build_vectors(
    stream,
    dim: int,
    max_words: int,
    min_words: int,
    out_path: Path,
    counter: _CountingStream | None = None,
    header_vocab: int | None = None,
) -> tuple[list[str], dict]:
    """스트림에서 한글 단어 상위 max_words 개를 읽어 out_path(float16 .npy)에 memmap 으로 저장."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    vectors = np.lib.format.open_memmap(
        tmp_path, mode="w+", dtype=np.float16, shape=(max_words, dim)
    )
    words: list[str] = []
    seen: set[str] = set()
    scanned = 0
    bad_lines = 0
    duplicates = 0
    started = time.monotonic()
    last_print = 0.0
    replaced = False

    try:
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
            vectors[len(words)] = vals.astype(np.float16)
            words.append(word)
            seen.add(word)
            if len(words) >= max_words:
                break

            now = time.monotonic()
            if now - last_print >= PROGRESS_INTERVAL_SEC:
                last_print = now
                elapsed = now - started
                rate = scanned / max(elapsed, 1e-6)
                got = _fmt_bytes(counter.bytes_read) if counter is not None else "-"
                print(
                    f"\r[prepare] {scanned:,}줄 확인 | 유지 {len(words):,}/{max_words:,}단어 | "
                    f"받은 데이터 {got} | {_fmt_duration(elapsed)} 경과 | {rate:,.0f}줄/s   ",
                    end="",
                    flush=True,
                )

        if sys.stdout.isatty() or last_print > 0.0:
            print()

        vectors.flush()
        del vectors
        vectors = None

        if len(words) < min_words:
            raise NotEnoughWords(len(words), min_words)

        _shrink_npy(tmp_path, len(words))
        os.replace(tmp_path, out_path)
        replaced = True
    finally:
        if vectors is not None:
            try:
                del vectors
            except Exception:
                pass
        if not replaced and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    stats = {
        "scanned": scanned,
        "duplicates": duplicates,
        "bad_lines": bad_lines,
        "header_vocab": header_vocab,
        "elapsed": time.monotonic() - started,
    }
    return words, stats


class NotEnoughWords(Exception):
    """조건에 맞는 단어가 min_words 보다 적을 때."""

    def __init__(self, found: int, minimum: int):
        super().__init__(f"found {found} words, need at least {minimum}")
        self.found = found
        self.minimum = minimum


def save_words_and_meta(out_path: Path, words: list[str], dim: int, max_words: int, source: str) -> None:
    words_path = out_path.with_name(WORDS_FILENAME)
    words_tmp = words_path.with_name(words_path.name + ".tmp")
    with open(words_tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(words))
        if words:
            fh.write("\n")
    os.replace(words_tmp, words_path)

    meta = {
        "format": FORMAT_ID,
        "words": len(words),
        "dims": dim,
        "dtype": "float16",
        "max_words": max_words,
        "normalized": True,
        "source": source,
        "license": "CC-BY-SA 3.0 (Meta fastText cc.ko.300)",
    }
    meta_path = out_path.with_name(META_FILENAME)
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    meta_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(meta_tmp, meta_path)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description=(
            "Meta fastText cc.ko.300 에서 상위 N개 한글 단어 벡터를 추출해 "
            "data/vectors.npy(float16) + words.txt + meta.json 으로 저장합니다."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=None, help="이미 받아 둔 로컬 .vec 또는 .vec.gz 파일 경로 (있으면 URL 스트리밍 생략)")
    parser.add_argument("--url", default=DEFAULT_URL, help="스트리밍할 벡터 URL (.vec.gz)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="출력 vectors.npy 경로 (words.txt·meta.json 도 같은 폴더에 저장)")
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS, help="유지할 최대 단어 수 (빈도순 상위, 도달하면 스트림 중지)")
    parser.add_argument("--min-words", type=int, default=DEFAULT_MIN_WORDS, help="이보다 적으면 오류로 종료 (단어 수)")
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM, help="기대 벡터 차원 (0 이면 파일 헤더 값 사용)")
    parser.add_argument("--timeout", type=float, default=60.0, help="URL 연결/읽기 타임아웃(초)")
    args = parser.parse_args(argv)

    if args.max_words < 1:
        parser.error("--max-words 는 1 이상이어야 합니다.")
    if args.min_words < 1:
        parser.error("--min-words 는 1 이상이어야 합니다.")
    if args.min_words > args.max_words:
        parser.error("--min-words 는 --max-words 보다 클 수 없습니다.")

    output: Path = args.output.expanduser()
    if output.suffix != ".npy":
        print(f"[prepare] 안내: 출력 파일 이름은 .npy 를 권장합니다 (받은 이름: {output.name})")

    stream = None
    counter: _CountingStream | None = None
    source_label = ""
    try:
        if args.input is not None:
            source = args.input.expanduser()
            if not source.is_file():
                print(f"[오류] --input 파일이 없습니다: {source}", file=sys.stderr)
                return 2
            print(f"[prepare] 로컬 파일 사용: {source} ({_fmt_bytes(source.stat().st_size)})")
            stream = open_vec_stream(source)
            source_label = source.name
        else:
            print(f"[prepare] URL 스트리밍 시작: {args.url}")
            print("[prepare] 상위 N개를 채우면 연결을 닫습니다 — 파일 전체를 받지 않아 빠르고 디스크도 쓰지 않습니다.")
            stream, counter = open_url_stream(args.url, timeout=args.timeout)
            source_label = args.url

        started = time.monotonic()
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

        print(
            f"[prepare] 스트리밍 시작: {source_label} "
            f"(상위 {args.max_words:,}개 한글 단어, ^[가-힣]{{1,12}}$ — 명사·고유명사·형용사·동사 모두 포함)"
        )
        try:
            words, stats = build_vectors(
                stream, dim, args.max_words, args.min_words, output, counter, header_vocab
            )
        except NotEnoughWords as exc:
            print(
                f"[오류] 조건에 맞는 한글 단어가 {exc.found:,}개뿐입니다 (--min-words {exc.minimum:,}). "
                "한국어 벡터 파일이 맞는지 확인하거나 --min-words 를 낮추세요.",
                file=sys.stderr,
            )
            return 2
        finally:
            try:
                stream.close()
            except Exception:
                pass
            if counter is not None:
                counter.close()
            stream = None

        save_words_and_meta(output, words, dim, args.max_words, source_label)
        words_path = output.with_name(WORDS_FILENAME)
        size_mb = output.stat().st_size / (1024 * 1024)
        elapsed = time.monotonic() - started
        sample_vectors = np.load(output, mmap_mode="r")[: min(1000, len(words))]
        norms = np.linalg.norm(np.asarray(sample_vectors, dtype=np.float32), axis=1)
        received = f" · 내려받은 압축 데이터 {_fmt_bytes(counter.bytes_read)}" if counter is not None else ""
        print(
            f"[prepare] 완료: {len(words):,}단어 × {dim}차원 · float16 · L2 정규화 · "
            f"{size_mb:.1f} MB → {output} (+ {words_path.name})"
        )
        print(
            f"[prepare] 확인한 줄 {stats['scanned']:,} · 중복 {stats['duplicates']:,} · 불량 {stats['bad_lines']:,} · "
            f"처리 시간 {_fmt_duration(elapsed)}{received}"
        )
        if len(words):
            print(f"[prepare] 노름 확인(샘플): 평균 {norms.mean():.4f}, 최소 {norms.min():.4f}, 최대 {norms.max():.4f}")
            print(f"[prepare] 상위 10단어: {', '.join(words[:10])}")
        if len(words) >= args.max_words:
            print("[prepare] --max-words 에 도달해 스트림을 중지했습니다.")
        return 0

    except KeyboardInterrupt:
        print("\n[중단] 사용자에 의해 중단되었습니다. 다시 실행하면 처음부터 다시 받습니다.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI 오류는 깔끔하게 출력
        print(f"[오류] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        if counter is not None:
            counter.close()


if __name__ == "__main__":
    sys.exit(main())
