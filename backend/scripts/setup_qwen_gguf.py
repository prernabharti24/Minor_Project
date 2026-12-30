"""One-time setup for the local Qwen2.5-VL-3B GGUF backend (llama.cpp).

Downloads (only when missing):
  * llama.cpp Windows CPU binaries (``llama-mtmd-cli.exe``) from GitHub releases
  * Qwen2.5-VL-3B-Instruct Q4_K_M (~1.93 GB) and the Q8_0 vision projector (~0.84 GB)
    from the ``ggml-org/Qwen2.5-VL-3B-Instruct-GGUF`` Hugging Face repo

into ``backend/models/llama.cpp`` and ``backend/models/qwen2.5-vl-3b`` so the
backend can run Qwen2.5-VL building understanding on a CPU-only machine without
PyTorch / 7.5 GB safetensors weights.

Usage (from the repo root):
    python backend/scripts/setup_qwen_gguf.py
"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import time
import zipfile
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "backend" / "models"
LLAMA_DIR = MODELS_DIR / "llama.cpp"
GGUF_DIR = MODELS_DIR / "qwen2.5-vl-3b"
LLAMA_ZIP = MODELS_DIR / "llama-b13693-bin-win-cpu-x64.zip"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13693/llama-b13693-bin-win-cpu-x64.zip"
HF_REPO = "https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main"
FILES = [
    ("mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf", f"{HF_REPO}/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"),
    ("Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", f"{HF_REPO}/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"),
]


def log(*args) -> None:
    print(*args, flush=True)


def download_plain(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            log(f"GET {url} -> {dest.name}")
            t0 = time.time()
            with httpx.Client(timeout=httpx.Timeout(60.0, read=180.0), follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or 0)
                    got = 0
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_bytes(256 * 1024):
                            fh.write(chunk)
                            got += len(chunk)
                    if total and got != total:
                        raise IOError(f"short download {got}/{total}")
            os.replace(tmp, dest)
            log(f"OK {dest.name} ({got / 1e6:.1f} MB in {time.time() - t0:.1f}s)")
            return
        except Exception as exc:
            log(f"retry {attempt + 1}/{retries} {dest.name}: {type(exc).__name__}: {exc}")
            time.sleep(2)
    raise RuntimeError(f"Failed to download {url}")


def _remote_size(url: str) -> int:
    with httpx.Client(timeout=httpx.Timeout(30.0, read=60.0), follow_redirects=True) as client:
        head = client.head(url)
        head.raise_for_status()
        return int(head.headers.get("content-length") or 0)


def download_ranged(
    url: str,
    dest: Path,
    workers: int = 12,
    chunk_mb: int = 4,
    retries: int = 5,
) -> None:
    total = _remote_size(url)
    if total <= 0:
        download_plain(url, dest, retries=retries)
        return
    if dest.exists() and dest.stat().st_size == total:
        log(f"SKIP {dest.name} already present ({total / 1e6:.1f} MB)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    chunk = chunk_mb * 1024 * 1024
    ranges = [(a, min(a + chunk - 1, total - 1)) for a in range(0, total, chunk)]
    log(f"START {dest.name}: {total / 1e6:.1f} MB ({len(ranges)} chunks, {workers} workers)")
    with open(tmp, "wb") as fh:
        fh.truncate(total)
    done_bytes = 0
    done_chunks = 0
    t0 = time.time()
    last_log = t0
    errors = 0

    def fetch(rng):
        nonlocal errors
        a, b = rng
        for attempt in range(retries):
            try:
                with httpx.Client(
                    timeout=httpx.Timeout(30.0, read=120.0), follow_redirects=True, http2=False
                ) as client:
                    resp = client.get(url, headers={"Range": f"bytes={a}-{b}"})
                    if resp.status_code not in (200, 206):
                        raise IOError(f"HTTP {resp.status_code}")
                    data = resp.content
                    if len(data) != b - a + 1:
                        raise IOError(f"size {len(data)} != {b - a + 1}")
                    return a, data
            except Exception:
                errors += 1
                if attempt == retries - 1:
                    raise
                time.sleep(1 + attempt)
        raise RuntimeError("unreachable")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, rng) for rng in ranges]
        for fut in concurrent.futures.as_completed(futures):
            off, data = fut.result()
            with open(tmp, "r+b") as fh:
                fh.seek(off)
                fh.write(data)
            done_bytes += len(data)
            done_chunks += 1
            now = time.time()
            if now - last_log >= 15 or done_chunks == len(ranges):
                speed = done_bytes / 1e6 / max(0.1, now - t0)
                log(
                    f"  {dest.name}: {done_chunks}/{len(ranges)} chunks, "
                    f"{done_bytes / 1e6:.1f}/{total / 1e6:.1f} MB, {speed:.2f} MB/s"
                )
                last_log = now
    if tmp.stat().st_size != total:
        raise RuntimeError("size mismatch after download")
    os.replace(tmp, dest)
    log(f"DONE {dest.name} in {time.time() - t0:.1f}s ({errors} retried chunks)")


def ensure_llama_cpp() -> None:
    if (LLAMA_DIR / "llama-mtmd-cli.exe").exists() or (LLAMA_DIR / "llama-mtmd-cli").exists():
        log(f"SKIP llama.cpp already extracted in {LLAMA_DIR}")
        return
    if sys.platform != "win32":
        log("Non-Windows host: download llama.cpp (llama-mtmd-cli) for your platform and set AASHRAY_QWEN_VL_LLAMACPP_BIN.")
        return
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    if not LLAMA_ZIP.exists():
        download_plain(LLAMA_URL, LLAMA_ZIP)
    with zipfile.ZipFile(LLAMA_ZIP) as zf:
        zf.extractall(LLAMA_DIR)
    log(f"extracted llama.cpp to {LLAMA_DIR}")


def main() -> int:
    ensure_llama_cpp()
    GGUF_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FILES:
        download_ranged(url, GGUF_DIR / name)
    log("ALL_DONE: Qwen2.5-VL-3B GGUF backend is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
