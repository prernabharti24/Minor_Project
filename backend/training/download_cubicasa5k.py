"""Download and extract the CubiCasa5K floor-plan dataset (Zenodo record 2613548).

The dataset zip is ~5.2 GB.  Zenodo throttles a single connection, so this
script downloads fixed-size byte ranges in parallel, resumes interrupted ranges
and verifies the official MD5 checksum before extracting.

Licence: CubiCasa5K is released for non-commercial use (CC BY-NC 4.0 per the
GitHub LICENSE / CC BY-NC-SA 4.0 per Zenodo metadata).  See the upstream repo
https://github.com/cubicasa/cubicasa5k for attribution requirements.

Usage::

    python backend/training/download_cubicasa5k.py --dest D:/datasets/cubicasa5k
    python backend/training/download_cubicasa5k.py --dest D:/datasets/cubicasa5k --no-extract

The default destination can also be set with the ``CUBICASA5K_DIR`` environment
variable.  Raw CubiCasa5K data is intentionally kept outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_URL = "https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1"
DEFAULT_FILENAME = "cubicasa5k.zip"
# Official Zenodo record metadata (record 2613548).
DEFAULT_SIZE = 5_469_495_706
DEFAULT_MD5 = "0ce0b203d1e3c125b51087b219bd23b9"
USER_AGENT = "AASHRAY-cubicasa-downloader/1.0"


def _default_dest() -> Path:
    env = os.environ.get("CUBICASA5K_DIR")
    if env:
        return Path(env)
    if os.name == "nt" and Path("D:/").exists():
        return Path("D:/datasets/cubicasa5k")
    return Path.home() / "datasets" / "cubicasa5k"


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def _open_range(url: str, start: int, end: int, timeout: float = 60.0):
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
        },
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _probe(url: str, timeout: float = 60.0) -> Tuple[int, bool]:
    """Return (content_length, accepts_ranges) for the remote file."""
    try:
        with _open_range(url, 0, 0, timeout=timeout) as r:
            content_range = r.headers.get("Content-Range", "")
            total = int(content_range.split("/")[-1]) if "/" in content_range else 0
            return total, r.status == 206
    except urllib.error.HTTPError as exc:
        if exc.code == 416:  # zero-byte probe rejected -> try HEAD
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return int(r.headers.get("Content-Length", "0")), r.headers.get("Accept-Ranges") == "bytes"
        raise


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _download_chunk(
    url: str,
    part_path: Path,
    start: int,
    end: int,
    index: int,
    state: Dict,
    retries: int = 8,
) -> int:
    """Download bytes [start, end] into part_path (resuming existing bytes)."""
    expected = end - start + 1
    part_path.parent.mkdir(parents=True, exist_ok=True)
    existing = part_path.stat().st_size if part_path.exists() else 0
    if existing > expected:
        part_path.unlink()
        existing = 0
    if existing == expected:
        state["bytes"][index] = expected
        return expected

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        existing = part_path.stat().st_size if part_path.exists() else 0
        if existing >= expected:
            break
        try:
            with _open_range(url, start + existing, end, timeout=90.0) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"unexpected HTTP {resp.status} for bytes {start + existing}-{end}")
                mode = "ab" if existing else "wb"
                with part_path.open(mode) as out:
                    while True:
                        block = resp.read(256 * 1024)
                        if not block:
                            break
                        out.write(block)
                        existing += len(block)
                        state["bytes"][index] = existing
            got = part_path.stat().st_size if part_path.exists() else 0
            if got == expected:
                state["bytes"][index] = expected
                return expected
            last_err = RuntimeError(f"short chunk {index}: {got}/{expected} bytes")
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last_err = exc
        if attempt < retries:
            delay = min(30.0, 1.5 * attempt * attempt)
            time.sleep(delay)
    raise RuntimeError(f"chunk {index} failed after {retries} attempts: {last_err}")


def download_zip(
    url: str,
    dest: Path,
    filename: str = DEFAULT_FILENAME,
    workers: int = 12,
    chunk_mb: int = 48,
    expected_size: Optional[int] = DEFAULT_SIZE,
    expected_md5: Optional[str] = DEFAULT_MD5,
    force: bool = False,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / filename

    if final.exists() and not force:
        size = final.stat().st_size
        if expected_size and size != expected_size:
            print(f"[download] existing {final} has wrong size ({size} != {expected_size}); re-downloading", flush=True)
        else:
            md5 = _md5(final)
            if not expected_md5 or md5 == expected_md5:
                print(f"[download] {final} already present ({_fmt_bytes(size)}, md5={md5})", flush=True)
                return final
            print(f"[download] existing {final} failed md5 ({md5} != {expected_md5}); re-downloading", flush=True)
        final.unlink()

    remote_size, accepts_ranges = _probe(url)
    total = expected_size or remote_size
    if not total or total <= 0:
        raise SystemExit("Could not determine remote file size and --expected-size was not given.")
    if remote_size and remote_size != total:
        print(f"[download] warning: remote size {remote_size} differs from expected {total}", flush=True)
    if not accepts_ranges:
        raise SystemExit("Server does not support HTTP range requests; cannot use parallel downloader.")
    print(f"[download] {url}\n[download] total {_fmt_bytes(total)} ({total} bytes) -> {final}", flush=True)

    free = shutil.disk_usage(dest).free
    if free < total * 1.15:
        raise SystemExit(
            f"Not enough free space at {dest}: need ~{_fmt_bytes(total * 1.15)}, have {_fmt_bytes(free)}."
        )

    parts_dir = dest / ".parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = max(1, chunk_mb) * 1024 * 1024
    ranges: List[Tuple[int, int, Path]] = []
    offset = 0
    idx = 0
    while offset < total:
        end = min(total - 1, offset + chunk_bytes - 1)
        ranges.append((offset, end, parts_dir / f"{filename}.part_{idx:05d}"))
        offset = end + 1
        idx += 1

    state: Dict = {"bytes": {i: 0 for i in range(len(ranges))}, "lock": threading.Lock()}
    for i, (start, end, p) in enumerate(ranges):
        if p.exists():
            state["bytes"][i] = min(p.stat().st_size, end - start + 1)

    print(
        f"[download] {len(ranges)} chunks of {chunk_mb} MB, {workers} parallel connection(s); "
        f"resume offset {_fmt_bytes(sum(state['bytes'].values()))}",
        flush=True,
    )

    started = time.time()
    last_print = 0.0
    errors: List[str] = []
    stop_print = threading.Event()

    def _progress_loop() -> None:
        nonlocal last_print
        while not stop_print.wait(5.0):
            done_bytes = sum(state["bytes"].values())
            elapsed = max(0.001, time.time() - started)
            session = max(0, done_bytes - initial_done)
            rate = session / elapsed
            pct = 100.0 * done_bytes / total
            eta = (total - done_bytes) / rate if rate > 0.01 else 0.0
            print(
                f"[download] {pct:5.1f}% | {_fmt_bytes(done_bytes)} / {_fmt_bytes(total)} | "
                f"{_fmt_bytes(rate)}/s | eta {eta/60:.1f} min",
                flush=True,
            )

    initial_done = sum(state["bytes"].values())
    printer = threading.Thread(target=_progress_loop, daemon=True)
    printer.start()
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {
                pool.submit(_download_chunk, url, p, start, end, i, state): i
                for i, (start, end, p) in enumerate(ranges)
            }
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"chunk {i}: {exc}")
    finally:
        stop_print.set()
        printer.join(timeout=2.0)

    if errors:
        raise SystemExit(
            "Some chunks failed (re-run the same command to resume):\n  " + "\n  ".join(errors[:10])
        )

    print("[download] all chunks complete; assembling zip...", flush=True)
    tmp_final = final.with_suffix(final.suffix + ".assembling")
    with tmp_final.open("wb") as out:
        for _, _, p in ranges:
            with p.open("rb") as fh:
                shutil.copyfileobj(fh, out, 8 * 1024 * 1024)
    if tmp_final.stat().st_size != total:
        tmp_final.unlink()
        raise SystemExit(f"Assembled size {tmp_final.stat().st_size} != expected {total}")
    os.replace(tmp_final, final)
    shutil.rmtree(parts_dir, ignore_errors=True)

    md5 = _md5(final)
    if expected_md5 and md5 != expected_md5:
        final.unlink()
        raise SystemExit(f"MD5 mismatch: got {md5}, expected {expected_md5}. Deleted corrupt zip; re-run to download.")
    print(
        f"[download] verified {final} ({_fmt_bytes(total)}, md5={md5}) in {(time.time()-started)/60:.1f} min",
        flush=True,
    )
    return final


def extract_zip(zip_path: Path, dest: Path, force: bool = False) -> Path:
    marker = dest / ".cubicasa_extracted.json"
    if marker.exists() and not force:
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            if info.get("zip_size") == zip_path.stat().st_size:
                root = dest / info.get("root", "")
                print(f"[extract] already extracted to {root} (marker {marker})", flush=True)
                return root
        except Exception:
            pass
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[extract] extracting {zip_path} -> {dest} ...", flush=True)
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        roots = sorted({n.split("/")[0] for n in names if n and not n.startswith("/")})
        for info in zf.infolist():
            # Guard against path traversal entries.
            target = (dest / info.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise SystemExit(f"Unsafe zip entry: {info.filename}")
        zf.extractall(dest)
    root = dest / (roots[0] if len(roots) == 1 else "")
    marker.write_text(
        json.dumps({"zip_size": zip_path.stat().st_size, "root": roots[0] if len(roots) == 1 else "", "entries": len(names)}),
        encoding="utf-8",
    )
    print(f"[extract] done in {time.time()-t0:.1f}s; top-level entries: {roots}", flush=True)
    return root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=_default_dest(), help="Directory for the zip + extracted dataset")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--filename", default=DEFAULT_FILENAME)
    ap.add_argument("--workers", type=int, default=12, help="Parallel HTTP range connections")
    ap.add_argument("--chunk-mb", type=int, default=48, help="Size of each resumable byte range")
    ap.add_argument("--expected-size", type=int, default=DEFAULT_SIZE, help="0 = probe from server")
    ap.add_argument("--expected-md5", default=DEFAULT_MD5, help="Pass '' to skip checksum verification")
    ap.add_argument("--force", action="store_true", help="Re-download / re-extract even if present")
    ap.add_argument("--no-extract", action="store_true", help="Only download the zip")
    args = ap.parse_args()

    dest = args.dest.expanduser().resolve()
    zip_path = download_zip(
        url=args.url,
        dest=dest,
        filename=args.filename,
        workers=args.workers,
        chunk_mb=args.chunk_mb,
        expected_size=args.expected_size or None,
        expected_md5=args.expected_md5 or None,
        force=args.force,
    )
    if args.no_extract:
        return 0
    root = extract_zip(zip_path, dest, force=args.force)
    print(f"[done] CubiCasa5K root: {root}", flush=True)
    if root.exists():
        entries = sorted(p.name for p in root.iterdir())
        print(f"[done] entries ({len(entries)}): {entries[:20]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
