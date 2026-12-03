"""Chunked, resumable, multi-connection downloader.

Usage:
    python parallel_download.py URL OUT_PATH --chunk-mb 8 --threads 16 --seconds 50

Exits after the time budget so the caller can report progress; rerun to resume.
Completed 8 MB chunks stay on disk, so no bytes are downloaded twice.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path

USER_AGENT = "xasr-downloader/1.0"


def probe(url: str, timeout: float = 30.0) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        length = resp.headers.get("Content-Length")
        if length is None:
            raise RuntimeError("server did not return Content-Length")
        return int(length)


def fetch_chunk(url: str, start: int, end: int, dest: Path, retries: int = 3) -> int:
    """Download the inclusive byte range [start, end] into dest."""
    want = end - start + 1
    if dest.exists() and dest.stat().st_size == want:
        return want

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Range": f"bytes={start}-{end}",
                    "Accept-Encoding": "identity",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"unexpected status {resp.status}")
                tmp = dest.with_suffix(dest.suffix + ".part")
                written = 0
                with open(tmp, "wb") as fh:
                    while True:
                        buf = resp.read(1024 * 256)
                        if not buf:
                            break
                        fh.write(buf)
                        written += len(buf)
            if written != want:
                raise RuntimeError(f"short read {written}/{want}")
            os.replace(tmp, dest)
            return written
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chunk {start}-{end} failed: {last_err}")


class Worker(threading.Thread):
    """Daemon worker so a deadline exit never waits on a stalled socket."""

    def __init__(self, tasks: "queue.Queue[tuple[int, int, int]]", url: str,
                 target, stop: threading.Event, tally: list[int], lock: threading.Lock):
        super().__init__(daemon=True)
        self.tasks = tasks
        self.url = url
        self.target = target
        self.stop = stop
        self.tally = tally
        self.lock = lock

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                i, s, e = self.tasks.get_nowait()
            except queue.Empty:
                return
            try:
                n = fetch_chunk(self.url, s, e, self.target(i))
            except Exception as exc:  # noqa: BLE001
                print(f"chunk {i} error: {exc}", flush=True)
                continue
            with self.lock:
                self.tally[0] += n
            self.tasks.task_done()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=50.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = out.parent / f".{out.name}.parts"
    parts.mkdir(parents=True, exist_ok=True)

    total = probe(args.url)
    chunk = args.chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk - 1, total - 1)) for s in range(0, total, chunk)]
    jobs = [(i, s, e) for i, (s, e) in enumerate(ranges)]

    def target(i: int) -> Path:
        return parts / f"{i:05d}.bin"

    done = sum(target(i).stat().st_size for i, _, _ in jobs if target(i).exists())
    if done >= total and out.exists() is False:
        done = 0
    print(f"total={total/1e6:.1f}MB chunks={len(jobs)} already={done/1e6:.1f}MB", flush=True)

    deadline = time.monotonic() + args.seconds
    todo = [(i, s, e) for i, s, e in jobs if not (target(i).exists() and target(i).stat().st_size == e - s + 1)]
    todo.sort(key=lambda x: -x[2])  # biggest remaining first; deterministic enough
    todo.sort(key=lambda x: x[0])

    work: "queue.Queue[tuple[int, int, int]]" = queue.Queue()
    for item in todo:
        work.put(item)
    stop = threading.Event()
    tally = [0]
    lock = threading.Lock()
    workers = [Worker(work, args.url, target, stop, tally, lock) for _ in range(max(1, args.threads))]
    for w in workers:
        w.start()

    while time.monotonic() < deadline:
        if not any(w.is_alive() for w in workers):
            break
        time.sleep(1.0)
    stop.set()
    written = tally[0]

    present = [target(i) for i, _, _ in jobs]
    have = sum(p.stat().st_size for p in present if p.exists())
    print(f"progress={have/1e6:.1f}/{total/1e6:.1f}MB new={written/1e6:.1f}MB", flush=True)

    if have < total:
        return 3

    with open(out, "wb") as fh:
        for p in present:
            with open(p, "rb") as src:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    fh.write(buf)
    size = out.stat().st_size
    print(f"assembled={out} bytes={size}", flush=True)
    if size != total:
        print("ERROR: assembled size mismatch", flush=True)
        return 1
    for p in present:
        p.unlink()
    try:
        parts.rmdir()
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
