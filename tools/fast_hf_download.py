"""Resilient Hugging Face model downloader (cross-project, repo-level).

Why this exists - measured on the portfolio connection 2026-12-04/05 while
pulling Qwen/Qwen3-32B (65.5 GB) on a ~41 MB/s line:

- Parallel connections are penalized per IP: 12 parallel HF range requests
  gave 3.5 MB/s total (all 206 - accepted, but crawled); 12 parallel
  requests to a different CDN (OVH) got HTTP 429 "Too Many Requests".
  Every "fast" download engine (hf_transfer ~60 range connections, Xet's
  parallel chunk fetcher, plain 8-stream) trips the penalty.
- Held connections get pinned to slow rates (~1-3 MB/s). FRESH connections
  re-sample edge capacity: three fresh 60 s connections measured
  10.7 / 2.6 / 39.8 MB/s (~18 MB/s average). => the winning recipe is
  ONE file at a time, ONE stream, short-lived connections that resume via
  a Range header.
- HF CDN `.location` URLs are signed with a ~1 h TTL: reusing a startup
  URL across a long file 403s (measured: a file died at 66 % after ~1 h
  and burned an hour retrying the dead URL). => refresh the URL
  proactively (every 300 s) AND on 401/403.
- Hung sockets: a read that neither returns data nor errors blocks
  urllib forever. => every read is deadline-bounded; a hung read forces a
  connection recycle after --read-timeout (default 30 s).

What this tool does:

- Lists the repo, downloads every file (or the --include-filtered subset)
  to --dest. Resume-safe: files whose on-disk size already matches the
  repo size are skipped; partial files resume via Range from the on-disk
  size. No huggingface_hub download path (its connection handling holds
  streams too long / parallelizes chunks); hub is used only for the file
  list + signed-URL metadata, and the download itself is plain urllib
  over the CDN `.location` URL.
- One file at a time, single stream; connections recycled every
  --window seconds (default 45) via a Range resume.
- Signed URLs refreshed proactively every --url-refresh seconds
  (default 300) and on 401/403; any other network error backs off and
  recycles the connection.
- Stall detector: if the on-disk size does not grow for --stall seconds
  (default 300), the URL is force-refreshed and the connection
  re-established (covers the edge quietly deprioritizing the IP while
  bytes still trickled).
- Adaptive cooldown: after a sustained fast phase the edge deprioritizes
  the whole IP for a while (measured: a 2-3.5 MB/s crawl with repeated
  30 s read freezes after ~10 min at 20-30 MB/s). If the per-window
  rate is below --slow (default 3.0 MB/s) for 3 consecutive windows,
  the tool pauses --cooldown seconds (default 120) and reconnects with
  a fresh signed URL - fresh connections re-sample edge capacity
  (measured 2.6/10.7/39.8 MB/s on fresh 60 s windows), so a short
  cooldown converts a multi-hour crawl into a few-second pause plus a
  new fast phase.
- Singleton lock: a stale (>5 min) lock is broken; a fresh one exits
  with code 2. Prevents a supervisor from ever double-launching two
  writers on the same partial file.
- Heartbeat: every window boundary prints a timestamped progress line
  and rewrites <dest>/.fast_hf_download.json (live status for
  supervisors: bytes done/expected, current file, rate, last_activity,
  complete). --status prints progress (status file + disk scan) and
  exits without downloading.
- On completion: every file size is verified against the repo metadata
  and a table is printed; exit 0 on a full match, 1 otherwise.

Token: $HF_TOKEN, else --env-file (dotenv with HF_TOKEN or
HF_HUB_API_KEY). Anonymous works but is throttled hard.

Usage (from the repo root):

    python tools/fast_hf_download.py --repo Qwen/Qwen3-32B \
        --dest projects/qwen-qlora/models/Qwen3-32B \
        --env-file projects/qwen-qlora/.env
    python tools/fast_hf_download.py --repo Qwen/Qwen3-32B --dest <same> --status

Stdlib + huggingface_hub only.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

try:
    from huggingface_hub import HfApi, hf_hub_url
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"huggingface_hub is required: {exc}") from exc

STATUS_NAME = ".fast_hf_download.json"
LOCK_NAME = ".fast_hf_download.lock"
READ_CHUNK = 4 * 1024 * 1024
LOCK_STALE_S = 300.0


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def file_metadata(api: HfApi, repo: str, name: str):
    """HfFileMetadata across hub API generations: 2.x takes url=,
    1.x/0.x take repo_id=/filename= (both expose .size and .location)."""
    try:
        return api.get_hf_file_metadata(url=hf_hub_url(repo, name))
    except TypeError:
        return api.get_hf_file_metadata(repo_id=repo, filename=name)


def log(msg: str) -> None:
    print(f"{now_iso()} {msg}", flush=True)


def load_token(env_file: str | None) -> str:
    tok = os.environ.get("HF_TOKEN", "")
    if tok:
        return tok
    if env_file:
        p = Path(env_file)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                if key.strip() in ("HF_TOKEN", "HF_HUB_API_KEY") and val.strip():
                    return val.strip().strip("'\"")
    return os.environ.get("HF_HUB_API_KEY", "")


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness check for a recorded PID (Windows)."""
    try:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid
        )
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    except Exception:  # noqa: BLE001 - when in doubt, treat as alive
        return True


def lock_pid(path: Path) -> int | None:
    try:
        m = re.search(r"pid=(\d+)", path.read_text(encoding="utf-8"))
        return int(m.group(1)) if m else None
    except (OSError, ValueError):
        return None


def acquire_lock(dest: Path) -> Path:
    """Take the singleton lock; break it when stale (>5 min) or when the
    recorded PID is dead (crash / kill -> an immediate, safe re-take)."""
    lock = dest / LOCK_NAME
    if lock.exists():
        age = time.time() - lock.stat().st_mtime
        dead = lock_pid(lock) is not None and not _pid_alive(lock_pid(lock) or 0)
        if age < LOCK_STALE_S and not dead:
            raise SystemExit(
                f"another instance appears to be running (lock {lock} is "
                f"{age:.0f}s old); not starting a second writer"
            )
        why = "dead pid" if dead else f"stale ({age:.0f}s old)"
        log(f"breaking {why} lock")
        lock.unlink(missing_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"pid={os.getpid()} ts={now_iso()}\n".encode())
    os.close(fd)
    return lock


def write_status(dest: Path, payload: dict) -> None:
    dest.joinpath(STATUS_NAME).write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def read_chunk_with_deadline(f, chunk: int, deadline: float):
    """f.read(chunk) with a hard deadline: returns bytes, or None when the
    socket is hung (deadline passed without the read completing)."""
    box: dict[str, bytes | None] = {}

    def worker() -> None:
        box["data"] = f.read(chunk)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(max(0.0, deadline - time.monotonic()))
    if t.is_alive():
        return None  # hung; the daemon thread is abandoned, the socket closed
    return box.get("data") or b""


def fetch_window(f, out, window_s: float, read_timeout_s: float) -> tuple[str, int]:
    """Read from the open response until the window expires. Returns
    (kind, bytes): kind in {'window', 'eof', 'hung'}."""
    t_w = time.monotonic()
    got = 0
    while time.monotonic() - t_w < window_s:
        deadline = min(time.monotonic() + read_timeout_s, t_w + window_s)
        data = read_chunk_with_deadline(f, READ_CHUNK, deadline)
        if data is None:
            return "hung", got
        if not data:
            return "eof", got
        out.write(data)
        got += len(data)
    return "window", got


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. Qwen/Qwen3-32B")
    ap.add_argument("--dest", required=True, help="destination directory")
    ap.add_argument("--env-file", default=None, help="dotenv with HF_TOKEN")
    ap.add_argument(
        "--include",
        action="append",
        default=None,
        metavar="GLOB",
        help="only download files whose repo-relative name matches (repeatable)",
    )
    ap.add_argument(
        "--window",
        type=float,
        default=45.0,
        help="seconds per connection before recycling (default 45)",
    )
    ap.add_argument(
        "--read-timeout",
        type=float,
        default=30.0,
        help="max seconds a single read may block (default 30)",
    )
    ap.add_argument(
        "--url-refresh",
        type=float,
        default=300.0,
        help="seconds before proactively refreshing the signed URL",
    )
    ap.add_argument(
        "--stall",
        type=float,
        default=300.0,
        help="seconds without on-disk growth before a forced URL refresh",
    )
    ap.add_argument(
        "--slow",
        type=float,
        default=3.0,
        help="MB/s; windows below this for 3 in a row trigger the cooldown",
    )
    ap.add_argument(
        "--cooldown",
        type=float,
        default=120.0,
        help="seconds to pause after 3 slow windows before "
        "reconnecting with a fresh URL",
    )
    ap.add_argument(
        "--status", action="store_true", help="print progress and exit (no download)"
    )
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    names = sorted(api.list_repo_files(args.repo))
    if args.include:
        keep = set()
        for name in names:
            if any(fnmatch.fnmatch(name, g) for g in args.include):
                keep.add(name)
        names = sorted(keep)
    if not names:
        raise SystemExit("no files match the --include filters")

    tok = load_token(args.env_file)
    state = "set" if tok else "ABSENT (anonymous, throttled)"
    log(f"repo {args.repo}: {len(names)} files; token={state}")

    # repo metadata (sizes + fresh signed URL fetcher per file)
    metas: list[tuple[str, int]] = []
    for name in names:
        m = file_metadata(api, args.repo, name)
        metas.append((name, int(m.size or 0)))
    expected_total = sum(s for _, s in metas)

    def fresh_url(name: str) -> str:
        loc = file_metadata(api, args.repo, name).location
        return loc or hf_hub_url(args.repo, name)

    def disk_bytes() -> int:
        total = 0
        for name, _ in metas:
            p = dest / name
            if p.is_file():
                total += p.stat().st_size
        return total

    if args.status:
        st_file = dest / STATUS_NAME
        st = None
        if st_file.is_file():
            st = json.loads(st_file.read_text(encoding="utf-8"))
        done = disk_bytes()
        print(f"repo:      {args.repo}")
        print(f"dest:      {dest}")
        print(
            f"progress:  {done / 1e9:.2f} / {expected_total / 1e9:.2f} GB "
            f"({done / expected_total * 100:.1f} %)"
        )
        if st:
            print(
                f"current:   {st.get('current_file')} "
                f"({(st.get('current_file_done') or 0) / 1e6:.0f} / "
                f"{(st.get('current_file_expected') or 0) / 1e6:.0f} MB)"
            )
            print(
                f"rate:      {st.get('rate_mbps')} MB/s  "
                f"last activity: {st.get('last_activity')}  "
                f"complete: {st.get('complete')}"
            )
        else:
            print("current:   (no status file - the worker has not written one yet)")
        return 0

    lock = acquire_lock(dest)

    t_all = time.monotonic()
    for idx, (name, size) in enumerate(metas, 1):
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        done0 = path.stat().st_size if path.exists() else 0
        if done0 >= size:
            log(f"[{idx}/{len(metas)}] skip {name} ({size / 1e6:.0f} MB complete)")
            continue
        log(
            f"[{idx}/{len(metas)}] {name}: resuming from "
            f"{done0 / 1e6:.0f} / {size / 1e6:.0f} MB"
        )
        t0 = time.monotonic()
        url: str = ""
        url_at = 0.0
        last_growth = time.monotonic()
        slow_windows = 0
        while True:
            done = path.stat().st_size if path.exists() else 0
            if done >= size:
                break
            now = time.monotonic()
            if not url or now - url_at > args.url_refresh:
                try:
                    url = fresh_url(name)
                    url_at = now
                except Exception as exc:  # noqa: BLE001 - hub API hiccup
                    log(
                        f"  [meta] {name}: url refresh failed "
                        f"({type(exc).__name__}); retry in 60s"
                    )
                    time.sleep(60)
                    continue
            if now - last_growth > args.stall:
                log(
                    f"  [stall] {name}: no growth for {args.stall:.0f}s; "
                    f"forcing url refresh + reconnect"
                )
                try:
                    url = fresh_url(name)
                except Exception:  # noqa: BLE001 - keep the last good url
                    pass
                url_at = now
                last_growth = now
            headers = {"Authorization": "Bearer " + tok} if tok else {}
            if done > 0:
                headers["Range"] = f"bytes={done}-"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=60) as f:
                    if done > 0 and f.status != 206:
                        # server ignored the Range header: start over
                        path.write_bytes(b"")
                        done = 0
                    with open(path, "ab") as out:
                        t_w0 = time.monotonic()
                        kind, got = fetch_window(f, out, args.window, args.read_timeout)
                        window_rate = got / max(time.monotonic() - t_w0, 1e-9)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    # signed URL expired (TTL ~1h): refresh, resume, retry
                    try:
                        url = fresh_url(name)
                        url_at = time.monotonic()
                        log(
                            f"  [403] {name}: refreshed url at "
                            f"{done / 1e6:.0f}/{size / 1e6:.0f} MB"
                        )
                    except Exception as mex:  # noqa: BLE001
                        log(
                            f"  [403] {name}: refresh failed "
                            f"({type(mex).__name__}); retry in 30s"
                        )
                        time.sleep(30)
                        continue
                    time.sleep(5)
                    continue
                log(f"  [retry] {name}: HTTP {exc.code}; sleep 10s")
                time.sleep(10)
                continue
            except Exception as exc:  # noqa: BLE001 - recycle on any error
                log(f"  [retry] {name}: {type(exc).__name__}: {exc}; sleep 10s")
                time.sleep(10)
                continue
            if kind == "hung":
                log(
                    f"  [hung] {name}: read blocked {args.read_timeout:.0f}s; "
                    f"recycling connection"
                )
                time.sleep(5)
                continue
            if kind == "window":
                pass  # fall through to the heartbeat and recycle below
            done = path.stat().st_size if path.exists() else 0
            rate = (done - done0) / max(time.monotonic() - t0, 1e-9)
            if got > 0:
                last_growth = time.monotonic()
            if window_rate < args.slow * 1e6:
                slow_windows += 1
            else:
                slow_windows = 0
            if slow_windows >= 3:
                log(
                    f"  [slow] {name}: {slow_windows} windows below "
                    f"{args.slow:.1f} MB/s; cooling down {args.cooldown:.0f}s "
                    f"(edge deprioritized the IP), then reconnecting with a fresh URL"
                )
                time.sleep(args.cooldown)
                slow_windows = 0
                url_at = 0.0  # force a fresh signed URL next iteration
            write_status(
                dest,
                {
                    "repo": args.repo,
                    "dest": str(dest),
                    "files_total": len(metas),
                    "files_complete": idx - 1,
                    "bytes_done": disk_bytes(),
                    "bytes_expected": expected_total,
                    "current_file": name,
                    "current_file_done": done,
                    "current_file_expected": size,
                    "rate_mbps": round(rate / 1e6, 2),
                    "last_activity": now_iso(),
                    "complete": False,
                },
            )
            log(
                f"  {name}: {done / 1e6:6.0f}/{size / 1e6:6.0f} MB "
                f"({done / size * 100:3.0f}%) avg {rate / 1e6:5.1f} MB/s"
            )
        log(f"[done] {name} in {time.monotonic() - t0:.0f}s")

    # --- verify everything against the repo metadata -----------------------
    bad = []
    for name, size in metas:
        p = dest / name
        got = p.stat().st_size if p.exists() else 0
        if got != size:
            bad.append((name, size, got))
    write_status(
        dest,
        {
            "repo": args.repo,
            "dest": str(dest),
            "files_total": len(metas),
            "files_complete": len(metas) - len(bad),
            "bytes_done": disk_bytes(),
            "bytes_expected": expected_total,
            "current_file": None,
            "rate_mbps": None,
            "last_activity": now_iso(),
            "complete": not bad,
        },
    )
    lock.unlink(missing_ok=True)
    if bad:
        log(f"VERIFY FAILED ({len(bad)}/{len(metas)} files):")
        for name, size, got in bad:
            log(f"  {name}: expected {size / 1e6:.0f} MB, have {got / 1e6:.0f} MB")
        return 1
    log(
        f"=== ALL {len(metas)} FILES COMPLETE in "
        f"{(time.monotonic() - t_all) / 60:.1f} min "
        f"({disk_bytes() / 1e9:.1f} GB) - verified against repo metadata ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
