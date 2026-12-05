"""Download the MBTA LAMP archive of real-time service alerts (one Parquet file, ~135 MB).

Source: https://performancedata.mbta.com/lamp/tableau/alerts/LAMP_RT_ALERTS.parquet (MBTA LAMP team).
License: MassDOT Developers License Agreement.

Used only to explain test-period failures after the fact (DECISIONS.md D19). Alerts are never model inputs:
they are published after an incident has started.

Usage:
    python -m src.download_alerts
    python -m src.download_alerts --refresh   # replace an existing copy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.download_lamp import USER_AGENT, DownloadError

URL = "https://performancedata.mbta.com/lamp/tableau/alerts/LAMP_RT_ALERTS.parquet"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "alerts"
FILENAME = "LAMP_RT_ALERTS.parquet"
PARQUET_MAGIC = b"PAR1"


def download(out_dir: Path, refresh: bool = False, retries: int = 4, timeout: int = 120) -> Path:
    """Stream the alerts file to disk, check it is complete, and write a metadata JSON next to it.

    Args:
        out_dir: Destination directory.
        refresh: If True, download again even if the file exists.
        retries: Maximum number of attempts.
        timeout: Per-request timeout in seconds.

    Returns:
        Path of the Parquet file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / FILENAME
    if path.exists() and not refresh:
        print(f"exists, skipping: {path}")
        return path
    part = path.with_suffix(".parquet.part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            sha = hashlib.sha256()
            with requests.get(URL, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as r:
                if r.status_code == 404:
                    raise DownloadError(f"404 Not Found: {URL}")
                r.raise_for_status()
                expected = int(r.headers.get("Content-Length", 0)) or None
                last_modified = r.headers.get("Last-Modified")
                with part.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        sha.update(chunk)
            size = part.stat().st_size
            if expected is not None and size != expected:
                raise DownloadError(f"truncated download: got {size} bytes, expected {expected}")
            with part.open("rb") as f:
                head = f.read(4)
                f.seek(-4, 2)
                tail = f.read(4)
            if head != PARQUET_MAGIC or tail != PARQUET_MAGIC:
                raise DownloadError("downloaded file is not a Parquet file (bad magic bytes)")
            part.replace(path)
            meta = {"url": URL, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "last_modified": last_modified, "size_bytes": size, "sha256": sha.hexdigest()}
            (out_dir / "LAMP_RT_ALERTS.meta.json").write_text(json.dumps(meta, indent=2))
            return path
        except DownloadError:
            part.unlink(missing_ok=True)
            raise
        except requests.RequestException as e:
            part.unlink(missing_ok=True)
            last_err = e
            wait = 2.0**attempt
            print(f"  attempt {attempt}/{retries} failed ({e}); retrying in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
    raise DownloadError(f"Giving up on {URL} after {retries} attempts: {last_err}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args(argv)
    try:
        path = download(a.out, a.refresh)
    except DownloadError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
