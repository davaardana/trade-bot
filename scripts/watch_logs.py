"""Show logs from the last N minutes (default 60 min) and optionally stream live updates."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path


def _parse_ts(line: str) -> datetime | None:
    head = line[:19]
    try:
        return datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Monitor MT5 bot logs (last 1h + live tail)")
    ap.add_argument("--log-file", default="/Users/apple/Desktop/bot-trading/logs/mt5_live.log")
    ap.add_argument("--minutes", type=int, default=60, help="Show logs from the last N minutes")
    ap.add_argument("--follow", action="store_true", help="Keep streaming new log lines live")
    args = ap.parse_args()

    p = Path(args.log_file)
    if not p.exists():
        print(f"Log file belum ada: {p}")
        print("Log akan otomatis dibuat saat mode live dijalankan.")
        return

    cutoff = datetime.now() - timedelta(minutes=args.minutes)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    recent: list[str] = []
    for ln in lines:
        ts = _parse_ts(ln)
        if ts is None or ts >= cutoff:
            recent.append(ln)

    print(f"=== Log {args.minutes} Menit Terakhir ({len(recent)} baris) [{p}] ===")
    for ln in recent:
        print(ln)

    if not args.follow:
        return

    print("\n=== Streaming Live Log (Ctrl+C untuk berhenti) ===")
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        fh.seek(0, 2)
        try:
            while True:
                line = fh.readline()
                if line:
                    print(line, end="", flush=True)
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
