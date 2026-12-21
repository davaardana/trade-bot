"""Live CLI UI & log viewer for MT5 trading bot (refreshes every 2s in --ui mode)."""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path


RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"


def _parse_ts(line: str) -> datetime | None:
    head = line[:19]
    try:
        return datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _colorize(line: str) -> str:
    if " | ERROR | " in line or "CRITICAL" in line:
        return f"{RED}{line}{RESET}"
    if "[SINYAL YAKIN]" in line or "[ORDER EXECUTED]" in line or "[TAKE PROFIT TERCAPAI]" in line:
        return f"{GREEN}{BOLD}{line}{RESET}"
    if " | WARNING | " in line or "[WARNING]" in line:
        return f"{YELLOW}{line}{RESET}"
    if "[CANDLE]" in line or "[PROFIT]" in line or "[RISIKO]" in line:
        return f"{CYAN}{line}{RESET}"
    return line


def _tca_summary(tca_path: Path) -> dict[str, float]:
    if not tca_path.exists():
        return {"n": 0.0, "pnl": 0.0, "slip": 0.0, "spread": 0.0}
    pnls, slips, spreads = [], [], []
    try:
        with tca_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pnls.append(float(row.get("pnl_usd", 0.0)))
                slips.append(float(row.get("slippage_pips", 0.0)))
                spreads.append(float(row.get("spread_pips", 0.0)))
    except Exception:
        return {"n": 0.0, "pnl": 0.0, "slip": 0.0, "spread": 0.0}
    n = len(pnls)
    if n == 0:
        return {"n": 0.0, "pnl": 0.0, "slip": 0.0, "spread": 0.0}
    return {
        "n": float(n),
        "pnl": sum(pnls),
        "slip": sum(slips) / n,
        "spread": sum(spreads) / n,
    }


def _extract_status(lines: list[str]) -> dict[str, str]:
    st = {
        "bot_state": "Menunggu log...",
        "last_candle": "-",
        "last_signal": "-",
        "last_warning": "-",
        "last_log_ts": "-",
    }
    for ln in reversed(lines):
        if st["last_log_ts"] == "-":
            ts = _parse_ts(ln)
            if ts is not None:
                st["last_log_ts"] = ts.strftime("%Y-%m-%d %H:%M:%S")
                age_s = (datetime.now() - ts).total_seconds()
                st["bot_state"] = (
                    f"{GREEN}AKTIF{RESET} (menunggu candle berikutnya, update {age_s/60:.1f}m lalu)"
                    if age_s <= 720
                    else f"{YELLOW}DIAM / TERHENTI{RESET} (terakhir {age_s/60:.1f}m lalu)"
                )
        if st["last_candle"] == "-" and "[CANDLE]" in ln:
            st["last_candle"] = ln.split("[CANDLE]", 1)[1].strip()
        if st["last_signal"] == "-" and (
            "[SINYAL YAKIN]" in ln or "[ORDER EXECUTED]" in ln or "[TAKE PROFIT TERCAPAI]" in ln
        ):
            m = re.search(r"(\[(?:SINYAL YAKIN|ORDER EXECUTED|TAKE PROFIT TERCAPAI)\].*)", ln)
            st["last_signal"] = m.group(1) if m else ln.strip()
        if st["last_warning"] == "-" and "[WARNING]" in ln:
            st["last_warning"] = ln.split("[WARNING]", 1)[1].strip()
        if all(v != "-" for k, v in st.items() if k != "bot_state"):
            break
    return st


def _render_ui(log_path: Path, tca_path: Path, tail_n: int, interval: float) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.exists() else []
    st = _extract_status(lines)
    tca = _tca_summary(tca_path)

    os.system("")  # enable ANSI on some terminals
    buf = ["\033[2J\033[H"]
    buf.append(f"{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════════════════════╗{RESET}")
    buf.append(
        f"{BOLD}{CYAN}║{RESET} {BOLD}MT5 BOT TRADING — LIVE CLI UI{RESET}  |  {now_str}  |  Update: Saat Log Baru {BOLD}{CYAN}║{RESET}"
    )
    buf.append(f"{BOLD}{CYAN}╚══════════════════════════════════════════════════════════════════════════════╝{RESET}")
    buf.append(f"  {BOLD}Status Bot :{RESET} {st['bot_state']}   {DIM}({log_path}){RESET}")
    buf.append(f"  {BOLD}Candle     :{RESET} {st['last_candle']}")
    buf.append(f"  {BOLD}Sinyal/Exec:{RESET} {st['last_signal']}")
    buf.append(f"  {BOLD}Peringatan :{RESET} {st['last_warning']}")
    buf.append(
        f"  {BOLD}TCA Live   :{RESET} Trades={int(tca['n'])} | PnL={tca['pnl']:+.2f} USD | "
        f"Avg Slip={tca['slip']:.2f} pip | Avg Spread={tca['spread']:.2f} pip"
    )
    buf.append(f"{DIM}{'─' * 80}{RESET}")
    buf.append(f"{BOLD}Log Terbaru ({min(tail_n, len(lines))} baris):{RESET}")
    if not lines:
        buf.append(f"  {YELLOW}Belum ada log. Jalankan bot terlebih dahulu.{RESET}")
    else:
        for ln in lines[-tail_n:]:
            buf.append(f"  {_colorize(ln)}")
    buf.append(f"{DIM}{'─' * 80}  [Update otomatis saat log baru | Ctrl+C keluar]{RESET}")
    print("\n".join(buf), flush=True)


def _file_sig(p: Path) -> tuple[int, int]:
    try:
        st = p.stat()
        return st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return (0, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Monitor MT5 bot logs (event-driven CLI UI or plain tail)")
    ap.add_argument("--log-file", default="/Users/apple/Desktop/bot-trading/logs/mt5_live.log")
    ap.add_argument("--tca-file", default="/Users/apple/Desktop/bot-trading/logs/tca_trades.csv")
    ap.add_argument("--minutes", type=int, default=60, help="Show logs from the last N minutes (plain mode)")
    ap.add_argument("--follow", action="store_true", help="Keep streaming new log lines live")
    ap.add_argument("--ui", action="store_true", help="Render CLI UI dashboard (updates only when new log arrives)")
    ap.add_argument("--interval", type=float, default=1.0, help="File-check poll interval in seconds (default: 1.0)")
    ap.add_argument("--tail", type=int, default=16, help="Number of recent log lines shown in --ui mode")
    args = ap.parse_args()

    p = Path(args.log_file)
    tca_p = Path(args.tca_file)
    if args.ui:
        last_sig: tuple[tuple[int, int], tuple[int, int]] | None = None
        try:
            while True:
                sig = (_file_sig(p), _file_sig(tca_p))
                if sig != last_sig:
                    _render_ui(p, tca_p, args.tail, args.interval)
                    last_sig = sig
                time.sleep(max(0.25, args.interval))
        except KeyboardInterrupt:
            print("\nKeluar dari CLI UI.")
        return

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