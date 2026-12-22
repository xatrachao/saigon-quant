"""Tiny CLI helper allowing Tier-3 Antigravity automations to send Telegram reports safely."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.reporter import send_telegram_message


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Send Tier-3 Antigravity report to Telegram")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--message", type=str, help="Message text to send")
    group.add_argument("--file", type=Path, help="UTF-8 text file whose contents will be sent")
    parser.add_argument("--dry-run", action="store_true", help="Preview message without calling Telegram API")
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8").strip() if args.file else args.message.strip()
    if len(text) > 3800:
        text = text[:3780] + "\n... (xem đầy đủ trong research/)"
    sent = send_telegram_message(text, dry_run=args.dry_run)
    print(f"TELEGRAM_STATUS: {'SENT' if sent else 'PREVIEW_OR_NO_TOKEN'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
