#!/bin/bash
# Send ONE real test message, using TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from .env.
cd "$(dirname "$0")/.." || exit 1
[ -f .env ] || { echo "PROBLEM: no .env with TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID"; exit 1; }
set -a; . ./.env; set +a
exec .venv/bin/python -m src.actions.telegram --message "UniGuard test message. No incident." --send
