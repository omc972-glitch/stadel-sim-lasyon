#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "[1/2] Sanal ortam olusturuluyor (.venv)..."
  python3 -m venv .venv
  echo "[2/2] Gerekli paketler kuruluyor (requirements.txt)..."
  .venv/bin/python -m pip install -r requirements.txt
fi

exec .venv/bin/python run.py "$@"
