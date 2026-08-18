#!/usr/bin/env bash
# Convenience script for local development (replaces the old run.bat).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
