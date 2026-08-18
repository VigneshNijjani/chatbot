#!/usr/bin/env bash
# Full validation checklist for the modernized Medical Chatbot project.
# Run this on a machine with internet access (this repo's CI sandbox does
# not have one). Stops on the first failing step so it's easy to see what
# needs attention.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1. Fresh virtual environment =="
rm -rf .venv-validate
python3.11 -m venv .venv-validate
source .venv-validate/bin/activate
python --version

echo "== 2. pip install -r requirements.txt =="
pip install --upgrade pip
pip install -r requirements.txt

export DJANGO_SECRET_KEY="validation-run-secret-key"
export DJANGO_DEBUG="True"

echo "== 3. python manage.py check =="
python manage.py check

echo "== 4. python manage.py makemigrations (expect: no changes) =="
python manage.py makemigrations --check --dry-run

echo "== 5. python manage.py migrate =="
python manage.py migrate

echo "== 6. python manage.py collectstatic --noinput =="
python manage.py collectstatic --noinput

echo "== 7. python manage.py test =="
python manage.py test

echo "== 8. Verify the pretrained TensorFlow model loads + predicts =="
python manage.py verify_model

echo "== 9. python manage.py runserver (smoke test in background) =="
python manage.py runserver 8000 &
SERVER_PID=$!
sleep 3

fail=0
check_url () {
    local path=$1
    local expect=$2
    code=$(curl -s -o /tmp/resp.html -w "%{http_code}" "http://127.0.0.1:8000$path")
    if [ "$code" != "$expect" ]; then
        echo "FAIL: $path returned $code (expected $expect)"
        fail=1
    else
        echo "OK: $path -> $code"
    fi
}

check_url "/index.html" 200
check_url "/UserLogin.html" 200
check_url "/Signup.html" 200
check_url "/Chatbot.html" 200
check_url "/TextChatbot.html" 200
check_url "/ChatData?mytext=what+is+covid" 200

kill $SERVER_PID
wait $SERVER_PID 2>/dev/null || true

if [ "$fail" -ne 0 ]; then
    echo "One or more smoke checks FAILED."
    exit 1
fi

echo "== All checks passed =="
